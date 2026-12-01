"""Transformers generation; no vLLM, no implicit network access during experiments."""
import hashlib
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from .common import read_json, require_versions
from src.eval_metrics import verify_answer, VERIFIER_VERSION


def configure_runtime():
    """Fixed deterministic compute preset, shared by every arm and evaluation.

    Seed control alone does not make CUDA reductions deterministic. Configure
    cuBLAS before CUDA initialization and use only the SDPA math backend. Fail
    on unsupported nondeterministic operators rather than silently proceeding.
    GPU compatibility/performance still require remote validation.
    """
    workspace = ":4096:8"
    if torch.cuda.is_initialized() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != workspace:
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before launching Python, then start a new process")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = workspace
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    return {"preset": "deterministic_math_v1",
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "math_sdp": torch.backends.cuda.math_sdp_enabled(),
            "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "cudnn_sdp": torch.backends.cuda.cudnn_sdp_enabled(),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model(c, assets_dir, adapter=None, train=False):
    runtime = configure_runtime()
    print("RUNTIME_SETTINGS", runtime, flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, PeftModel, get_peft_model
    require_versions()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Only a single process is supported; use python without a distributed launcher")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible CUDA GPU required; set CUDA_VISIBLE_DEVICES")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Proposal requires BF16 support")
    seed_all(c["seed"])
    assets = read_json(Path(assets_dir) / "assets.json")
    if any(assets["requested"][k] != c[k] for k in ("model_id", "model_revision")):
        raise ValueError("Model override requires matching prepared --assets directory")
    path = assets["model_path"]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    if not tokenizer.chat_template:
        raise ValueError('The selected Instruct tokenizer has no chat template')
    if c['verifier_version'] != VERIFIER_VERSION:
        raise ValueError('Configured verifier does not match the installed implementation')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.requires_grad_(False)
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=train)
    elif train:
        seed_all(c['seed'])  # Explicit common initial adapter, independent of base-loading RNG consumption.
        model = get_peft_model(model, LoraConfig(
            r=c["lora_rank"], lora_alpha=c["lora_alpha"], lora_dropout=0.0,
            target_modules=c["lora_targets"], bias="none", task_type="CAUSAL_LM"))
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
        if hasattr(module, "attention_dropout") and isinstance(module.attention_dropout, (float, int)):
            module.attention_dropout = 0.0
    model.to("cuda")
    if train:
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if not trainable or any("lora_" not in n for n, _ in trainable):
            raise RuntimeError("Only LoRA parameters may be trainable")
        if any(p.dtype != torch.bfloat16 for n, p in model.named_parameters() if "lora_" not in n):
            raise RuntimeError("Frozen base parameters must remain BF16")
        if c["gradient_checkpointing"]:
            model.enable_input_require_grads()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, tokenizer


def adapter_digest(model):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if p.requires_grad:
            h.update(name.encode())
            h.update(p.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def prompt_text(c, tokenizer, question):
    # Exactly two chat messages; the only variable field is the question, never gold/reference.
    return tokenizer.apply_chat_template(
        [{'role': 'system', 'content': c['system_prompt']},
         {'role': 'user', 'content': c['prompt'].replace('{question}', question)}],
        tokenize=False, add_generation_prompt=True)


def save_prompt(out, c, tokenizer):
    """Persist the actual chat serialization as well as editable source instructions."""
    from .common import write_json
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'prompt_template.txt').write_text(prompt_text(c, tokenizer, '{question}'), encoding='utf-8')
    write_json(out / 'prompt_messages.json', {'system': c['system_prompt'], 'user': c['prompt'],
               'chat_template': tokenizer.chat_template, 'verifier_version': c['verifier_version']})


def sampling_processors(temperature, top_p):
    """Apply temperature once, then nucleus filtering with CPU cumulative sum.

    PyTorch 2.7 strict determinism rejects CUDA floating-point cumsum, used by
    Transformers' standard top-p warper. Keep sorting/softmax/masking on the
    scores device, and perform only the cumulative sum on CPU. This preserves
    the requested temperature/top-p rule without disabling deterministic mode.
    All arms use this implementation; it is part of the new runtime preset.
    """
    from transformers import LogitsProcessor, LogitsProcessorList, TemperatureLogitsWarper
    temperature, top_p = float(temperature), float(top_p)
    if not temperature > 0 or not 0 < top_p <= 1:
        raise ValueError("Need temperature > 0 and 0 < top_p <= 1")

    class DeterministicTopP(LogitsProcessor):
        def __call__(self, input_ids, scores):
            ordered, indices = torch.sort(scores, dim=-1, descending=False)
            cumulative = ordered.softmax(dim=-1).cpu().cumsum(dim=-1).to(scores.device)
            remove = cumulative <= (1.0 - top_p)
            remove[..., -1] = False  # At least one candidate, matching single-beam top-p.
            remove_in_vocab_order = torch.zeros_like(remove).scatter(1, indices, remove)
            return scores.masked_fill(remove_in_vocab_order, -float("inf"))

    processors = LogitsProcessorList()
    if temperature != 1.0:
        processors.append(TemperatureLogitsWarper(temperature))
    if top_p < 1.0:
        processors.append(DeterministicTopP())
    return processors


@torch.no_grad()
def generate(c, model, tokenizer, questions, n, evaluation=False):
    """Each row is an independent sampling draw; contiguous groups of n per question.

    Generation may be chunked, but all returned rewards are shaped together later.
    No prompt truncation is permitted. EOS token included in the loss mask and token cost.
    """
    model.eval()
    rows = [(q, j) for q in questions for j in range(n)]
    output = []
    tensors = []
    start = time.perf_counter()
    temperature = c["eval_temperature"] if evaluation else c["train_temperature"]
    top_p = c["eval_top_p"] if evaluation else c["train_top_p"]
    processors = sampling_processors(temperature, top_p)
    eos = model.generation_config.eos_token_id or tokenizer.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    print(f"GENERATE_BEGIN questions={len(questions)} responses={len(rows)} "
          f"microbatch={c['generation_microbatch']} evaluation={evaluation}", flush=True)
    for offset in range(0, len(rows), c["generation_microbatch"]):
        chunk_started = time.perf_counter()
        chunk = rows[offset:offset + c["generation_microbatch"]]
        texts = [prompt_text(c, tokenizer, q["question"]) for q, _ in chunk]
        encoded = tokenizer(texts, padding=True, return_tensors="pt", add_special_tokens=False)
        lengths = encoded["attention_mask"].sum(dim=1)
        if int(lengths.max()) > c["max_prompt_tokens"]:
            raise ValueError("Prompt exceeds max_prompt_length; increase the shared train/evaluation limit")
        encoded = {k: v.to("cuda") for k, v in encoded.items()}
        model.config.use_cache = True
        seq = model.generate(
            **encoded, do_sample=True, num_beams=1, num_return_sequences=1,
            max_new_tokens=c["max_completion_tokens"],
            # Applied explicitly by processors, in temperature -> top-p order;
            # disable the built-in warpers to avoid applying either twice.
            temperature=1.0, top_p=1.0, top_k=0, logits_processor=processors,
            repetition_penalty=1.0, use_cache=True, pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos, return_dict_in_generate=False)
        for i, (q, sample_index) in enumerate(chunk):
            completion = seq[i, encoded["input_ids"].shape[1]:].detach().cpu()
            ends = [j for j, value in enumerate(completion.tolist()) if value in eos_ids]
            terminated = bool(ends)
            if terminated:
                completion = completion[:ends[0] + 1]
            if not len(completion):
                raise RuntimeError("Empty token completion")
            prompt = encoded["input_ids"][i][encoded["attention_mask"][i].bool()].detach().cpu()
            text = tokenizer.decode(completion, skip_special_tokens=True)
            verdict = verify_answer(text, q['gold'])
            output.append({"prompt_id": q["prompt_id"], "source_index": q["source_index"],
                           "question_hash": q["question_hash"], "input_text": texts[i],
                           "source_split": q["source_split"], "question": q["question"],
                           "sample_index": sample_index, "text": text, "gold": q["gold"],
                           **verdict,
                           "completion_tokens": len(completion), "prompt_tokens": len(prompt),
                           "termination": "eos" if terminated else "cap"})
            tensors.append((prompt, completion))
        del seq, encoded
        torch.cuda.synchronize()
        print(f"GENERATE_CHUNK responses={offset + len(chunk)}/{len(rows)} "
              f"seconds={time.perf_counter() - chunk_started:.2f} "
              f"tokens={sum(r['completion_tokens'] for r in output[-len(chunk):])}", flush=True)
    torch.cuda.synchronize()
    return output, tensors, time.perf_counter() - start


def loss_batch(tensors, advantages, tokenizer, device="cuda"):
    """Left-pad prompts, right-pad completions, preserving EOS even when PAD == EOS."""
    n = len(tensors)
    pmax = max(len(p) for p, _ in tensors)
    cmax = max(len(c) for _, c in tensors)
    pids = torch.full((n, pmax), tokenizer.pad_token_id, dtype=torch.long)
    cids = torch.full((n, cmax), tokenizer.pad_token_id, dtype=torch.long)
    pmask = torch.zeros_like(pids)
    cmask = torch.zeros_like(cids)
    for i, (p, c) in enumerate(tensors):
        pids[i, -len(p):] = p
        pmask[i, -len(p):] = 1
        cids[i, :len(c)] = c
        cmask[i, :len(c)] = 1
    return {"prompt_ids": pids.to(device), "prompt_mask": pmask.to(device),
            "completion_ids": cids.to(device), "completion_mask": cmask.to(device),
            "advantages": advantages.to(device), "old_per_token_logps": None,
            "ref_per_token_logps": None}
