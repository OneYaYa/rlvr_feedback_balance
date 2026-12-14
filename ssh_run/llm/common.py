"""Configuration, immutable artifacts, provenance and explicit run lifecycle."""
import contextlib
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
import uuid

ARMS = {
    "psr": (1.0, 0.0),
    "mix75": (0.75, 0.25),
    "mixed": (0.5, 0.5),
    "mix25": (0.25, 0.75),
    "nsr": (0.0, 1.0),
}
GROUP_MEAN_BASELINE = 'group_mean'
FIXED_HALF_BASELINE = 'fixed_half'
ADVANTAGE_BASELINES = (GROUP_MEAN_BASELINE, FIXED_HALF_BASELINE)
ROOT = Path(__file__).resolve().parents[1]
PINS = {"torch": "2.7.1", "transformers": "4.52.4", "trl": "0.19.1",
        "peft": "0.15.2", "accelerate": "1.7.0", "datasets": "3.6.0"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    """Commit a complete bank atomically, exclusively, on the same filesystem.

    A hard interruption can leave a hidden draft, never a partial final bank.
    link() is atomic and refuses an existing destination (unlike replace()).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    draft = path.with_name(f".{path.name}.{uuid.uuid4().hex}.writing")
    try:
        with draft.open("x", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.link(draft, path)
    finally:
        draft.unlink(missing_ok=True)


def load_config(path, overrides=None):
    from src.eval_metrics import VERIFIER_MODES, VERIFIER_VERSION

    c = read_json(path)
    c.update({k: v for k, v in (overrides or {}).items() if v is not None})
    if c.get('schema_version') not in (3, 4):
        raise ValueError('Use an Instruct configuration with schema_version 3 or 4')
    supported = (VERIFIER_VERSION,) if c['schema_version'] == 3 else VERIFIER_MODES.values()
    if c.get('verifier_version') not in supported:
        raise ValueError(f"Verifier {c.get('verifier_version')!r} is incompatible with this config schema")
    if c.get('advantage_baseline', GROUP_MEAN_BASELINE) not in ADVANTAGE_BASELINES:
        raise ValueError(f'advantage_baseline must be one of {ADVANTAGE_BASELINES}')
    required = {"group_size": 6,
                "train_size": 6973, "validation_size": 500, "test_size": 1319,
                "lora_rank": 8, "lora_alpha": 16, "lora_dropout": 0.0,
                "scale_rewards": False, "advantage_rescale": 1.0, "loss_type": "dr_grpo", "beta": 0.0,
                "num_iterations": 1, "train_temperature": 1.0, "train_top_p": 1.0,
                "top_k": 0, "eval_temperature": 0.8, "eval_top_p": 0.95,
                "eval_n": 6, "disable_dropout": True, "scheduler": "constant",
                "warmup_ratio": 0, "epsilon": 0.2, "do_sample": True, "weight_decay": 0,
                "prompt_style": "chat"}
    for key, expected in required.items():
        if c.get(key) != expected:
            raise ValueError(f"Experiment invariant {key} must be {expected!r}")
    if c["lora_targets"] != ["q_proj", "k_proj", "v_proj", "o_proj"]:
        raise ValueError("Use the four attention LoRA targets specified by the proposal")
    for key in ("prompts_per_rollout", "generation_microbatch", "loss_microbatch",
                "max_prompt_tokens", "max_completion_tokens", "bootstrap_replicates", "save_every"):
        if not isinstance(c[key], int) or c[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    n = c["prompts_per_rollout"] * c["group_size"]
    if n % c["loss_microbatch"]:
        raise ValueError("training microbatch must divide full rollout responses (questions * 6)")
    if (not math.isfinite(c['num_train_epochs']) or c["num_train_epochs"] <= 0
        or not isinstance(c['validation_every'], int) or c["validation_every"] < 0):
        raise ValueError("epochs must be positive; validation interval must be nonnegative")
    for key in ("max_rollout_batches", "limit_train_questions"):
        if c[key] is not None and (not isinstance(c[key], int) or c[key] < 1):
            raise ValueError(f"{key} must be a positive integer or null")
    if any(not math.isfinite(c[k]) or c[k] <= 0 for k in ('learning_rate', 'max_grad_norm')):
        raise ValueError("Learning rate and gradient norm cap must be positive")
    if c["prompt"].count("{question}") != 1:
        raise ValueError("Prompt must contain exactly one {question} placeholder")
    if c['prompt'] != '{question}' or not isinstance(c['system_prompt'], str) or not c['system_prompt'].strip():
        raise ValueError('Instruct user content must be exactly {question}; fixed instructions belong in system_prompt')
    if '{question}' in c['system_prompt']:
        raise ValueError('system_prompt must not contain question substitutions')
    if (c['dataset_id'], c['dataset_config']) != ('openai/gsm8k', 'main'):
        raise ValueError('This comparison supports only openai/gsm8k main')
    return c


def versions():
    names = list(PINS) + ["huggingface-hub", "numpy", "matplotlib", "safetensors"]
    result = {}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def require_versions():
    actual = versions()
    bad = {k: (v, actual[k]) for k, v in PINS.items() if (actual[k] or "").split("+")[0] != v}
    if bad:
        raise RuntimeError(f"Unvalidated dependency versions (expected, actual): {bad}. See requirements-llm.txt")


def code_hashes():
    paths = [ROOT / "run_llm.py", ROOT / "src/eval_metrics.py", ROOT / "requirements-llm.txt"]
    paths += sorted((ROOT / "llm").glob("*.py"))
    paths += sorted((ROOT / "scripts").glob("*.sh"))
    return {str(p.relative_to(ROOT)): file_hash(p) for p in paths}


def hardware_info():
    import torch
    prop = torch.cuda.get_device_properties(0)
    return {"gpu": prop.name, "vram_gib": prop.total_memory / 1024**3,
            "capability": list(torch.cuda.get_device_capability(0)),
            "torch_cuda": torch.version.cuda, "compiled_arches": torch.cuda.get_arch_list(),
            "runtime": {
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
                "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
                "math_sdp": torch.backends.cuda.math_sdp_enabled(),
                "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
                "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
                "cudnn_sdp": torch.backends.cuda.cudnn_sdp_enabled(),
                "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                "tf32_cudnn": torch.backends.cudnn.allow_tf32,
                "cudnn_benchmark": torch.backends.cudnn.benchmark}}


def metadata():
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    try:
        packages = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True,
                                          stderr=subprocess.DEVNULL).splitlines()
    except (OSError, subprocess.CalledProcessError):
        packages = None
    return {"command": sys.argv, "cwd": str(Path.cwd()), "python": platform.python_version(),
            "platform": platform.platform(), "versions": versions(), "git_commit": git("rev-parse", "HEAD"),
            "git_status": git("status", "--short"), "code_hashes": code_hashes(),
            "pip_freeze": packages, "time_utc": utc()}


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Tee:
    def __init__(self, terminal, file):
        self.terminal, self.file = terminal, file

    def write(self, text):
        self.terminal.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.terminal.flush()
        self.file.flush()


@contextlib.contextmanager
def run_context(out, config, resume=False):
    """Never replace a prior run silently. One writer per directory (POSIX flock)."""
    import fcntl
    out = Path(out)
    if resume:
        if not (out / "status.json").exists():
            raise ValueError(f"Cannot resume without status.json: {out}")
    else:
        out.mkdir(parents=True, exist_ok=False)
    with (out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f"Another process owns {out}") from e
        old = read_json(out / "status.json") if resume else {}
        if resume and read_json(out / "config.json") != config:
            raise ValueError("Resume configuration differs from saved config")
        attempt = int(old.get("attempt", 0)) + 1
        while (out / f"invocation-{attempt:03d}.json").exists() or (out / f"console-attempt-{attempt:03d}.log").exists():
            attempt += 1
        log = out / f"console-attempt-{attempt:03d}.log"
        write_json(out / f"invocation-{attempt:03d}.json", metadata())
        if not resume:
            write_json(out / "config.json", config)
        state = {"status": "running", "attempt": attempt, "pid": os.getpid(),
                 "started_at": utc(), "log": str(log), "config_hash": digest(config)}
        started = time.perf_counter()
        write_json(out / "status.json", state)
        attempt_status = out / f"status-attempt-{attempt:03d}.json"
        write_json(attempt_status, state)
        with log.open("x", encoding="utf-8") as stream:
            with contextlib.redirect_stdout(Tee(sys.stdout, stream)), contextlib.redirect_stderr(Tee(sys.stderr, stream)):
                try:
                    yield out
                except BaseException as exc:
                    state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                                 error=repr(exc), finished_at=utc(), elapsed_seconds=time.perf_counter() - started)
                    write_json(out / "status.json", state)
                    write_json(attempt_status, state)
                    traceback.print_exc()
                    raise
                else:
                    state.update(status="completed", finished_at=utc(), elapsed_seconds=time.perf_counter() - started)
                    write_json(out / "status.json", state)
                    write_json(attempt_status, state)
                    print(f"COMPLETED {out}", flush=True)


def verify_data(data):
    data = Path(data)
    manifest = read_json(data / "manifest.json")
    if set(manifest["file_hashes"]) != {"train", "validation", "test"}:
        raise ValueError("Manifest must contain train, validation and test")
    if (manifest['dataset_id'], manifest['dataset_config'], manifest['source_sizes']) != (
        'openai/gsm8k', 'main', {'train': 7473, 'test': 1319}):
        raise ValueError('Expected the complete official GSM8K main dataset')
    seen_ids, seen_questions = set(), set()
    for split, expected_size in (("train", 6973), ("validation", 500), ("test", 1319)):
        sha = manifest["file_hashes"][split]
        if file_hash(data / f"{split}.jsonl") != sha:
            raise ValueError(f"Data hash mismatch: {split}")
        rows = read_jsonl(data / f"{split}.jsonl")
        if len(rows) != expected_size or [r["prompt_id"] for r in rows] != manifest["ids"][split]:
            raise ValueError(f"Data count/ID manifest mismatch: {split}")
        source = "test" if split == "test" else "train"
        for row in rows:
            if row["source_split"] != source:
                raise ValueError(f"Invalid source split: {row['prompt_id']}")
            qhash = digest(" ".join(row["question"].split()))
            if qhash != row["question_hash"] or row["prompt_id"] in seen_ids:
                raise ValueError(f"Duplicate or changed question: {row['prompt_id']}")
            seen_ids.add(row["prompt_id"])
            seen_questions.add(qhash)
        source_indices = [r['source_index'] for r in rows]
        if (len(set(source_indices)) != expected_size
            or source_indices != manifest['source_indices'][split]
            or any(not 0 <= i < manifest['source_sizes'][source] for i in source_indices)):
            raise ValueError(f'Invalid original source row indices: {split}')
    train = read_jsonl(data / "train.jsonl")
    val = read_jsonl(data / "validation.jsonl")
    if {r['source_index'] for r in train} & {r['source_index'] for r in val}:
        raise ValueError("Train/validation source rows overlap")
    if {r['question_hash'] for r in train} & {r['question_hash'] for r in val}:
        raise ValueError("Train/validation question content overlaps; no silent deduplication")
    return manifest


def load_plan(path):
    raise RuntimeError('Frozen stage plans are retired. Use run_llm.py train --config --method --output-dir')
