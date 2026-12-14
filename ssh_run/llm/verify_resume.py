"""Remote comparison of independent uninterrupted and resumed smoke runs."""
from pathlib import Path
import torch
from safetensors.torch import load_file
from .common import read_json, read_jsonl, write_json, run_context
from .train import committed_checkpoints


def identical(a, b, location="state"):
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.dtype != b.dtype or not torch.equal(a.cpu(), b.cpu()):
            raise AssertionError(f"Tensor differs at {location}")
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise AssertionError(f"Keys differ at {location}")
        for key in a:
            identical(a[key], b[key], f"{location}.{key}")
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            raise AssertionError(f"Length differs at {location}")
        for i, (x, y) in enumerate(zip(a, b)):
            identical(x, y, f"{location}[{i}]")
    elif hasattr(a, "shape"):
        import numpy as np
        if not np.array_equal(a, b):
            raise AssertionError(f"Array differs at {location}")
    elif a != b:
        raise AssertionError(f"Value differs at {location}: {a!r} != {b!r}")


def verify_resume(uninterrupted, resumed, out):
    with run_context(out, {"uninterrupted": str(Path(uninterrupted).resolve()), "resumed": str(Path(resumed).resolve())}):
        for directory in (uninterrupted, resumed):
            if read_json(Path(directory) / "status.json")["status"] != "completed":
                raise ValueError("Both smoke runs must complete")
        left, right = committed_checkpoints(uninterrupted), committed_checkpoints(resumed)
        if not left or not right:
            raise ValueError("Both smoke runs need committed checkpoints")
        if [p.name for p in left] != [p.name for p in right]:
            raise ValueError("Both runs must have the same committed rollout checkpoints")
        if read_json(Path(resumed) / "status.json").get("attempt", 0) < 2:
            raise ValueError("The resumed run must actually have at least two invocations")
        report = {"resume_equivalence": "pending", "checked_batches": [],
                  "scope": "Exact checkpoint-by-checkpoint equality on this hardware/environment; excludes timings"}
        for a, b in zip(left, right):
            sa = torch.load(a / "training_state.pt", map_location="cpu", weights_only=False)
            sb = torch.load(b / "training_state.pt", map_location="cpu", weights_only=False)
            index = sa["progress"]["rollout_batches"]
            # For a 5 -> 6 smoke, detect whether a mismatch predates recovery.
            command = sb["progress"].get("initial_environment", {}).get("command", [])
            try:
                boundary = int(command[command.index("--batches") + 1])
            except (ValueError, IndexError, TypeError):
                boundary = None
            try:
                if sa["identity"].get("purpose") != "smoke" or sb["identity"].get("purpose") != "smoke":
                    raise AssertionError("Only smoke runs are supported by this recovery check")
                identical(sa["identity"], sb["identity"], "identity")
                identical(read_jsonl(a / "responses.jsonl"), read_jsonl(b / "responses.jsonl"), "responses")
                identical(load_file(a / "adapter/adapter_model.safetensors"),
                          load_file(b / "adapter/adapter_model.safetensors"), "adapter")
                for key in ("optimizer", "scheduler", "rng", "sampler"):
                    identical(sa[key], sb[key], key)
                for key in ("rollout_batches", "optimizer_steps", "skipped_steps", "generated_responses",
                            "generated_tokens", "initial_adapter_hash"):
                    identical(sa["progress"][key], sb["progress"][key], key)
            except AssertionError as exc:
                phase = "pre_resume_prefix" if boundary is not None and index <= boundary else "continuation_or_unknown_boundary"
                report.update(resume_equivalence="failed", first_mismatching_batch=index,
                              resume_boundary=boundary, phase=phase, error=str(exc))
                write_json(Path(out) / "verification.json", report)
                raise AssertionError(f"batch={index}, phase={phase}: {exc}. See verification.json; do not ignore this failure") from exc
            report["checked_batches"].append(index)
            print(f"CHECKPOINT_EQUAL batch={index}", flush=True)
            del sa, sb
        report["resume_equivalence"] = "passed"
        write_json(Path(out) / "verification.json", report)
        print("RESUME_EQUIVALENCE_OK", flush=True)
