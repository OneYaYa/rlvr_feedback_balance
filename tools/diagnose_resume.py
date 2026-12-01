"""Remote, read-only prefix diagnosis using already committed JSON artifacts.

No torch import, model load, generation or GPU work. Does NOT certify recovery.
This standalone tool is outside the experiment's executable code hash list, so
uploading only this file does not change the identity of existing training runs.
"""
import argparse
import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def committed(root):
    return {int(p.name.removeprefix("batch-")): p
            for p in (Path(root) / "checkpoints").glob("batch-*")
            if p.is_dir() and p.name.removeprefix("batch-").isdigit() and (p / "COMMITTED").exists()}


def diagnose(uninterrupted, resumed, prefix_batch):
    left, right = committed(uninterrupted), committed(resumed)
    if prefix_batch < 1 or prefix_batch not in left or prefix_batch not in right:
        raise ValueError("Both runs must have the requested committed pre-resume prefix checkpoint")
    rows = []
    for batch in sorted(set(left) & set(right)):
        a, b = left[batch], right[batch]
        ma, mb = read_json(a / "metrics.json"), read_json(b / "metrics.json")
        pa, pb = read_json(a / "progress.json"), read_json(b / "progress.json")
        ra, rb = read_jsonl(a / "responses.jsonl"), read_jsonl(b / "responses.jsonl")
        first_response_difference = next((i for i in range(min(len(ra), len(rb))) if ra[i] != rb[i]), None)
        rows.append({
            "batch": batch,
            "initial_adapter_hash_equal": pa["initial_adapter_hash"] == pb["initial_adapter_hash"],
            "prompt_sample_ids_equal": [(r["prompt_id"], r["sample_index"]) for r in ra]
                                     == [(r["prompt_id"], r["sample_index"]) for r in rb],
            "responses_equal": ra == rb,
            "rewards_equal": [r["reward"] for r in ra] == [r["reward"] for r in rb],
            "first_response_difference_index": first_response_difference,
            "record_counts": [len(ra), len(rb)],
            "recorded_adapter_hash_equal": ma["adapter_hash"] == mb["adapter_hash"],
            "optimizer_steps": [pa["optimizer_steps"], pb["optimizer_steps"]],
            "skipped_steps": [pa["skipped_steps"], pb["skipped_steps"]],
            "cumulative_tokens": [pa["generated_tokens"], pb["generated_tokens"]],
            "grad_norm_before_clip": [ma["lora_grad_norm_before_clip"], mb["lora_grad_norm_before_clip"]],
        })
    def first_difference(key):
        return next((r["batch"] for r in rows if not r[key]), None)
    prefix = next(r for r in rows if r["batch"] == prefix_batch)
    same_prefix = (prefix["initial_adapter_hash_equal"] and prefix["prompt_sample_ids_equal"]
                   and prefix["responses_equal"] and prefix["recorded_adapter_hash_equal"])
    return {
        "kind": "diagnosis_only_not_resume_verification",
        "uninterrupted": str(Path(uninterrupted).resolve()), "resumed": str(Path(resumed).resolve()),
        "prefix_batch": prefix_batch,
        "recorded_prefix_comparison_equal": same_prefix,
        "first_initial_adapter_difference": first_difference("initial_adapter_hash_equal"),
        "first_prompt_sample_difference": first_difference("prompt_sample_ids_equal"),
        "first_response_difference": first_difference("responses_equal"),
        "first_recorded_adapter_difference": first_difference("recorded_adapter_hash_equal"),
        "checkpoints_only_uninterrupted": sorted(set(left) - set(right)),
        "checkpoints_only_resumed": sorted(set(right) - set(left)),
        "batches": rows,
        "interpretation": (
            "前缀已不同：这组对照不能单独归因于恢复；先排查独立运行的初始化、输入、配置及数值确定性。"
            if not same_prefix else
            "已记录前缀相同：仍须比较同一恢复边界的 optimizer、scheduler、RNG 与 sampler，才能定位恢复差异。"),
        "limitations": "Compares recorded hashes and raw JSON, not checkpoint tensors or RNG state; never marks recovery passed.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uninterrupted", required=True)
    parser.add_argument("--resumed", required=True)
    parser.add_argument("--prefix-batch", type=int, default=5)
    parser.add_argument("--out", help="Optional new JSON report file; refuses overwrite")
    args = parser.parse_args()
    report = diagnose(args.uninterrupted, args.resumed, args.prefix_batch)
    print("左右顺序：连续跑 / 续跑；以下仅诊断，不表示恢复验证通过。")
    for row in report["batches"]:
        print(f"batch={row['batch']} initial_same={row['initial_adapter_hash_equal']} "
              f"prompts_same={row['prompt_sample_ids_equal']} responses_same={row['responses_equal']} "
              f"adapter_same={row['recorded_adapter_hash_equal']} optimizer={row['optimizer_steps']} "
              f"tokens={row['cumulative_tokens']} grad={row['grad_norm_before_clip']}")
    print("首次回答差异 batch：", report["first_response_difference"])
    print("首次已记录权重 hash 差异 batch：", report["first_recorded_adapter_difference"])
    print(report["interpretation"])
    if args.out:
        with Path(args.out).open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        print("DIAGNOSTIC_SAVED", args.out)


if __name__ == "__main__":
    main()
