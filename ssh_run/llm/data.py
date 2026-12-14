"""Remote-only download and fixed GSM8K partitions with revision and ID manifests."""
from pathlib import Path
import random
from .common import (read_json, read_jsonl, write_json, write_jsonl, file_hash, digest,
                     verify_data, run_context)


def prepare(c, assets_dir, data_dir, resume=False):
    from src.eval_metrics import gold_answer
    from datasets import load_dataset
    from huggingface_hub import HfApi, snapshot_download
    assets_dir, data_dir = Path(assets_dir).resolve(), Path(data_dir).resolve()
    existing = verify_data(data_dir) if (data_dir / 'manifest.json').exists() else None
    if existing and (existing['dataset_id'] != c['dataset_id'] or existing['dataset_config'] != c['dataset_config']
                     or existing['split_seed'] != c['split_seed']):
        raise ValueError('Existing data uses another source/split seed; supply a new --data directory')
    asset_file = assets_dir / "assets.json"
    if asset_file.exists():
        assets = read_json(asset_file)
        for key in ("model_id", "model_revision", "dataset_id", "dataset_revision", "dataset_config"):
            if assets["requested"][key] != c[key]:
                raise ValueError("Existing assets use different requested sources; use new directories")
        if not Path(assets["model_path"]).is_dir():
            raise ValueError("Cached model snapshot missing; restore cache or use new asset directory")
        print("REUSE resolved model and dataset revisions", flush=True)
    else:
        with run_context(assets_dir, c, resume=resume and assets_dir.exists()):
            api = HfApi()
            model_sha = api.model_info(c["model_id"], revision=c["model_revision"]).sha
            # Switching models must not silently move already prepared GSM8K to a newer main.
            reuse_dataset_revision = existing is not None and c['dataset_revision'] == 'main'
            dataset_sha = (existing['dataset_sha'] if reuse_dataset_revision else
                           api.dataset_info(c['dataset_id'], revision=c['dataset_revision']).sha)
            model_path = snapshot_download(c["model_id"], revision=model_sha,
                                           ignore_patterns=["*.gguf", "*.onnx", "*.h5", "*.msgpack"])
            assets = {"model_path": str(Path(model_path).resolve()), "model_sha": model_sha,
                      "dataset_sha": dataset_sha,
                      'dataset_revision_reused_from_manifest': reuse_dataset_revision,
                      "requested": {k: c[k] for k in ("model_id", "model_revision", "dataset_id",
                                                     "dataset_revision", "dataset_config")}}
            write_json(asset_file, assets)
    if (data_dir / "manifest.json").exists():
        m = verify_data(data_dir)
        if m["dataset_sha"] != assets["dataset_sha"] or m["split_seed"] != c["split_seed"]:
            raise ValueError("Existing data differs; use a new data directory")
        print("REUSE verified data splits", flush=True)
        return
    with run_context(data_dir, c, resume=resume and data_dir.exists()):
        ds = load_dataset(c["dataset_id"], c["dataset_config"], revision=assets["dataset_sha"])
        train_ids = list(range(len(ds["train"])))
        test_ids = list(range(len(ds["test"])))
        rng = random.Random(c["split_seed"])
        rng.shuffle(train_ids)
        nv = c["validation_size"]
        if len(train_ids) != 7473 or len(test_ids) != 1319:
            raise ValueError("Unexpected GSM8K official split sizes")
        # Preserve every official row while keeping duplicate question content in one partition.
        # On a corpus without duplicates this is exactly the first 500 shuffled indices.
        by_hash = {}
        for i in range(len(ds['train'])):
            by_hash.setdefault(digest(' '.join(ds['train'][i]['question'].split())), []).append(i)
        validation_ids, visited = set(), set()
        for i in train_ids:
            h = digest(' '.join(ds['train'][i]['question'].split()))
            if h in visited:
                continue
            visited.add(h)
            group = by_hash[h]
            if len(validation_ids) + len(group) <= nv:
                validation_ids.update(group)
            if len(validation_ids) == nv:
                break
        if len(validation_ids) != nv:
            raise ValueError('Cannot select exactly 500 validation rows without splitting duplicate content')
        indices = {"train": sorted(set(train_ids) - validation_ids),
                   "validation": sorted(validation_ids), "test": test_ids}
        train_hashes = {}
        ids = {}
        for split, selected in indices.items():
            source = "test" if split == "test" else "train"
            rows = []
            for index in selected:
                record = ds[source][index]
                pid = f"gsm8k:{assets['dataset_sha']}:{source}:{index}"
                qhash = digest(" ".join(record["question"].split()))
                if split == "validation" and qhash in train_hashes:
                    raise ValueError(f"Train/validation content overlap: {pid}, {train_hashes[qhash]}")
                if split == 'train':
                    train_hashes[qhash] = pid
                rows.append({"prompt_id": pid, "source_split": source, "source_index": index,
                             "question": record["question"], "gold_raw": record["answer"],
                             "gold": gold_answer(record["answer"]), "question_hash": qhash})
            split_file = data_dir / f"{split}.jsonl"
            if resume and split_file.is_file():
                if read_jsonl(split_file) != rows:
                    raise ValueError(f"Previously committed split differs: {split_file}")
            else:
                write_jsonl(split_file, rows)
            ids[split] = [r["prompt_id"] for r in rows]
        write_json(data_dir / "manifest.json", {
            "dataset_id": c["dataset_id"], "dataset_config": c["dataset_config"],
            "dataset_sha": assets["dataset_sha"], "split_seed": c["split_seed"],
            "source_sizes": {s: len(ds[s]) for s in ("train", "test")},
            "fingerprints": {s: ds[s]._fingerprint for s in ("train", "test")},
            "ids": ids, "file_hashes": {s: file_hash(data_dir / f"{s}.jsonl") for s in indices},
            "selection": "Python Random(split_seed).shuffle(train row indices); select complete normalized-question-hash groups in first-encounter order until 500 rows (skip groups exceeding remaining slots); remaining 6973 train; full test; original-index order",
            "duplicate_content_groups": sum(len(v) > 1 for v in by_hash.values()),
            "source_indices": indices,
            "duplicate_check": "source IDs unique; train/validation normalized content disjoint"})
        verify_data(data_dir)


def preflight(*args, **kwargs):
    raise RuntimeError('Use the single comprehensive run_llm.py check command')
