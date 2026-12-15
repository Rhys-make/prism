"""Compress each prepared image once per ratio, then export shared QA manifests."""

import argparse
from contextlib import contextmanager
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import random
import sqlite3

from prepare_llava_data import DATASETS, SPLITS, RATIOS, digest, file_hash, write_json, write_row


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def quota_assignment(groups, seed):
    """Balance both datasets exactly (up to one image), keeping shared images together."""
    if set(groups) != set(DATASETS):
        raise ValueError("Expected the two LLaVA training image groups")
    shared = groups[DATASETS[0]] & groups[DATASETS[1]]
    assigned = {}

    def allocate(uids, quotas, label):
        ordered = sorted(uids)
        random.Random(digest(["train_quota_v2", seed, label])).shuffle(ordered)
        if sum(quotas) != len(ordered) or min(quotas) < 0:
            raise ValueError("Invalid image quotas")
        offset = 0
        for ratio, count in zip(RATIOS, quotas):
            for uid in ordered[offset:offset + count]:
                assigned[uid] = ratio
            offset += count

    def quotas(n):
        base, extra = divmod(n, len(RATIOS))
        return [base + (i < extra) for i in range(len(RATIOS))]

    common_counts = quotas(len(shared))
    allocate(shared, common_counts, "shared")
    for dataset in DATASETS:
        remaining = [n - s for n, s in zip(quotas(len(groups[dataset])), common_counts)]
        allocate(groups[dataset] - shared, remaining, dataset)
    return assigned


def build_train_assignment(root, seed):
    groups = {}
    for dataset in DATASETS:
        groups[dataset] = set()
        for row in read_jsonl(root / "splits" / dataset / "train.jsonl"):
            if row.get("split") != "train" or not row.get("image_uid"):
                raise ValueError("Invalid training split record")
            groups[dataset].add(row["image_uid"])
    return quota_assignment(groups, seed)


def assignment_hash(assigned):
    h = hashlib.sha256()
    for uid, ratio in sorted(assigned.items()):
        h.update((json.dumps([uid, ratio], separators=(",", ":")) + "\n").encode("utf-8"))
    return h.hexdigest()


def save_assignment(root, assigned):
    path = root / "train_ratio_assignment.jsonl"
    expected = ({"image_uid": uid, "retain_ratio": ratio} for uid, ratio in sorted(assigned.items()))
    if path.exists():
        if any(a != b for a, b in zip_longest(read_jsonl(path), expected)):
            raise ValueError("Saved training ratio assignment changed; refusing resume")
        return
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in expected:
            write_row(f, row)
    tmp.replace(path)


def selected_ratios(item, policy, seed, assigned=None):
    if policy not in ("all4", "train1_eval4"):
        raise ValueError(f"Unknown ratio policy: {policy}")
    if item.get("split") not in SPLITS or not item.get("image_uid"):
        raise ValueError("Ratio assignment requires image_uid and a valid split")
    if policy == "train1_eval4" and item["split"] == "train":
        if assigned is None or item["image_uid"] not in assigned:
            raise ValueError("Training image missing from fixed quota assignment")
        return (assigned[item["image_uid"]],)
    return RATIOS


def compression_plan(root, policy, seed, assigned=None):
    if policy == "train1_eval4" and assigned is None:
        assigned = build_train_assignment(root, seed)
    counts = {s: {str(r): 0 for r in RATIOS} for s in SPLITS}
    images = {s: 0 for s in SPLITS}
    nbytes = 0
    for item in read_jsonl(root / "image_registry.jsonl"):
        ratios = selected_ratios(item, policy, seed, assigned)
        images[item["split"]] += 1
        for ratio in ratios:
            counts[item["split"]][str(ratio)] += 1
            tokens = round(576 * ratio)
            nbytes += tokens * 1024 + tokens * 2 + 576 * 2 + (tokens + 1) * 4
    if policy == "train1_eval4" and images["train"] != len(assigned):
        raise ValueError("Training registry and assignment counts disagree")
    by_dataset = {}
    if policy == "train1_eval4":
        for dataset in DATASETS:
            unique = {r: set() for r in RATIOS}
            records = {str(r): 0 for r in RATIOS}
            for row in read_jsonl(root / "splits" / dataset / "train.jsonl"):
                ratio = assigned[row["image_uid"]]
                unique[ratio].add(row["image_uid"])
                records[str(ratio)] += 1
            sizes = {str(r): len(uids) for r, uids in unique.items()}
            if max(sizes.values()) - min(sizes.values()) > 1:
                raise ValueError("Training image quotas are not balanced")
            by_dataset[dataset] = {"images_by_ratio": sizes, "records_by_ratio": records}
    return {"ratio_policy": policy, "ratio_assignment": "train_quota_v2" if assigned is not None else "all4",
            "training_by_dataset": by_dataset, "unique_images_by_split": images,
            "feature_counts_by_split_and_ratio": counts,
            "expected_features": sum(sum(c.values()) for c in counts.values()),
            "estimated_binary_gib": round(nbytes / 1024**3, 2),
            "estimate_excludes": "QA manifests, SQLite databases, logs and checkpoints"}


def verify_prepared(root):
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if cfg.get("status") != "prepared":
        raise ValueError("Data preparation did not finish")
    if file_hash(root / "image_registry.jsonl") != cfg["registry_sha256"]:
        raise ValueError("Image registry changed")
    for name, sha in cfg["split_sha256"].items():
        if file_hash(root / name) != sha:
            raise ValueError(f"Split manifest changed: {name}")
    return cfg


@contextmanager
def single_writer(root):
    lock = root / "compression.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"Lock exists: {lock}. Confirm no writer is running before removing a stale lock.") from exc
    try:
        os.write(fd, str(os.getpid()).encode("ascii"))
        os.close(fd)
        yield
    finally:
        lock.unlink()


def validate_storage(folder, row):
    sizes = {"int8": 1, "float16": 2, "int16": 2, "int32": 4, "float32": 4}
    n = row["compressed_token_count"]
    if row.get("source_encoding") != "csr_binary_patch_i16":
        raise ValueError("Source tracing must be enabled")
    if row["features"]["shape"] != [n, 1024] or row["feature_scales"]["shape"] != [n, 1]:
        raise ValueError("Unexpected CLIP/scale shape")
    if row["source_offsets"]["numel"] != n + 1 or row["source_indices"]["numel"] != 576:
        raise ValueError("Invalid CSR dimensions")
    for field in ("features", "feature_scales", "source_indices", "source_offsets"):
        spec = row[field]
        if math.prod(spec["shape"]) != spec["numel"] or spec["offset"] < 0:
            raise ValueError(f"Invalid tensor metadata: {field}")
        path = folder / spec["path"]
        if path.stat().st_size < spec["offset"] + spec["numel"] * sizes[spec["dtype"]]:
            raise ValueError(f"Truncated binary file: {path}")


def export_manifests(root, cache, contract, prepared_root=None, assigned=None):
    prepared_root = root if prepared_root is None else prepared_root
    policy, seed = contract.get("ratio_policy", "all4"), contract.get("seed", 42)
    if policy == "train1_eval4" and assigned is None:
        assigned = build_train_assignment(prepared_root, seed)
    count = 0
    for dataset in DATASETS:
        for split in SPLITS:
            source = prepared_root / "splits" / dataset / f"{split}.jsonl"
            expected = {r: 0 for r in RATIOS}
            for record in read_jsonl(source):
                if record.get("split") != split:
                    raise ValueError("Split file and record disagree")
                for ratio in selected_ratios(record, policy, seed, assigned):
                    expected[ratio] += 1
            for ratio in RATIOS:
                folder = root / "compressed" / dataset / split / f"retain{round(ratio * 100)}"
                folder.mkdir(parents=True, exist_ok=True)
                target = folder / "manifest.jsonl"
                tmp = target.with_suffix(".jsonl.tmp")
                seen = 0
                with tmp.open("w", encoding="utf-8") as f:
                    write_row(f, {"meta": {**contract, "dataset": dataset, "split": split,
                                          "retain_ratio": ratio, "preassigned_split": True}})
                    for record in read_jsonl(source):
                        if ratio not in selected_ratios(record, policy, seed, assigned):
                            continue
                        found = cache.execute("SELECT payload FROM features WHERE uid=? AND ratio=?",
                                              (record["image_uid"], ratio)).fetchone()
                        if found is None:
                            raise ValueError(f"Missing feature: {record['image_uid']} / {ratio}")
                        feature = json.loads(found[0])
                        feature_dir = root / "features" / f"retain{round(ratio * 100)}"
                        validate_storage(feature_dir, feature)
                        for key in ("features", "feature_scales", "source_indices", "source_offsets"):
                            feature[key]["path"] = os.path.relpath(feature_dir / feature[key]["path"], folder)
                        write_row(f, {**record, **feature, "sample_id": record["record_uid"]})
                        seen += 1
                if seen != expected[ratio]:
                    raise ValueError("Export count mismatch")
                tmp.replace(target)
                count += seen
    return count


def run(args):
    prepared_root = Path(args.prepared_dir).resolve()
    cfg = verify_prepared(prepared_root)
    if cfg.get("pilot") and not args.allow_pilot:
        raise ValueError("Pilot data: pass --allow_pilot for a smoke check, never formal training")
    if args.output_dir:
        root = Path(args.output_dir).resolve()
    else:
        root = prepared_root / "train1_eval4_balanced" if args.ratio_policy == "train1_eval4" else prepared_root
    if args.ratio_policy == "train1_eval4" and root == prepared_root:
        raise ValueError("Use a separate compression output directory for the new policy")
    assigned = build_train_assignment(prepared_root, cfg["seed"]) if args.ratio_policy == "train1_eval4" else None
    plan = compression_plan(prepared_root, args.ratio_policy, cfg["seed"], assigned)
    print(json.dumps({**plan, "output_dir": str(root)}, indent=2), flush=True)
    if args.plan_only:
        return
    model_path = Path(args.clip_model_path).resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(model_path)
    model_files = sorted(p for p in model_path.rglob("*") if p.is_file())
    # Store model file fingerprints without repeatedly hashing multi-GB weights.
    contract = {"prepared_registry_sha256": cfg["registry_sha256"], "split_sha256": cfg["split_sha256"],
                "ratio_policy": args.ratio_policy, "ratio_assignment": plan["ratio_assignment"],
                "train_assignment_sha256": assignment_hash(assigned) if assigned is not None else None,
                "clip_model_path": str(model_path), "vision_feature_layer": -2,
                "vision_feature_select_strategy": "default", "retain_ratios": list(RATIOS),
                "feature_storage": "int8", "output_format": "bin", "source_tracing": True,
                "total_tokens": 576, "num_layers": 24, "max_drop": 450, "seed": cfg["seed"],
                "pilot": cfg["pilot"], "compression_method": "tome",
                "model_files": {str(p.relative_to(model_path)): [p.stat().st_size, p.stat().st_mtime_ns]
                                for p in model_files},
                "code_sha256": {name: file_hash(Path(__file__).parent / name) for name in
                                ("edge/pipeline.py", "edge/cna.py", "edge/tome/merge.py", "edge/tome/patch/clip.py",
                                 "compress_llava_prepared.py")}}
    root.mkdir(parents=True, exist_ok=True)
    (root / "audit").mkdir(exist_ok=True)
    with single_writer(root):
        contract_path = root / "compression_config.json"
        if contract_path.exists():
            if json.loads(contract_path.read_text(encoding="utf-8")) != contract:
                raise ValueError("Resume configuration/code/model files changed; use a new dataset version")
        else:
            write_json(contract_path, contract)
        if assigned is not None:
            save_assignment(root, assigned)
        cache = sqlite3.connect(root / "feature_cache.sqlite")
        try:
            cache.execute("CREATE TABLE IF NOT EXISTS features(uid TEXT, ratio REAL, payload TEXT, PRIMARY KEY(uid,ratio))")
            generate(root, cfg, args, cache, prepared_root, assigned)
            expected = plan["expected_features"]
            actual = cache.execute("SELECT COUNT(*) FROM features").fetchone()[0]
            if actual != expected:
                print(f"[PARTIAL] {actual}/{expected} image-ratio features. No training manifests exported.")
                return
            count = export_manifests(root, cache, contract, prepared_root, assigned)
            write_json(root / "audit/compression_validation.json", {
                "status": "complete", "pilot": cfg["pilot"], "unique_image_ratio_features": actual,
                "qa_ratio_records": count, "ratio_policy": args.ratio_policy,
                "all_four_ratios_exported": args.ratio_policy == "all4",
                "eval_four_ratios_exported": True, "plan": plan,
                "checks": "manifest pairing, binary lengths/shapes; generated tensors and CSR checked before storage",
                "timing_note": "legacy inference_ms is not CUDA-synchronized; not a latency benchmark"})
            print(f"[DONE] {actual} shared features; {count} QA-ratio records. No training run.")
        finally:
            cache.close()


def generate(root, cfg, args, cache, prepared_root=None, assigned=None):
    # Delayed imports: preparation/export helpers and tests never initialize CUDA.
    import torch
    from edge.pipeline import build_model, infer_compressed_features, build_feature_payload, write_binary_payload
    from edge.cna import CNA_Allocator

    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("Compression requires an explicitly available CUDA GPU; no automatic CPU fallback")
    torch.manual_seed(cfg["seed"])
    model = processor = dtype = None
    allocator = CNA_Allocator(num_layers=24, total_tokens=576, max_drop=450)
    prepared_root = root if prepared_root is None else prepared_root
    for index, item in enumerate(read_jsonl(prepared_root / "image_registry.jsonl")):
        if args.max_images > 0 and index >= args.max_images:
            break
        for ratio in selected_ratios(item, args.ratio_policy, cfg["seed"], assigned):
            folder = root / "features" / f"retain{round(ratio * 100)}"
            found = cache.execute("SELECT payload FROM features WHERE uid=? AND ratio=?",
                                  (item["image_uid"], ratio)).fetchone()
            if found:
                validate_storage(folder, json.loads(found[0]))
                continue
            if model is None:
                model, processor, dtype = build_model(args.clip_model_path, args.device, trace_source=True)
            if file_hash(item["image_path"]) != item["file_sha256"]:
                raise ValueError(f"Source image changed: {item['image_path']}")
            features, ms, keep, drop, actual, actual_drop, schedule, source = infer_compressed_features(
                model, processor, dtype, args.device, item["image_path"], ratio, allocator, -2)
            if not torch.isfinite(features).all() or actual != keep:
                raise ValueError("Non-finite features or target token count mismatch")
            offsets, indices = source["source_offsets"].long(), source["source_indices"].long()
            if offsets.numel() != actual + 1 or offsets[0] != 0 or offsets[-1] != indices.numel():
                raise ValueError("Invalid source offsets")
            if not (offsets[1:] > offsets[:-1]).all() or not torch.equal(indices.sort().values, torch.arange(576)):
                raise ValueError("CSR must partition all 576 original patches exactly once")
            folder.mkdir(parents=True, exist_ok=True)
            row = write_binary_payload(str(folder), build_feature_payload(features, "int8"), source)
            row.update({"retain_ratio": ratio, "actual_retain_ratio": actual / 576,
                        "target_keep_tokens": keep, "actual_keep_tokens": actual,
                        "compressed_token_count": actual, "drop_tokens": drop, "actual_drop_tokens": actual_drop,
                        "vision_feature_layer": -2, "vision_feature_select_strategy": "default",
                        "compression_method": "tome", "r_list": schedule, "inference_ms": ms})
            validate_storage(folder, row)
            cache.execute("INSERT INTO features VALUES (?,?,?)", (item["image_uid"], ratio, json.dumps(row)))
            cache.commit()
        if (index + 1) % 100 == 0:
            print(f"[COMPRESS] {index + 1} unique images", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared_dir", required=True)
    p.add_argument("--clip_model_path", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max_images", type=int, default=0, help="Smoke check; incomplete caches are not exported")
    p.add_argument("--allow_pilot", action="store_true")
    p.add_argument("--ratio_policy", choices=("all4", "train1_eval4"), default="all4")
    p.add_argument("--output_dir", help="Separate feature/cache/manifest output; preparation is never copied")
    p.add_argument("--plan_only", action="store_true", help="Read-only counts and size estimate; no CUDA/model loading")
    run(p.parse_args())


if __name__ == "__main__":
    main()
