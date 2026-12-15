"""Rebuild all three POPE evaluation sets without changing training data."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SPLITS = ("adversarial", "popular", "random")
RATIOS = (0.2, 0.4, 0.6, 0.8)
FIELDS = ("source_data_path", "image_folder", "clip_model_path", "seed",
          "total_tokens", "max_drop", "vision_feature_layer", "feature_storage",
          "output_format", "source_tracing", "retain_ratios", "dataset")
BYTES = {"int8": 1, "int16": 2, "int32": 4, "int64": 8,
         "float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}


def read_manifest(path):
    meta, rows = None, {}
    if not path.exists():
        return meta, rows
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "meta" in row:
                if meta is not None:
                    raise ValueError(f"Duplicate metadata: {path}")
                meta = row["meta"]
                continue
            sid = row["sample_id"]
            if not isinstance(sid, int) or sid in rows:
                raise ValueError(f"Invalid/duplicate sample_id at {path}:{number}")
            rows[sid] = row
    if meta is None:
        raise ValueError(f"Missing metadata: {path}")
    return meta, rows


def signature(row):
    return (str(row["image_id"]), json.dumps(row["conversations"], sort_keys=True))


def check_payload(row, shard):
    if "sample_path" in row:
        if not Path(row["sample_path"]).is_file():
            raise ValueError(f"Missing tensor file: {row['sample_path']}")
        return
    fields = ["features", "source_indices", "source_offsets"]
    if row["compressed_feature_storage"] == "int8_symmetric_per_token":
        fields.append("feature_scales")
    for name in fields:
        item = row[name]
        path = (shard / item["path"]).resolve()
        if path.parent != shard.resolve():
            raise ValueError(f"Unexpected payload location: {path}")
        offset, numel = int(item["offset"]), int(item["numel"])
        if offset < 0 or numel <= 0 or math.prod(item["shape"]) != numel:
            raise ValueError(f"Invalid binary descriptor: {name}")
        end = offset + numel * BYTES[item["dtype"]]
        if not path.is_file() or path.stat().st_size < end:
            raise ValueError(f"Missing/truncated payload: {path}")


def validate_output(out, expected, complete=False):
    counts = {}
    for ratio in RATIOS:
        shard = out / f"retain{round(ratio * 100)}"
        meta, rows = read_manifest(shard / "manifest.jsonl")
        if meta is not None and (meta.get("assignment_mode") != "all_ratios"
                                 or float(meta["retain_ratio"]) != ratio):
            raise ValueError(f"Not a paired shard: {shard}")
        for sid, row in rows.items():
            if sid not in expected or signature(row) != expected[sid]:
                raise ValueError(f"Sample identity changed: {shard}, id={sid}")
            if float(row["retain_ratio"]) != ratio:
                raise ValueError(f"Incorrect retention ratio: {shard}, id={sid}")
            check_payload(row, shard)
        if complete and set(rows) != set(expected):
            raise ValueError(f"Incomplete {shard}: {len(rows)}/{len(expected)}; inspect skip logs")
        counts[str(ratio)] = len(rows)
    return counts


def resolve_feature_layer(meta, rows, location):
    """Recover legacy metadata only when every sample provides consistent evidence."""
    result = dict(meta)
    known = [row.get("vision_feature_layer") for row in rows.values()]
    values = {v for v in known if v is not None}
    if len(values) > 1:
        raise ValueError(f"Conflicting per-sample vision_feature_layer: {location}: {values}")
    layer = result.get("vision_feature_layer")
    if layer is not None:
        if values and values != {layer}:
            raise ValueError(f"Metadata/sample vision_feature_layer mismatch: {location}")
    elif known and all(v is not None for v in known) and len(values) == 1:
        layer = next(iter(values))
        print(f"[METADATA] {location}: recovered vision_feature_layer={layer} from all sample records", flush=True)
    else:
        raise ValueError(
            f"Cannot establish vision_feature_layer for {location}: metadata is missing and "
            f"only {sum(v is not None for v in known)}/{len(known)} records specify it. "
            "Check the original generation command/code; do not assume -2 or edit old manifests."
        )
    if not isinstance(layer, int) or isinstance(layer, bool):
        raise ValueError(f"Invalid vision_feature_layer in {location}: {layer!r}")
    result["vision_feature_layer"] = layer
    return result


def make_plan(args, pipeline):
    plans = []
    for split in SPLITS:
        old = (Path(args.source_root) / f"pope_{split}").resolve()
        out = (Path(args.output_root) / f"pope_{split}").resolve()
        if old == out or old in out.parents or out in old.parents:
            raise ValueError("Source and destination must be separate directories")
        metas, expected = [], {}
        fresh = getattr(args, "fresh_from_annotations", False)
        if fresh:
            if args.vision_feature_layer is None:
                raise ValueError("Fresh generation requires explicit --vision_feature_layer (e.g. -2)")
            metas.append({
                "source_data_path": str(Path(args.annotations_root) / f"coco_pope_{split}.json"),
                "image_folder": args.image_folder, "clip_model_path": args.clip_model_path,
                "seed": 42, "total_tokens": 576, "max_drop": 450, "num_layers": 24,
                "vision_feature_layer": args.vision_feature_layer,
                "feature_storage": "int8", "output_format": "bin",
                "source_tracing": True, "retain_ratios": list(RATIOS), "dataset": "pope",
            })
        for ratio in (() if fresh else RATIOS):
            meta, rows = read_manifest(old / f"retain{round(ratio * 100)}" / "manifest.jsonl")
            if meta is None or not rows:
                raise ValueError(f"Missing/empty original shard: {old}, ratio={ratio}")
            if float(meta["retain_ratio"]) != ratio:
                raise ValueError(f"Incorrect original shard ratio: {old}")
            meta = resolve_feature_layer(meta, rows, f"{old}/retain{round(ratio * 100)}")
            missing = [field for field in FIELDS if meta.get(field) is None]
            if missing:
                raise ValueError(f"Missing original configuration in {old}: {missing}; inspect metadata before rebuilding")
            metas.append(meta)
            for sid, row in rows.items():
                sig = signature(row)
                if sid in expected and expected[sid] != sig:
                    raise ValueError(f"Conflicting original sample_id: {old}, id={sid}")
                expected[sid] = sig
        meta = metas[0]
        for other in metas[1:]:
            for field in (*FIELDS, "num_layers"):
                if other.get(field) != meta.get(field):
                    raise ValueError(f"Original configuration differs: {old}, {field}")
        if meta.get("dataset") != "pope" or meta.get("source_tracing") is not True:
            raise ValueError(f"Expected source-traced POPE dataset: {old}")
        if sorted(meta["retain_ratios"]) != list(RATIOS):
            raise ValueError(f"Unexpected ratios: {old}")
        for field in ("source_data_path", "image_folder", "clip_model_path"):
            if not Path(meta[field]).exists():
                raise FileNotFoundError(meta[field])
        samples = [pipeline.normalize_pope_sample(s)
                   for s in pipeline.load_dataset(meta["source_data_path"])]
        if not samples:
            raise ValueError(f"Empty annotations: {meta['source_data_path']}")
        if fresh:
            expected = {
                sid: (str(sample.get("image", f"sample_{sid}")),
                      json.dumps(sample["conversations"], sort_keys=True))
                for sid, sample in enumerate(samples)
            }
        if set(expected) != set(range(len(samples))):
            raise ValueError(f"{old}: original coverage differs from full annotations; refusing silent sample changes")
        for sid, sample in enumerate(samples):
            sig = (str(sample.get("image", f"sample_{sid}")),
                   json.dumps(sample["conversations"], sort_keys=True))
            if sig != expected[sid]:
                raise ValueError(f"Annotations changed since original generation: {old}, id={sid}")
            image = pipeline.resolve_image_path(meta["image_folder"], sample)
            if image is None or not Path(image).is_file():
                raise FileNotFoundError(f"Missing image for {split}, id={sid}: {image}")
        command = [sys.executable, "-u", "edge/pipeline_pope.py", "--all_ratios",
                   "--device", args.device, "--output_dir", str(out),
                   "--retain_ratios", *map(str, RATIOS)]
        mappings = {"source_data_path": "data_path", "image_folder": "image_folder",
                    "clip_model_path": "clip_model_path"}
        for field in ("source_data_path", "image_folder", "clip_model_path", "seed",
                      "total_tokens", "max_drop", "vision_feature_layer", "feature_storage", "output_format"):
            command.extend(["--" + mappings.get(field, field), str(meta[field])])
        command.extend(["--num_layers", str(meta.get("num_layers", 24))])
        digest = hashlib.sha256(Path(meta["source_data_path"]).read_bytes()).hexdigest()
        code_digest = hashlib.sha256()
        for path in sorted((ROOT / "edge").rglob("*.py")):
            code_digest.update(str(path.relative_to(ROOT)).replace("\\", "/").encode())
            code_digest.update(path.read_bytes())
        contract = {"metadata": {k: meta[k] for k in FIELDS}, "annotation_sha256": digest,
                    "edge_code_sha256": code_digest.hexdigest(), "samples": len(samples),
                    "num_layers": meta.get("num_layers", 24), "device": args.device}
        if fresh:
            contract["build_mode"] = "fresh_from_annotations"
        marker = out / "paired_build.json"
        if marker.exists():
            if json.loads(marker.read_text(encoding="utf-8")) != contract:
                raise ValueError(f"Resume configuration changed: {marker}; use a new output root")
        elif out.exists() and any(out.iterdir()):
            raise ValueError(f"Refusing to use existing unverified output directory: {out}")
        counts = validate_output(out, expected)
        print(f"[PLAN] {split}: {len(samples)} samples x 4; completed={counts}", flush=True)
        print(f"       {out}; num_layers={contract['num_layers']} (legacy default if absent)", flush=True)
        plans.append((split, out, expected, contract, command))
    return plans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_root", default="data/compression")
    parser.add_argument("--output_root", default="data/compression_paired")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fresh_from_annotations", action="store_true",
                        help="Build a standardized new dataset from full annotations, without reading old manifests")
    parser.add_argument("--vision_feature_layer", type=int, default=None,
                        help="Required in fresh mode; does not assert anything about historical features")
    parser.add_argument("--annotations_root", default="data/pope_eval/annotations")
    parser.add_argument("--image_folder", default="data/pope_eval/images/val2014")
    parser.add_argument("--clip_model_path", default="models/clip-vit-large-patch14-336")
    parser.add_argument("--run", action="store_true", help="Actually generate data; otherwise preflight only")
    args = parser.parse_args()
    if args.fresh_from_annotations and args.vision_feature_layer is None:
        parser.error("--fresh_from_annotations requires --vision_feature_layer")
    if not args.fresh_from_annotations and args.vision_feature_layer is not None:
        parser.error("--vision_feature_layer is only supported with --fresh_from_annotations")
    os.chdir(ROOT)
    from edge import pipeline_pope as pipeline
    if "--all_ratios" not in (ROOT / "edge/pipeline_pope.py").read_text(encoding="utf-8"):
        raise RuntimeError("Sync the updated edge/pipeline_pope.py first")
    plans = make_plan(args, pipeline)
    if not args.run:
        print("[PREFLIGHT OK] Add --run to generate all three datasets. No data written.")
        return
    import torch
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; refusing accidental CPU generation")
    torch.empty(1, device=args.device)
    output = Path(args.output_root)
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".paired_build.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        summary = {}
        for split, out, expected, contract, command in plans:
            out.mkdir(parents=True, exist_ok=True)
            (out / "paired_build.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
            print(f"[START] {split}", flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
            summary[split] = validate_output(out, expected, complete=True)
            print(f"[PASS] {split}: all four ratios contain the same complete samples", flush=True)
            (output / "paired_validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[ALL DONE] Three POPE datasets generated and validated. No training or evaluation run.", flush=True)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
