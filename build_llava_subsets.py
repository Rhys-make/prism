"""Build nested Pilot/Medium manifests without copying LLaVA features."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from compress_llava_prepared import read_jsonl
from prepare_llava_data import DATASETS, RATIOS, digest, write_json, write_row


FIELDS = ("features", "feature_scales", "source_indices", "source_offsets")
SIZES = {"train": (2500, 12500), "val": (1000, 5000)}  # per ratio


def rows(path, dataset, split, ratio):
    for row in read_jsonl(path):
        info = row.get("meta", row)
        if (info["dataset"], info["split"], float(info["retain_ratio"])) != (dataset, split, ratio):
            raise ValueError(f"Unexpected dataset/split/ratio in {path}")
        yield row


def source_group(row):
    if row["dataset"] == "pretrain558k":
        return "pretrain558k"
    parts = Path(row["image_path"]).parts
    return next((p for p in parts if p in {"coco", "gqa", "ocr_vqa", "textvqa", "vg"}), "other")


def select(pool, sizes, seed):
    small, large = sizes
    if len(pool) < large:
        raise ValueError(f"Need {large} images, found {len(pool)}")
    groups = defaultdict(list)
    for uid, source in pool.items():
        groups[source].append(uid)
    # Interleave seeded permutations proportionally so both prefixes are representative.
    ranked = []
    for group in groups.values():
        group.sort(key=lambda uid: digest([seed, uid]))
        ranked.extend(((i + 0.5) / len(group), uid) for i, uid in enumerate(group))
    ordered = [uid for _, uid in sorted(ranked)[:large]]
    return {"pilot": set(ordered[:small]), "medium": set(ordered)}


def export(path, dest, relative, dataset, split, ratio, selected, seed):
    counts = Counter()
    pairs = set()
    with ExitStack() as stack:
        streams = {}
        for tier in selected:
            target = dest / tier / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            streams[tier] = stack.enter_context(target.open("w", encoding="utf-8"))
        records = rows(path, dataset, split, ratio)
        meta = next(records)["meta"]
        for tier, stream in streams.items():
            write_row(stream, {"meta": {**meta, "subset": tier, "subset_seed": seed}})
        seen = set()
        for row in records:
            uid = row["image_uid"]
            if uid not in selected["medium"]:
                continue
            key = (uid, row["record_uid"])
            if key in pairs:
                raise ValueError(f"Duplicate QA: {key} in {path}")
            pairs.add(key)
            seen.add(uid)
            # Both tiers have identical directory depth and share the original binaries.
            for field in FIELDS:
                binary = Path(os.path.abspath(path.parent / row[field]["path"]))
                if not binary.is_file():
                    raise FileNotFoundError(binary)
                row[field]["path"] = os.path.relpath(binary, dest / "medium" / relative.parent)
            for tier, ids in selected.items():
                if uid in ids:
                    write_row(streams[tier], row)
                    counts[tier] += 1
    if seen != selected["medium"]:
        raise ValueError(f"Missing selected images in {path}")
    return pairs, counts


def build(root, dest, seed):
    report = {"seed": seed, "input": str(root), "pilot": {}, "medium": {}}
    train_uids, val_uids = set(), set()
    for dataset in DATASETS:
        for split in ("train", "val"):
            reference = None
            for ratio in RATIOS:
                relative = Path(dataset) / split / f"retain{round(100 * ratio)}" / "manifest.jsonl"
                path = root / relative
                if split == "train" or reference is None:
                    pool = {r["image_uid"]: source_group(r) for r in rows(path, dataset, split, ratio)
                            if "meta" not in r}
                    selected = select(pool, SIZES[split], seed)
                    if split == "train":
                        if train_uids.intersection(pool):
                            raise ValueError(f"Repeated training image across ratios/datasets: {path}")
                        train_uids.update(pool)
                    else:
                        val_uids.update(pool)
                pairs, counts = export(path, dest, relative, dataset, split, ratio, selected, seed)
                if split == "val":
                    if reference is None:
                        reference = pairs
                    elif pairs != reference:
                        raise ValueError(f"Validation QA pairs differ in {path}")
                for tier, ids in selected.items():
                    report[tier][relative.parent.as_posix()] = {
                        "images": len(ids), "records": counts[tier],
                        "sources": dict(Counter(pool[uid] for uid in sorted(ids))),
                        "image_set_hash": digest(sorted(ids)),
                    }
                print(f"{relative.parent}: images={SIZES[split]}, QA={dict(counts)}", flush=True)
    if train_uids & val_uids:
        raise ValueError("Image overlap between train and val")
    write_json(dest / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, default=Path("data/llava_v2/train1_eval4_balanced/compressed"))
    parser.add_argument("--output_dir", type=Path, default=Path("data/llava_v2/subsets"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root, output = args.input_dir.resolve(), args.output_dir.resolve()
    if output.exists() or root in output.parents:
        parser.error("Choose a new output directory outside the source manifest tree")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        # A sibling staging directory keeps relative feature paths valid after rename.
        stage = Path(tmp)
        build(root, stage, args.seed)
        stage.rename(output)
    print(f"[DONE] {output / 'report.json'}")


if __name__ == "__main__":
    main()
