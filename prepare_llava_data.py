"""Prepare image-disjoint LLaVA data; no model imports in the prepare stage."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
import os
from pathlib import Path
import sqlite3

from PIL import Image


DATASETS = ("pretrain558k", "mix665k")
SPLITS = ("train", "val", "test")
RATIOS = (0.2, 0.4, 0.6, 0.8)
IMAGE_SUBDIRS = ("images", "coco/train2017", "coco/train2014", "gqa/images",
                 "ocr_vqa/images", "textvqa/train_images", "vg/VG_100K", "vg/VG_100K_2")


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(encoded(value).encode("utf-8")).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def write_row(stream, row):
    stream.write(encoded(row) + "\n")


def iter_annotations(path):
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
        return
    try:
        import ijson
    except ImportError:
        print("[INFO] ijson absent: JSON arrays are loaded one dataset at a time.", flush=True)
        with path.open(encoding="utf-8") as f:
            rows = json.load(f)
        if not isinstance(rows, list):
            raise ValueError("Expected a top-level JSON array or JSONL")
        yield from rows
    else:
        with path.open("rb") as f:
            first = next((chr(c) for chunk in iter(lambda: f.read(4096), b"")
                          for c in chunk if not chr(c).isspace()), None)
            if first != "[":
                raise ValueError("Expected a top-level JSON array")
            f.seek(0)
            yield from ijson.items(f, "item", use_float=True)


def resolve_image(root, row):
    name = row.get("image") or row.get("image_path") or row.get("file_name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("no_image")
    path = Path(name)
    direct = path if path.is_absolute() else root / path
    if direct.is_file():
        return direct.resolve()
    if path.is_absolute():
        raise ValueError("missing_image")
    candidates = {p.resolve() for p in [root / path.name] +
                  [root / sub / path.name for sub in IMAGE_SUBDIRS] if p.is_file()}
    if len(candidates) > 1:
        raise ValueError("ambiguous_image_path")
    if not candidates:
        raise ValueError("missing_image")
    return candidates.pop()


def image_identity(path):
    # Match the existing pipeline's RGB decoding; no EXIF rotation or resizing.
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        rgb.load()
        h = hashlib.sha256(encoded(["RGB", *rgb.size]).encode("ascii"))
        h.update(rgb.tobytes())
    return h.hexdigest()


def validate_conversation(conv):
    if not isinstance(conv, list) or not conv:
        raise ValueError("invalid_conversation")
    roles = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant"}
    turns = conv[1:] if isinstance(conv[0], dict) and conv[0].get("from") == "system" else conv
    if not turns or len(turns) % 2:
        raise ValueError("invalid_conversation")
    for i, turn in enumerate(conv):
        if not isinstance(turn, dict) or not isinstance(turn.get("value"), str) or not turn["value"].strip():
            raise ValueError("invalid_conversation")
    for i, turn in enumerate(turns):
        if roles.get(turn.get("from")) != ("user" if i % 2 == 0 else "assistant"):
            raise ValueError("invalid_conversation")
        if i % 2 == 0 and not turn["value"].replace("<image>", "").strip():
            raise ValueError("empty_question_after_image_marker")


def assign_split(uid, seed, val_ratio, test_ratio):
    # Hash assignment is independent of record order, dataset and compression ratio.
    value = int(digest([seed, uid])[:16], 16) / 2**64
    return "test" if value < test_ratio else "val" if value < test_ratio + val_ratio else "train"


def prepare(args):
    if not (0 <= args.val_ratio < 1 and 0 <= args.test_ratio < 1 and args.val_ratio + args.test_ratio < 1):
        raise ValueError("Invalid split ratios")
    sources = [(DATASETS[0], Path(args.pretrain_json).resolve(), Path(args.pretrain_images).resolve()),
               (DATASETS[1], Path(args.mix_json).resolve(), Path(args.mix_images).resolve())]
    for _, annotation, root in sources:
        if not annotation.is_file() or not root.is_dir():
            raise FileNotFoundError(f"Check annotation/image root: {annotation}, {root}")
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Output directory must be empty; old datasets are never overwritten")
    (out / "audit").mkdir()
    config = {"version": 1, "status": "preparing", "seed": args.seed,
              "val_ratio": args.val_ratio, "test_ratio": args.test_ratio,
              "limit_per_dataset": args.limit_per_dataset,
              "pilot": args.limit_per_dataset > 0, "identity": "sha256_dimensions_decoded_RGB",
              "split_policy": "global_image_hash_thresholds_approximate_proportions",
              "sources": [{"dataset": name, "annotation": str(p), "sha256": file_hash(p),
                           "image_root": str(root)} for name, p, root in sources]}
    write_json(out / "config.json", config)
    db = sqlite3.connect(out / "registry.sqlite")
    db.executescript("""
        CREATE TABLE images(uid TEXT PRIMARY KEY, path TEXT, split TEXT, file_sha256 TEXT);
        CREATE TABLE paths(path TEXT PRIMARY KEY, uid TEXT);
        CREATE TABLE records(record_uid TEXT PRIMARY KEY, dataset TEXT, image_uid TEXT,
          conversation_hash TEXT, payload TEXT, UNIQUE(dataset,image_uid,conversation_hash));
        CREATE TABLE answers(image_uid TEXT, context_hash TEXT, answer_hash TEXT, record_uid TEXT);
        CREATE INDEX records_image ON records(image_uid);
    """)
    counts = {name: Counter() for name in DATASETS}
    try:
        with (out / "audit/excluded_records.jsonl").open("w", encoding="utf-8") as excluded:
            for name, annotation, root in sources:
                rows = iter_annotations(annotation)
                if args.limit_per_dataset > 0:
                    rows = itertools.islice(rows, args.limit_per_dataset)
                for index, row in enumerate(rows):
                    counts[name]["input"] += 1
                    try:
                        if not isinstance(row, dict):
                            raise ValueError("invalid_record")
                        path = resolve_image(root, row)
                        conv = row.get("conversations")
                        validate_conversation(conv)
                        found = db.execute("SELECT uid FROM paths WHERE path=?", (str(path),)).fetchone()
                        if found:
                            uid = found[0]
                        else:
                            try:
                                uid = image_identity(path)
                            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                                raise ValueError(f"corrupt_image: {exc}") from exc
                            split = assign_split(uid, args.seed, args.val_ratio, args.test_ratio)
                            db.execute("INSERT OR IGNORE INTO images VALUES (?,?,?,?)",
                                       (uid, str(path), split, file_hash(path)))
                            db.execute("INSERT INTO paths VALUES (?,?)", (str(path), uid))
                        chash = digest(conv)
                        rid = digest([name, uid, chash])
                        canonical, split = db.execute("SELECT path,split FROM images WHERE uid=?", (uid,)).fetchone()
                        payload = {"id": rid, "record_uid": rid, "original_id": row.get("id"),
                                   "original_index": index, "dataset": name, "image_uid": uid,
                                   "image": canonical, "image_path": canonical, "split": split,
                                   "conversations": conv}
                        cur = db.execute("INSERT OR IGNORE INTO records VALUES (?,?,?,?,?)",
                                         (rid, name, uid, chash, encoded(payload)))
                        if not cur.rowcount:
                            raise ValueError("duplicate_image_and_complete_conversation")
                        for t, turn in enumerate(conv):
                            if turn["from"] in ("gpt", "assistant"):
                                db.execute("INSERT INTO answers VALUES (?,?,?,?)",
                                           (uid, digest(conv[:t]), digest(turn["value"]), rid))
                        counts[name]["kept"] += 1
                    except ValueError as exc:
                        reason = str(exc)
                        counts[name][reason.split(":")[0]] += 1
                        write_row(excluded, {"dataset": name, "index": index,
                                            "reason": reason, "record": row})
                    if (index + 1) % 1000 == 0:
                        db.commit()
                        print(f"[PREPARE] {name}: {index + 1} records", flush=True)
                db.commit()
                if not counts[name]["kept"]:
                    raise ValueError(f"No usable image-dialogue records in {name}; inspect excluded_records.jsonl")
        db.execute("CREATE INDEX answers_context ON answers(image_uid,context_hash)")
        conflicts = 0
        with (out / "audit/answer_conflicts.jsonl").open("w", encoding="utf-8") as f:
            for uid, context, n in db.execute("SELECT image_uid,context_hash,COUNT(DISTINCT answer_hash) "
                    "FROM answers GROUP BY image_uid,context_hash HAVING COUNT(DISTINCT answer_hash)>1"):
                refs = [x[0] for x in db.execute("SELECT DISTINCT record_uid FROM answers WHERE image_uid=? AND context_hash=?", (uid, context))]
                write_row(f, {"image_uid": uid, "context_hash": context, "answers": n, "records": refs})
                conflicts += 1
        summary = {}
        for name in DATASETS:
            folder = out / "splits" / name
            folder.mkdir(parents=True)
            summary[name] = {}
            for split in SPLITS:
                with (folder / f"{split}.jsonl").open("w", encoding="utf-8") as f:
                    for (payload,) in db.execute("SELECT payload FROM records JOIN images ON records.image_uid=images.uid "
                            "WHERE dataset=? AND split=? ORDER BY record_uid", (name, split)):
                        f.write(payload + "\n")
                records, images = db.execute("SELECT COUNT(*),COUNT(DISTINCT image_uid) FROM records JOIN images "
                        "ON records.image_uid=images.uid WHERE dataset=? AND split=?", (name, split)).fetchone()
                summary[name][split] = {"records": records, "images": images}
        with (out / "image_registry.jsonl").open("w", encoding="utf-8") as f:
            for uid, path, split, sha in db.execute("SELECT * FROM images ORDER BY uid"):
                write_row(f, {"image_uid": uid, "image_path": path, "split": split, "file_sha256": sha})
        cross_dataset = db.execute("SELECT COUNT(*) FROM (SELECT image_uid FROM records GROUP BY image_uid "
                                   "HAVING COUNT(DISTINCT dataset)>1)").fetchone()[0]
        report = {"counts": counts, "splits": summary, "unique_images": db.execute("SELECT COUNT(*) FROM images").fetchone()[0],
                  "cross_dataset_shared_images": cross_dataset, "conflicting_contexts_kept_for_review": conflicts,
                  "cross_split_image_overlap": 0,
                  "limitations": ["Exact decoded RGB identity only; no near-duplicate detection",
                                  "No POPE audit; no claim of base LLaVA pretraining independence",
                                  "Split proportions are approximate, not source-stratified"]}
        write_json(out / "audit/validation_report.json", report)
        config["status"] = "prepared"
        config["registry_sha256"] = file_hash(out / "image_registry.jsonl")
        config["split_sha256"] = {str(p.relative_to(out)): file_hash(p) for p in sorted((out / "splits").rglob("*.jsonl"))}
        write_json(out / "config.json", config)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrain_json", required=True)
    parser.add_argument("--pretrain_images", required=True)
    parser.add_argument("--mix_json", required=True)
    parser.add_argument("--mix_images", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.05)
    parser.add_argument("--test_ratio", type=float, default=0.05)
    parser.add_argument("--limit_per_dataset", type=int, default=0,
                        help="Positive values create a PILOT dataset, never a formal split.")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
