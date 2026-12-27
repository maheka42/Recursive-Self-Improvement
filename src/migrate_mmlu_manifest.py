"""Safely add hash and question-ID metadata to an existing MMLU-Pro snapshot."""

import argparse
import hashlib
import json
from pathlib import Path


SPLITS = ("search", "validation", "final_test")
ID_FIELDS = {
    "search": "search_ids",
    "validation": "validation_ids",
    "final_test": "final_test_ids",
}


def read_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def migrate_manifest(dataset_dir, output_path=None):
    dataset_dir = Path(dataset_dir)
    source_manifest = dataset_dir / "dataset_manifest.json"
    if not source_manifest.is_file():
        raise FileNotFoundError(f"Existing manifest not found: {source_manifest}")
    manifest = json.loads(source_manifest.read_text(encoding="utf-8"))
    output_path = Path(output_path) if output_path else dataset_dir / "dataset_manifest.v2.json"
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite manifest: {output_path}")

    ids_by_split = {}
    hashes = {}
    counts = {}
    for split in SPLITS:
        split_path = dataset_dir / f"{split}.jsonl"
        rows = read_jsonl(split_path)
        ids = [row.get("source_id") for row in rows]
        if not rows or any(not source_id for source_id in ids):
            raise ValueError(f"{split} must have non-empty source_id values before migration.")
        if len(ids) != len(set(ids)):
            raise ValueError(f"{split} contains duplicate source IDs.")
        recorded_ids = manifest.get(ID_FIELDS[split])
        if recorded_ids is not None and recorded_ids != ids:
            raise ValueError(f"Existing {split} IDs do not match the dataset; refusing migration.")
        ids_by_split[split] = ids
        counts[split] = len(rows)
        hashes[split] = hashlib.sha256(split_path.read_bytes()).hexdigest()

    for left_index, left in enumerate(SPLITS):
        for right in SPLITS[left_index + 1:]:
            overlap = set(ids_by_split[left]) & set(ids_by_split[right])
            if overlap:
                raise ValueError(f"{left} and {right} overlap by {len(overlap)} source IDs.")

    manifest.update({
        "manifest_version": 2,
        "source_revision": manifest.get("source_revision"),
        "revision_pinned": bool(manifest.get("source_revision")),
        "search_count": counts["search"],
        "validation_count": counts["validation"],
        "final_test_count": counts["final_test"],
        "sha256": hashes,
        **{ID_FIELDS[split]: ids_by_split[split] for split in SPLITS},
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(migrate_manifest(args.dataset_dir, args.output))


if __name__ == "__main__":
    main()
