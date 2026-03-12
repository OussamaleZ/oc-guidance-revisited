"""
Convert HuggingFace ImageNet parquet shards to torchvision ImageFolder layout.

Expected parquet schema (per row):
    image: {bytes: <JPEG bytes>, path: <filename str>}
    label: int

Output structure:
    <out_dir>/
        train/
            <wnid>/
                <filename>.JPEG
        val/
            <wnid>/
                <filename>.JPEG

The wnid is extracted from the filename, which always ends with _<wnid>.JPEG
(e.g. "ILSVRC2012_val_00027555_n01824575.JPEG" → wnid "n01824575").
The trailing _<wnid> is stripped from the output filename to match the standard
ImageNet convention (e.g. "ILSVRC2012_val_00027555.JPEG").

Usage:
    python utils/parquet_to_imagefolder.py \
        --parquet_dir /Data/data-oc-guidance/datasets/data \
        --out_dir /Data/data-oc-guidance/datasets \
        --splits val train \
        --workers 8
"""

import argparse
import os
import re
import glob
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow.parquet as pq


WNID_RE = re.compile(r"_(n\d+)\.JPEG$", re.IGNORECASE)


def extract_wnid(filename: str) -> str:
    m = WNID_RE.search(filename)
    if m is None:
        raise ValueError(f"Cannot extract wnid from filename: {filename!r}")
    return m.group(1)


def write_image(out_dir: str, split: str, filename: str, img_bytes: bytes) -> str:
    wnid = extract_wnid(filename)
    # Strip trailing _<wnid> to match standard ImageNet filename convention
    canonical = WNID_RE.sub(".JPEG", filename)
    class_dir = os.path.join(out_dir, split, wnid)
    os.makedirs(class_dir, exist_ok=True)
    dest = os.path.join(class_dir, canonical)
    if not os.path.exists(dest):
        with open(dest, "wb") as f:
            f.write(img_bytes)
    return dest


def process_shard(parquet_path: str, out_dir: str, split: str) -> int:
    table = pq.read_table(parquet_path)
    rows = table.to_pydict()
    n = len(rows["image"])
    for i in range(n):
        img = rows["image"][i]
        write_image(out_dir, split, img["path"], img["bytes"])
    return n


def shard_split(filename: str) -> str:
    """Infer split from parquet shard filename (train/validation/test)."""
    base = os.path.basename(filename)
    if base.startswith("train"):
        return "train"
    if base.startswith("validation"):
        return "val"
    if base.startswith("test"):
        return "test"
    raise ValueError(f"Unrecognised shard prefix: {base!r}")


def main():
    parser = argparse.ArgumentParser(description="Parquet → ImageFolder converter")
    parser.add_argument(
        "--parquet_dir",
        required=True,
        help="Directory containing the .parquet shard files",
    )
    parser.add_argument(
        "--out_dir",
        required=True,
        help="Output root; images written to <out_dir>/<split>/<wnid>/<file>.JPEG",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val"],
        choices=["train", "val", "test"],
        help="Which splits to convert (default: val)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel shard-processing threads (default: 4)",
    )
    args = parser.parse_args()

    # Map CLI split name → parquet filename prefix
    split_prefix = {"train": "train", "val": "validation", "test": "test"}

    shards = []
    for split in args.splits:
        prefix = split_prefix[split]
        pattern = os.path.join(args.parquet_dir, f"{prefix}-*.parquet")
        matched = sorted(glob.glob(pattern))
        if not matched:
            print(f"[warn] No parquet files found for split '{split}' ({pattern})")
        for p in matched:
            shards.append((p, split))

    if not shards:
        print("No shards to process. Exiting.")
        return

    print(f"Processing {len(shards)} shard(s) with {args.workers} worker(s)...")
    total = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process_shard, path, args.out_dir, split): (path, split)
            for path, split in shards
        }
        for i, future in enumerate(as_completed(futures), 1):
            path, split = futures[future]
            try:
                n = future.result()
                total += n
                print(f"  [{i}/{len(shards)}] {os.path.basename(path)} ({split}) — {n} images")
            except Exception as e:
                print(f"  [{i}/{len(shards)}] ERROR in {os.path.basename(path)}: {e}")

    print(f"\nDone. {total} images written to {args.out_dir}")


if __name__ == "__main__":
    main()
