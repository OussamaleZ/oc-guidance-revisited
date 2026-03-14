"""
Download FFHQ 256x256 from HuggingFace and build the LMDB in one shot.

Usage:
    python utils/download_ffhq_hf.py \
        --lmdb_path $DATA_ROOT/datasets/ffhq_lmdb \
        --split validation

    # optionally keep the intermediate PNGs:
    python utils/download_ffhq_hf.py \
        --lmdb_path $DATA_ROOT/datasets/ffhq_lmdb \
        --split validation \
        --keep_pngs \
        --png_dir $DATA_ROOT/datasets/ffhq/images256x256

Requirements:
    pip install datasets Pillow lmdb
"""

import argparse
import os
import tempfile

import lmdb
import numpy as np
import torch
from datasets import load_dataset
from PIL import Image


def build_lmdb(image_dir: str, lmdb_path: str, split: str) -> None:
    assert split in {"train", "validation"}
    num_images = 70000
    num_train = 63000

    os.makedirs(lmdb_path, exist_ok=True)

    ind_path = os.path.join(lmdb_path, "train_test_ind.pt")
    if os.path.exists(ind_path):
        ind_dat = torch.load(ind_path, weights_only=False)
        train_ind = ind_dat["train"]
        test_ind = ind_dat["test"]
    else:
        rand = np.random.permutation(num_images)
        train_ind = rand[:num_train]
        test_ind = rand[num_train:]
        torch.save({"train": train_ind, "test": test_ind}, ind_path)

    file_ind = train_ind if split == "train" else test_ind
    out_lmdb = os.path.join(lmdb_path, f"{split}.lmdb")

    env = lmdb.open(out_lmdb, map_size=int(1e12))
    count = 0
    with env.begin(write=True) as txn:
        for i in file_ind:
            img_path = os.path.join(image_dir, f"{i:05d}.png")
            im = Image.open(img_path).convert("RGB")
            im = im.resize((256, 256), resample=Image.BILINEAR)
            arr = np.array(im, dtype=np.uint8)
            txn.put(str(count).encode(), arr)
            count += 1
            if count % 100 == 0:
                print(f"  LMDB: {count}/{len(file_ind)}")
    print(f"Added {count} items to {out_lmdb}")


def main(lmdb_path: str, split: str, png_dir: str | None, num_proc: int) -> None:
    # Use a temp dir for PNGs if the caller doesn't want to keep them
    tmp_dir = None
    if png_dir is None:
        tmp_dir = tempfile.mkdtemp(prefix="ffhq_pngs_", dir="/Data")
        png_dir = tmp_dir

    try:
        os.makedirs(png_dir, exist_ok=True)

        print("Loading FFHQ 256x256 from HuggingFace (bitmind/ffhq-256) ...")
        dataset = load_dataset("bitmind/ffhq-256", split="train", num_proc=num_proc)
        total = len(dataset)
        print(f"Dataset loaded: {total} images.")

        img_col = next(
            (c for c in ("image", "img", "pixel_values") if c in dataset.column_names),
            None,
        )
        if img_col is None:
            raise ValueError(
                f"Could not find image column. Available: {dataset.column_names}"
            )

        print(f"Saving {total} PNGs to {png_dir} ...")
        for i, example in enumerate(dataset):
            img = example[img_col]
            if not isinstance(img, Image.Image):
                img = Image.fromarray(img)
            img.convert("RGB").save(os.path.join(png_dir, f"{i:05d}.png"))
            if (i + 1) % 1000 == 0:
                print(f"  PNG: {i + 1}/{total}")

        print("Building LMDB ...")
        build_lmdb(png_dir, lmdb_path, split)

    finally:
        if tmp_dir is not None:
            import shutil
            print(f"Cleaning up temp PNGs at {tmp_dir} ...")
            shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"\nDone. LMDB ready at {lmdb_path}/{split}.lmdb")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download FFHQ from HuggingFace and build LMDB in one step."
    )
    parser.add_argument(
        "--lmdb_path",
        type=str,
        required=True,
        help="Output directory for the LMDB (e.g. $DATA_ROOT/datasets/ffhq_lmdb)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="validation",
        choices=["train", "validation"],
        help="Which split to build (default: validation)",
    )
    parser.add_argument(
        "--keep_pngs",
        action="store_true",
        help="Keep intermediate PNG files after LMDB creation",
    )
    parser.add_argument(
        "--png_dir",
        type=str,
        default=None,
        help="Where to store intermediate PNGs (implies --keep_pngs; default: temp dir)",
    )
    parser.add_argument(
        "--num_proc",
        type=int,
        default=4,
        help="Parallel workers for HuggingFace download (default: 4)",
    )
    args = parser.parse_args()

    png_dir = args.png_dir if (args.keep_pngs or args.png_dir) else None
    main(args.lmdb_path, args.split, png_dir, args.num_proc)
