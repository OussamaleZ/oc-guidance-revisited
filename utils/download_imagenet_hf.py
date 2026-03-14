"""
Download ImageNet-1k from HuggingFace and write to torchvision ImageFolder layout.

Layout produced:
    <out_dir>/
        val/           (or train/)
            n01440764/
                00000000.JPEG
                ...
            n01443537/
                ...

ILSVRC/imagenet-1k is a gated dataset — authenticate once first:
    huggingface-cli login

Usage:
    python utils/download_imagenet_hf.py --out_dir $DATA_ROOT/datasets --splits val

Requirements:
    pip install datasets Pillow  (already in requirements.txt)
"""

import argparse
import os

from datasets import load_dataset
from PIL import Image


def main(out_dir: str, splits: list[str], num_proc: int) -> None:
    split_map = {"train": "train", "val": "validation"}

    for split in splits:
        hf_split = split_map[split]
        print(f"Loading ImageNet '{hf_split}' from HuggingFace (ILSVRC/imagenet-1k) ...")
        dataset = load_dataset(
            "ILSVRC/imagenet-1k",
            split=hf_split,
            num_proc=num_proc,
            trust_remote_code=True,
        )

        # wnids: list of 1000 synset IDs, indexed by label int
        class_names = dataset.features["label"].names
        total = len(dataset)
        print(f"Writing {total} images to {out_dir}/{split}/ ...")

        counters: dict[str, int] = {}
        for i, example in enumerate(dataset):
            img: Image.Image = example["image"].convert("RGB")
            wnid = class_names[example["label"]]
            class_dir = os.path.join(out_dir, split, wnid)
            os.makedirs(class_dir, exist_ok=True)
            idx = counters.get(wnid, 0)
            img.save(os.path.join(class_dir, f"{idx:08d}.JPEG"))
            counters[wnid] = idx + 1
            if (i + 1) % 5000 == 0:
                print(f"  {i + 1}/{total}")

        print(f"Done: {total} images in {out_dir}/{split}/")

    print(f"\nImageNet ready at {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Download ILSVRC/imagenet-1k from HuggingFace and write it in "
            "torchvision ImageFolder format. Requires: huggingface-cli login"
        )
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        required=True,
        help="Root output directory (e.g. $DATA_ROOT/datasets); images go into <out_dir>/<split>/<wnid>/",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val"],
        choices=["train", "val"],
        help="Which splits to download (default: val)",
    )
    parser.add_argument(
        "--num_proc",
        type=int,
        default=4,
        help="Parallel workers for HuggingFace download (default: 4)",
    )
    args = parser.parse_args()
    main(args.out_dir, args.splits, args.num_proc)
