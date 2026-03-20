"""
Download ImageNet 256x256 validation set from public HuggingFace mirror
and organize into standard ImageNet val/ folder structure.

Uses the ILSVRC2012 validation ground truth to correctly map HF dataset
indices to original filenames (ILSVRC2012_val_XXXXXXXX.JPEG).

Usage:
    cd /tmp && python /path/to/download_imagenet_val.py \
        --output_dir $DATA_ROOT/datasets/val \
        --subset_txt misc/sr3_top1k.txt
"""

import argparse
import os
import sys
import urllib.request
from collections import defaultdict

sys.path.insert(0, "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--subset_txt", type=str, default="")
    args = parser.parse_args()

    from datasets import load_dataset

    # 1. Get the ILSVRC2012 ground truth: original val image index -> WNID
    print("Downloading ILSVRC2012 validation ground truth...")
    gt_url = "https://raw.githubusercontent.com/tensorflow/models/master/research/slim/datasets/imagenet_2012_validation_synset_labels.txt"
    response = urllib.request.urlopen(gt_url)
    gt_wnids = [line.decode().strip() for line in response.readlines()]
    assert len(gt_wnids) == 50000, f"Expected 50000, got {len(gt_wnids)}"

    # Also get the sorted WNID list (label index -> WNID)
    synset_url = "https://raw.githubusercontent.com/tensorflow/models/master/research/slim/datasets/imagenet_lsvrc_2015_synsets.txt"
    response = urllib.request.urlopen(synset_url)
    wnid_list = [line.decode().strip() for line in response.readlines() if line.strip()]
    assert len(wnid_list) == 1000
    wnid_to_label = {w: i for i, w in enumerate(wnid_list)}

    # 2. Build mapping: for each class, what are the original val indices (1-indexed)?
    # gt_wnids[i] = WNID for ILSVRC2012_val_{i+1:08d}.JPEG
    class_to_orig_indices = defaultdict(list)
    for i, wnid in enumerate(gt_wnids):
        orig_idx = i + 1  # 1-indexed
        class_to_orig_indices[wnid].append(orig_idx)

    # Sort within each class to get deterministic ordering
    for wnid in class_to_orig_indices:
        class_to_orig_indices[wnid].sort()

    # 3. Parse subset file
    needed_files = set()
    if args.subset_txt:
        with open(args.subset_txt) as f:
            for line in f:
                parts = line.strip().split()
                needed_files.add(parts[0])  # e.g. n01440764/ILSVRC2012_val_00000293.JPEG
        print(f"Subset requires {len(needed_files)} images")

    # 4. Load HF dataset
    print("Loading evanarlian/imagenet_1k_resized_256 validation split...")
    ds = load_dataset("evanarlian/imagenet_1k_resized_256", split="val")
    print(f"Dataset size: {len(ds)}")

    # HF dataset is sorted by label: first 50 images = label 0, next 50 = label 1, etc.
    # Within each class of 50, the order corresponds to the sorted original val indices.

    os.makedirs(args.output_dir, exist_ok=True)

    saved = 0
    # Process class by class
    for label_idx in range(1000):
        wnid = wnid_list[label_idx]
        orig_indices = class_to_orig_indices[wnid]
        hf_start = label_idx * 50
        hf_end = hf_start + 50

        # The HF dataset has exactly 50 images per class, ordered same as sorted orig indices
        assert len(orig_indices) == 50, f"Class {wnid} has {len(orig_indices)} images"

        for within_class_idx, orig_idx in enumerate(orig_indices):
            filename = f"ILSVRC2012_val_{orig_idx:08d}.JPEG"
            rel_path = f"{wnid}/{filename}"

            if args.subset_txt and rel_path not in needed_files:
                continue

            hf_idx = hf_start + within_class_idx
            item = ds[hf_idx]

            # Verify label matches
            assert item["label"] == label_idx, f"Label mismatch at HF idx {hf_idx}"

            class_dir = os.path.join(args.output_dir, wnid)
            os.makedirs(class_dir, exist_ok=True)
            item["image"].save(os.path.join(class_dir, filename))
            saved += 1

            if saved % 100 == 0:
                print(f"  Saved {saved} images...")

            if args.subset_txt and saved >= len(needed_files):
                break

        if args.subset_txt and saved >= len(needed_files):
            print(f"All {saved} needed images saved.")
            break

    print(f"\nDone. Saved {saved} images to {args.output_dir}")


if __name__ == "__main__":
    main()
