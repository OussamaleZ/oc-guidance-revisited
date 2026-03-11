import scipy.io
import pickle
import os

# Download the devkit meta from any mirror or use scipy to parse synset mappings
# Alternative: generate meta.bin from the synset list directly

import torchvision
from torchvision.datasets.imagenet import parse_devkit_archive

# If you have the devkit somewhere:
# parse_devkit_archive("/path/to/devkit/location")

# OR: generate meta.bin manually from the ILSVRC2012 synset-to-class mapping
# This is what meta.bin contains: a dict mapping wnid -> class name(s)

import urllib.request
import json

# Download the WordNet ID to class name mapping (public, no auth needed)
url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
urllib.request.urlretrieve(url, "/tmp/imagenet_labels.json")

with open("/tmp/imagenet_labels.json") as f:
    simple_labels = json.load(f)

# Standard ILSVRC2012 wnid order
url2 = "https://raw.githubusercontent.com/tensorflow/models/master/research/slim/datasets/imagenet_2012_validation_synset_labels.txt"
urllib.request.urlretrieve(url2, "/tmp/synsets.txt")

with open("/tmp/synsets.txt") as f:
    wnids = [line.strip() for line in f if line.strip()]

# Remove duplicates preserving order
seen = set()
unique_wnids = []
for w in wnids:
    if w not in seen:
        seen.add(w)
        unique_wnids.append(w)

wnid_to_classes = {wnid: (label,) for wnid, label in zip(unique_wnids, simple_labels)}

output_dir = "/Data/data-oc-guidance/"
os.makedirs(output_dir, exist_ok=True)
meta_path = os.path.join(output_dir, "meta.bin")

import torch
torch.save((wnid_to_classes, unique_wnids), meta_path)
print(f"Saved meta.bin to {meta_path}")
