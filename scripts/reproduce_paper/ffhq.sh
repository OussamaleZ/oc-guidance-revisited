#!/usr/bin/env bash
# Reproduce FFHQ paper experiments (ICML 2025).
#
# Runs all tasks (super-resolution x4, random inpainting, non-linear deblurring)
# for NDTM, DDRM, and RED-Diff (DPS excluded) and computes
# PSNR, SSIM, LPIPS, MS-SSIM, FID, KID, and wall-clock time per experiment.
#
# Note: DDRM is not applicable to non-linear deblurring.
#
# Prerequisites:
#   - DATA_ROOT env var set to your data directory
#   - FFHQ LMDB at ${DATA_ROOT}/datasets/ffhq_lmdb/validation.lmdb
#   - FFHQ checkpoint at ${DATA_ROOT}/ckpts/ffhq/model.pt
#   - GPU available
#   - All dependencies installed (see requirements.txt)
#
# Usage:
#   DATA_ROOT=/path/to/data bash scripts/reproduce_paper/ffhq.sh
#
# Optional env var overrides:
#   SMOKE_TEST=1    Run only 1 batch per experiment (quick sanity check)
#   NUM_GPUS=1      Number of GPUs per experiment (default: 1)
#   NUM_WORKERS=0   DataLoader workers (default: 0, recommended for FFHQ LMDB)
#
# Output:
#   ${DATA_ROOT}/outputs/ffhq/reproduce/paper_results/ffhq_paper_results.csv

set -euo pipefail

##############################################################################
# Environment checks
##############################################################################
if [ -z "${DATA_ROOT:-}" ]; then
    echo "ERROR: DATA_ROOT environment variable is not set."
    echo "Usage: DATA_ROOT=/path/to/data bash scripts/reproduce_paper/ffhq.sh"
    exit 1
fi

# Always run from the repo root so Hydra finds _configs/
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT_DIR"

# Ensure local packages (datasets/, utils/, ...) take priority over installed ones.
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

##############################################################################
# Global configuration
##############################################################################
exp_root=${DATA_ROOT}/outputs/ffhq/reproduce
ckpt_root=${DATA_ROOT}/ckpts
results_dir=${exp_root}/paper_results
mkdir -p "$results_dir"

OUTPUT_CSV="${results_dir}/ffhq_paper_results.csv"

# smoke_test controls how many batches main.py runs.
# 0 in main.py means 0 batches (nothing generated); use 99999 for "run all".
# Set SMOKE_TEST=1 for a quick 1-batch sanity check.
smoke_test=${SMOKE_TEST:-99999}
num_gpus=${NUM_GPUS:-1}
num_workers=${NUM_WORKERS:-0}   # 0 recommended for FFHQ LMDB
batch_size=1

##############################################################################
# run_script <exp_key> <script_path> <custom_exp_root>
##############################################################################
declare -a EXP_KEYS=()
declare -a EXP_PATHS=()

run_script() {
    local exp_key="$1"
    local script="$2"
    local custom_exp_root="$3"

    EXP_KEYS+=("$exp_key")
    EXP_PATHS+=("$custom_exp_root")

    echo ""
    echo "=========================================="
    echo "  Running: $exp_key  ($script)"
    echo "=========================================="

    local start end
    start=$(date +%s)

    bash <(
        cat <<OVERRIDES
exp_root=${custom_exp_root}
ckpt_root=${ckpt_root}
samples_root=run
exp_name=samples
smoke_test=${smoke_test}
batch_size=${batch_size}
num_gpus=${num_gpus}
num_workers=${num_workers}
overwrite=True
OVERRIDES
        sed -E '/^(exp_root|ckpt_root|samples_root|exp_name|smoke_test|batch_size|num_gpus|num_workers|overwrite)=/d' "$script"
    )

    end=$(date +%s)
    echo $(( end - start )) > "${results_dir}/${exp_key}_time.txt"
    echo "Elapsed: $(( end - start ))s"
}

##############################################################################
# compute_ref_fid_stats
# fid_stats.py expects ImageFolder layout (class subdirs), but FFHQ is an
# LMDB. We extract the validation images once into:
#   ${exp_root}/ffhq_val_imgs/ffhq/<idx>.png   ← single class folder "ffhq"
# then run fid_stats.py with dataset.split=custom pointing at that root.
# Result cached at ${exp_root}/fid_stats/ffhq256_val.npy
##############################################################################
compute_ref_fid_stats() {
    local out="${exp_root}/fid_stats/ffhq256_val.npy"
    if [ -f "$out" ]; then
        echo "Reference FID stats already exist: $out — skipping."
        return 0
    fi

    local img_dir="${exp_root}/ffhq_val_imgs"
    local class_dir="${img_dir}/ffhq"
    if [ ! -d "$class_dir" ]; then
        echo "Extracting FFHQ val images from LMDB to ${class_dir} ..."
        python - "${DATA_ROOT}/datasets/ffhq_lmdb" "$class_dir" <<'PYEOF'
import sys, os, lmdb, numpy as np
from PIL import Image
lmdb_path = os.path.join(sys.argv[1], "validation.lmdb")
out_dir = sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
env = lmdb.open(lmdb_path, readonly=True, lock=False)
with env.begin() as txn:
    n = txn.stat()["entries"]
    for i in range(n):
        data = txn.get(str(i).encode())
        arr = np.frombuffer(data, dtype=np.uint8).reshape(256, 256, 3)
        Image.fromarray(arr).save(os.path.join(out_dir, f"{i:05d}.png"))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{n}")
print(f"Done: {n} images extracted.")
PYEOF
    fi

    echo "Computing reference FID stats (FFHQ256 val)..."
    python eval/fid_stats.py \
        dataset.root="${img_dir}" \
        dataset.split=custom \
        dataset.transform=identity \
        'dataset.subset_txt=""' \
        save_path=ffhq256_val \
        mean_std_stats=False \
        dist.port=$(( 8000 + RANDOM % 1000 )) \
        exp.root=${exp_root}

    # fid_stats.py logs errors internally and exits 0 — check the file was produced
    if [ ! -f "$out" ]; then
        echo "ERROR: reference FID stats not produced. Check fid_stats.py output above."
        exit 1
    fi
}

##############################################################################
# compute_sample_fid_stats <exp_key> <samples_dir>
# FFHQ samples are flat PNGs (no class subfolders). ImageFolder requires at
# least one subdirectory. We create a wrapper dir with a symlink:
#   ${exp_root}/sample_wrappers/<key>/samples -> <samples_dir>
# so ImageFolder sees a single class "samples/".
##############################################################################
compute_sample_fid_stats() {
    local exp_key="$1"
    local samples_dir="$2"
    local out="${exp_root}/fid_stats/${exp_key}.npy"
    if [ -f "$out" ]; then
        echo "Sample FID stats already exist: $out — skipping."
        return 0
    fi

    # Wrap flat samples dir in a single-class folder if needed
    local fid_root="${samples_dir}"
    if [ -z "$(find "${samples_dir}" -mindepth 1 -maxdepth 1 -type d -print -quit 2>/dev/null)" ]; then
        local wrapper="${exp_root}/sample_wrappers/${exp_key}"
        mkdir -p "${wrapper}"
        ln -sfn "$(realpath "${samples_dir}")" "${wrapper}/samples"
        fid_root="${wrapper}"
    fi

    echo "Computing FID stats for: $exp_key"
    python eval/fid_stats.py \
        dataset.root="${fid_root}" \
        dataset.split=custom \
        dataset.transform=identity \
        'dataset.subset_txt=""' \
        save_path=${exp_key} \
        mean_std_stats=False \
        dist.port=$(( 8000 + RANDOM % 1000 )) \
        exp.root=${exp_root}
}

##############################################################################
# compute_fid_kid <exp_key>
##############################################################################
compute_fid_kid() {
    local exp_key="$1"
    python eval/fid.py \
        path1=${exp_root}/fid_stats/ffhq256_val.npy \
        path2=${exp_root}/fid_stats/${exp_key}.npy \
        results=${exp_key} \
        dist.port=$(( 8000 + RANDOM % 1000 )) \
        exp.root=${results_dir}
}

##############################################################################
# Step 1 — Reference FID stats
##############################################################################
echo ""
echo "##############################################################################"
echo "#  Reference FID stats                                                        #"
echo "##############################################################################"
compute_ref_fid_stats

##############################################################################
# Step 2 — Run all experiments
##############################################################################

echo ""
echo "##############################################################################"
echo "#  Task: Super-Resolution x4                                                  #"
echo "##############################################################################"
run_script "ndtm_superres"    scripts/method_scripts/superres/ffhq/ndtm.sh      "${exp_root}/superres/ndtm"
run_script "ddrm_superres"    scripts/baseline_scripts/superres/ffhq/ddrm.sh    "${exp_root}/superres/ddrm"
run_script "reddiff_superres" scripts/baseline_scripts/superres/ffhq/reddiff.sh "${exp_root}/superres/reddiff"

echo ""
echo "##############################################################################"
echo "#  Task: Random Inpainting (mask_prob=0.9)                                   #"
echo "##############################################################################"
run_script "ndtm_random_inp"    scripts/method_scripts/random_inp/ffhq/ndtm.sh      "${exp_root}/random_inp/ndtm"
run_script "ddrm_random_inp"    scripts/baseline_scripts/random_inp/ffhq/ddrm.sh    "${exp_root}/random_inp/ddrm"
run_script "reddiff_random_inp" scripts/baseline_scripts/random_inp/ffhq/reddiff.sh "${exp_root}/random_inp/reddiff"

echo ""
echo "##############################################################################"
echo "#  Task: Non-Linear Deblurring  (DDRM not applicable)                        #"
echo "##############################################################################"
run_script "ndtm_non_linear_deblur"    scripts/method_scripts/non_linear_deblur/ffhq/ndtm.sh      "${exp_root}/non_linear_deblur/ndtm"
run_script "reddiff_non_linear_deblur" scripts/baseline_scripts/non_linear_deblur/ffhq/reddiff.sh "${exp_root}/non_linear_deblur/reddiff"

##############################################################################
# Step 3 — FID / KID
##############################################################################
echo ""
echo "##############################################################################"
echo "#  Computing FID / KID                                                        #"
echo "##############################################################################"

for i in "${!EXP_KEYS[@]}"; do
    exp_key="${EXP_KEYS[$i]}"
    samples_dir="${EXP_PATHS[$i]}/run/samples"
    echo ""
    echo "--- FID/KID: $exp_key ---"
    compute_sample_fid_stats "$exp_key" "$samples_dir"
    compute_fid_kid "$exp_key"
done

##############################################################################
# Step 4 — Aggregate into a single CSV
##############################################################################
echo ""
echo "##############################################################################"
echo "#  Aggregating results → $OUTPUT_CSV"
echo "##############################################################################"

python - \
    --exp_keys "${EXP_KEYS[*]}" \
    --exp_paths "${EXP_PATHS[*]}" \
    --results_dir "$results_dir" \
    --output_csv "$OUTPUT_CSV" \
    <<'PYEOF'
import sys, csv, re
from pathlib import Path

args = sys.argv[1:]
kv = {args[i].lstrip("-"): args[i + 1] for i in range(0, len(args), 2)}
exp_keys    = kv["exp_keys"].split()
exp_paths   = kv["exp_paths"].split()
results_dir = Path(kv["results_dir"])
output_csv  = Path(kv["output_csv"])

rows = []
for exp_key, exp_path in zip(exp_keys, exp_paths):
    exp_path = Path(exp_path)
    row = {"experiment": exp_key}

    results_csv = exp_path / "run" / "results.csv"
    if results_csv.exists():
        data = list(csv.DictReader(open(results_csv)))
        last = data[-1] if data else {}
        for col in ("PSNR", "LPIPS", "SSIM", "MS_SSIM"):
            row[col] = last.get(col, "N/A")
    else:
        print(f"WARNING: results.csv not found: {results_csv}")
        row.update(PSNR="N/A", LPIPS="N/A", SSIM="N/A", MS_SSIM="N/A")

    fid_file = results_dir / "results" / f"{exp_key}.yaml"
    if fid_file.exists():
        content = fid_file.read_text()
        fid_m = re.search(r"FID:\s*([0-9.eE+\-]+)", content)
        kid_m = re.search(r"KID:\s*([0-9.eE+\-]+)", content)
        row["FID"] = fid_m.group(1) if fid_m else "N/A"
        row["KID"] = kid_m.group(1) if kid_m else "N/A"
    else:
        print(f"WARNING: FID/KID file not found: {fid_file}")
        row["FID"] = "N/A"
        row["KID"] = "N/A"

    time_file = results_dir / f"{exp_key}_time.txt"
    row["time_s"] = time_file.read_text().strip() if time_file.exists() else "N/A"

    rows.append(row)

fieldnames = ["experiment", "PSNR", "LPIPS", "SSIM", "MS_SSIM", "FID", "KID", "time_s"]
output_csv.parent.mkdir(parents=True, exist_ok=True)
with open(output_csv, "w", newline="") as f:
    csv.DictWriter(f, fieldnames=fieldnames).writeheader()
    csv.DictWriter(f, fieldnames=fieldnames).writerows(rows)

col_w = [35, 8, 8, 8, 8, 10, 14, 8]
print(f"\nResults saved to: {output_csv}\n")
print("  ".join(h.ljust(w) for h, w in zip(fieldnames, col_w)))
print("-" * 115)
for r in rows:
    print("  ".join(str(r[k]).ljust(w) for k, w in zip(fieldnames, col_w)))
PYEOF

echo ""
echo "Done! Results written to: ${OUTPUT_CSV}"
echo "Completed on $(date)"
