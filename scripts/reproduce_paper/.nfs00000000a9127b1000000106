#!/usr/bin/env bash
# Reproduce ImageNet paper experiments (ICML 2025).
#
# Runs all tasks (super-resolution x4, random inpainting, non-linear deblurring)
# for all applicable methods (NDTM, DDRM, DPS, RED-Diff) and computes
# PSNR, SSIM, LPIPS, MS-SSIM, FID, KID, and wall-clock time per experiment.
#
# Prerequisites:
#   - DATA_ROOT env var set to your data directory
#   - GPU available
#   - All dependencies installed (see requirements.txt)
#
# Usage:
#   DATA_ROOT=/path/to/data bash scripts/reproduce_paper/imagenet.sh
#
# Optional env var overrides:
#   SMOKE_TEST=1    Run only 1 batch per experiment (quick sanity check)
#   NUM_GPUS=1      Number of GPUs per experiment (default: 1)
#   NUM_WORKERS=2   DataLoader workers (default: 2)
#
# Output:
#   ${DATA_ROOT}/outputs/imagenet/reproduce/paper_results/imagenet_paper_results.csv

set -euo pipefail

##############################################################################
# Environment checks
##############################################################################
if [ -z "${DATA_ROOT:-}" ]; then
    echo "ERROR: DATA_ROOT environment variable is not set."
    echo "Usage: DATA_ROOT=/path/to/data bash scripts/reproduce_paper/imagenet.sh"
    exit 1
fi

# Always run from the repo root so Hydra finds _configs/
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT_DIR"

# Ensure local packages (datasets/, utils/, ...) take priority over installed ones.
# Without this, `python eval/fid_stats.py` resolves `datasets` to the HuggingFace
# package (because Python puts the script's directory, not CWD, first in sys.path).
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

##############################################################################
# Global configuration
##############################################################################
exp_root=${DATA_ROOT}/outputs/imagenet/reproduce
ckpt_root=${DATA_ROOT}/ckpts
results_dir=${exp_root}/paper_results
mkdir -p "$results_dir"

OUTPUT_CSV="${results_dir}/imagenet_paper_results.csv"

# Controllable overrides (can be set as env vars before calling this script)
smoke_test=${SMOKE_TEST:-0}      # 0 = full run; >0 = quick sanity test
num_gpus=${NUM_GPUS:-1}
num_workers=${NUM_WORKERS:-2}
batch_size=1

# Used by eval/fid_stats.py to load the 1k-image ImageNet subset
subset_txt=misc/sr3_top1k.txt

##############################################################################
# run_script <exp_key> <script_path> <custom_exp_root>
#
# Runs an existing experiment script with controlled path and settings by:
#   1. Injecting our variable overrides at the top (exp_root, ckpt_root,
#      samples_root=run, exp_name=samples, smoke_test, num_gpus, …)
#   2. Stripping the script's own assignments for those same variables so
#      our values win (done via sed, no modifications to the original scripts).
#
# All experiments write to:
#   samples  → <custom_exp_root>/run/samples/
#   metrics  → <custom_exp_root>/run/results.csv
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
        # --- Inject our overrides first ---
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
        # --- Original script with its conflicting assignments removed ---
        sed -E '/^(exp_root|ckpt_root|samples_root|exp_name|smoke_test|batch_size|num_gpus|num_workers|overwrite)=/d' "$script"
    )

    end=$(date +%s)
    echo $(( end - start )) > "${results_dir}/${exp_key}_time.txt"
    echo "Elapsed: $(( end - start ))s"
}

##############################################################################
# compute_ref_fid_stats
# Extracts Inception features from the ground-truth ImageNet val subset (once).
# Delegates to eval/fid_stats.py; result cached at ${exp_root}/fid_stats/imagenet256_val.npy
##############################################################################
compute_ref_fid_stats() {
    local out="${exp_root}/fid_stats/imagenet256_val.npy"
    if [ -f "$out" ]; then
        echo "Reference FID stats already exist: $out — skipping."
        return 0
    fi
    echo "Computing reference FID stats (ImageNet256 val)..."
    python eval/fid_stats.py \
        dataset.transform=identity \
        save_path=imagenet256_val \
        mean_std_stats=False \
        dist.port=$(( 8000 + RANDOM % 1000 )) \
        exp.root=${exp_root}
}

##############################################################################
# compute_sample_fid_stats <exp_key> <samples_dir>
# Extracts Inception features from generated PNG samples (class subfolders).
# Uses eval/fid_stats.py with dataset.split=custom, result cached as <exp_key>.npy
##############################################################################
compute_sample_fid_stats() {
    local exp_key="$1"
    local samples_dir="$2"
    local out="${exp_root}/fid_stats/${exp_key}.npy"
    if [ -f "$out" ]; then
        echo "Sample FID stats already exist: $out — skipping."
        return 0
    fi
    echo "Computing FID stats for: $exp_key"
    python eval/fid_stats.py \
        dataset.root="${samples_dir}" \
        dataset.split=custom \
        dataset.transform=identity \
        dataset.subset_txt=${subset_txt} \
        save_path=${exp_key} \
        mean_std_stats=False \
        dist.port=$(( 8000 + RANDOM % 1000 )) \
        exp.root=${exp_root}
}

##############################################################################
# compute_fid_kid <exp_key>
# Compares reference and sample features via eval/fid.py.
# Results written to ${results_dir}/results/<exp_key>.yaml
##############################################################################
compute_fid_kid() {
    local exp_key="$1"
    python eval/fid.py \
        path1=${exp_root}/fid_stats/imagenet256_val.npy \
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
# Step 2 — Run all experiments (reusing scripts under scripts/)
##############################################################################

echo ""
echo "##############################################################################"
echo "#  Task: Super-Resolution x4                                                  #"
echo "##############################################################################"
run_script "ndtm_superres"    scripts/method_scripts/superres/imagenet/ndtm.sh      "${exp_root}/superres/ndtm"
run_script "ddrm_superres"    scripts/baseline_scripts/superres/imagenet/ddrm.sh    "${exp_root}/superres/ddrm"
run_script "dps_superres"     scripts/baseline_scripts/superres/imagenet/dps.sh     "${exp_root}/superres/dps"
run_script "reddiff_superres" scripts/baseline_scripts/superres/imagenet/reddiff.sh "${exp_root}/superres/reddiff"

echo ""
echo "##############################################################################"
echo "#  Task: Random Inpainting (mask_prob=0.9)                                    #"
echo "##############################################################################"
run_script "ndtm_random_inp"    scripts/method_scripts/random_inp/imagenet/ndtm.sh      "${exp_root}/random_inp/ndtm"
run_script "ddrm_random_inp"    scripts/baseline_scripts/random_inp/imagenet/ddrm.sh    "${exp_root}/random_inp/ddrm"
run_script "dps_random_inp"     scripts/baseline_scripts/random_inp/imagenet/dps.sh     "${exp_root}/random_inp/dps"
run_script "reddiff_random_inp" scripts/baseline_scripts/random_inp/imagenet/reddiff.sh "${exp_root}/random_inp/reddiff"

echo ""
echo "##############################################################################"
echo "#  Task: Non-Linear Deblurring  (DDRM not applicable)                         #"
echo "##############################################################################"
run_script "ndtm_non_linear_deblur"    scripts/method_scripts/non_linear_deblur/imagenet/ndtm.sh      "${exp_root}/non_linear_deblur/ndtm"
run_script "dps_non_linear_deblur"     scripts/baseline_scripts/non_linear_deblur/imagenet/dps.sh     "${exp_root}/non_linear_deblur/dps"
run_script "reddiff_non_linear_deblur" scripts/baseline_scripts/non_linear_deblur/imagenet/reddiff.sh "${exp_root}/non_linear_deblur/reddiff"

##############################################################################
# Step 3 — FID / KID  (eval/fid_stats.py + eval/fid.py)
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
#
# Parses:
#   PSNR/LPIPS/SSIM/MS-SSIM  from  {exp_path}/run/results.csv   (main.py)
#   FID/KID                   from  {results_dir}/results/{key}.yaml  (fid.py)
#   time_s                    from  {results_dir}/{key}_time.txt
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

    # PSNR / LPIPS / SSIM / MS-SSIM — from main.py results.csv
    results_csv = exp_path / "run" / "results.csv"
    if results_csv.exists():
        data = list(csv.DictReader(open(results_csv)))
        last = data[-1] if data else {}
        for col in ("PSNR", "LPIPS", "SSIM", "MS_SSIM"):
            row[col] = last.get(col, "N/A")
    else:
        print(f"WARNING: results.csv not found: {results_csv}")
        row.update(PSNR="N/A", LPIPS="N/A", SSIM="N/A", MS_SSIM="N/A")

    # FID / KID — from eval/fid.py output ({results_dir}/results/{key}.yaml)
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

    # Wall-clock time
    time_file = results_dir / f"{exp_key}_time.txt"
    row["time_s"] = time_file.read_text().strip() if time_file.exists() else "N/A"

    rows.append(row)

fieldnames = ["experiment", "PSNR", "LPIPS", "SSIM", "MS_SSIM", "FID", "KID", "time_s"]
output_csv.parent.mkdir(parents=True, exist_ok=True)
with open(output_csv, "w", newline="") as f:
    csv.DictWriter(f, fieldnames=fieldnames).writeheader()
    csv.DictWriter(f, fieldnames=fieldnames).writerows(rows)

# Pretty-print summary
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
