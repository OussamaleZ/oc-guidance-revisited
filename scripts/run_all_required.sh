#!/bin/bash
# Master script: run all required experiments (5A, 5B, 5C) sequentially on 1 GPU
set -e

export DATA_ROOT=$(pwd)/data
export CUDA_VISIBLE_DEVICES=0

echo "===== Starting all required experiments ====="
echo "Start time: $(date)"

# --- 5A: Fair comparison NDTM vs DPS ---

echo ""
echo "===== 5A: Fair comparison - NDTM random inpainting ====="
bash scripts/fair_comparison/random_inp/ffhq/ndtm.sh

echo ""
echo "===== 5A: Fair comparison - DPS random inpainting ====="
bash scripts/fair_comparison/random_inp/ffhq/dps.sh

echo ""
echo "===== 5A: Fair comparison - NDTM Gaussian deblurring ====="
bash scripts/fair_comparison/deblur_gauss/ffhq/ndtm.sh

echo ""
echo "===== 5A: Fair comparison - DPS Gaussian deblurring ====="
bash scripts/fair_comparison/deblur_gauss/ffhq/dps.sh

# --- 5B: Square inpainting ---

echo ""
echo "===== 5B: NDTM square inpainting (128 + 64) ====="
bash scripts/method_scripts/square_inp/ffhq/ndtm.sh

echo ""
echo "===== 5B: DPS square inpainting (fair, 128 + 64) ====="
bash scripts/fair_comparison/square_inp/ffhq/dps.sh

echo ""
echo "===== 5B: NDTM square inpainting (fair, 128 + 64) ====="
bash scripts/fair_comparison/square_inp/ffhq/ndtm.sh

# --- 5C: Corrected formula ---

echo ""
echo "===== 5C: Corrected formula - random inpainting ====="
bash scripts/corrected_formula/random_inp/ffhq/ndtm_compare.sh

echo ""
echo "===== 5C: Corrected formula - Gaussian deblurring ====="
bash scripts/corrected_formula/deblur_gauss/ffhq/ndtm_compare.sh

echo ""
echo "===== All required experiments complete ====="
echo "End time: $(date)"
