#!/bin/bash
# Fair comparison: NDTM on random inpainting (FFHQ)
# Matched settings with DPS: same eta, same T, same seeds, same images
#
# NDTM paper settings for FFHQ random inpainting (Table 9):
#   M=2, gamma=4.0, eta=0.2, w_T=1.0, w_s=0, w_c=0, t_end=500, 50 steps
# We keep these and also run DPS with the same eta=0.2 and 50 steps.

exp_root=${DATA_ROOT}/exps/ffhq/fair_comparison/random_inp/
ROOT_DIR=$(pwd)
ckpt_root=${ROOT_DIR}/ckpts
save_deg=True
save_ori=True
smoke_test=100
batch_size=5

config_name=ffhq256_uncond
loader=imagenet256_ddrm
num_workers=0
num_gpus=1

algo=ndtm
M=2
eta=0.2
gamma_t=4.0
t_end=500
w_terminal=1.0
w_control=zero
w_score=zero
u_lr=0.01
sigma_y=0.005
deg_file=in2_random
diffusion_steps=50

samples_root=\"ndtm_M=${M}_eta=${eta}_gamma=${gamma_t}_wT=${w_terminal}_ws=${w_score}_wc=${w_control}_steps=${diffusion_steps}_tend=${t_end}\"

RANDOM_PORT=$((8000 + RANDOM % 1000))

python main.py \
    --config-name=$config_name \
    diffusion=ddpm \
    classifier=none \
    algo=$algo \
    algo.denoise=False \
    algo.M=$M \
    algo.sigma_y=$sigma_y \
    algo.u_lr=$u_lr \
    algo.u_lr_scheduler=linear \
    algo.eta=$eta \
    algo.w_terminal=$w_terminal \
    algo.w_score=$w_score \
    algo.w_control=$w_control \
    algo.init_xT=guided \
    algo.init_control=zero \
    algo.combine_fn.name=additive \
    algo.combine_fn.gamma_t=$gamma_t \
    deg=$deg_file \
    deg.mask_prob=0.9 \
    deg.mask_count=1000 \
    loader=$loader \
    loader.batch_size=$batch_size \
    loader.num_workers=$num_workers \
    dist.num_processes_per_node=$num_gpus \
    dist.port=$RANDOM_PORT \
    exp.t_start=0 \
    exp.t_end=$t_end \
    exp.num_steps=$diffusion_steps \
    exp.seed=0 \
    exp.stride=ddpm_uniform \
    exp.root=$exp_root \
    exp.name=samples \
    exp.ckpt_root=$ckpt_root \
    exp.samples_root=$samples_root \
    exp.overwrite=True \
    exp.use_wandb=False \
    exp.save_ori=$save_ori \
    exp.save_deg=$save_deg \
    exp.smoke_test=$smoke_test
