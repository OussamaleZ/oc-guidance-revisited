exp_root=${DATA_ROOT}/outputs/imagenet/large_inp/reddiff
ROOT_DIR=$(pwd)
ckpt_root=${DATA_ROOT}/ckpts
save_deg=True
save_ori=True
overwrite=True
smoke_test=0
batch_size=10
num_gpus=1
num_workers=1

## Dataset and Model Params ##
dataset_name=imagenet
config_name="${dataset_name}256_uncond"
model="${dataset_name}_uncond"
loader=imagenet256_ddrm

### Degradation parameters ###
deg_file=large_inp
mask_frac=0.9
mask_count=1000
sigma_y=0.005

### Tunable params ###
algo_name=reddiff
eta=0.0
sigma_x0=0
t_start=0
t_end=1000
lr=0.5
difussion_steps=50
grad_term_weight=0.25
denoise_term_weight="linear"

samples_root=\"task=${deg_file}_lr=${lr}_eta=${eta}_sigma-x0=${sigma_x0}_grad-term-weight=${grad_term_weight}_t-end=${t_end}_steps=${difussion_steps}_denoise-term-weight=${denoise_term_weight}_maskfrac=${mask_frac}\"
exp_name=\"exp\"

RANDOM_PORT=$((8000 + RANDOM % 1000))
echo "Using random port: $RANDOM_PORT"

python main.py \
    --config-name=$config_name \
    diffusion=ddpm \
    classifier=none \
    algo=${algo_name} \
    algo.eta=$eta \
    algo.sigma_y=${sigma_y} \
    algo.grad_term_weight=${grad_term_weight} \
    algo.denoise_term_weight=${denoise_term_weight} \
    algo.sigma_x0=${sigma_x0} \
    algo.lr=${lr} \
    deg=${deg_file} \
    deg.mask_frac=$mask_frac \
    deg.mask_count=$mask_count \
    loader=$loader \
    loader.batch_size=$batch_size \
    loader.num_workers=$num_workers \
    dist.num_processes_per_node=$num_gpus \
    dist.port=$RANDOM_PORT \
    exp.t_start=${t_start} \
    exp.t_end=${t_end} \
    exp.num_steps=${difussion_steps} \
    exp.seed=0 \
    exp.stride=ddpm_uniform \
    exp.root=$exp_root \
    exp.name=$exp_name \
    exp.ckpt_root=$ckpt_root \
    exp.samples_root=$samples_root \
    exp.overwrite=True \
    exp.use_wandb=False \
    exp.save_ori=$save_ori \
    exp.save_deg=$save_deg \
    exp.smoke_test=$smoke_test

echo "Job completed on $(date)"
