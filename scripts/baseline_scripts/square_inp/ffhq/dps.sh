exp_root=${DATA_ROOT}/exps/ffhq/square_inp/baselines/dps
ROOT_DIR=$(pwd)
ckpt_root=${ROOT_DIR}/ckpts
save_deg=True
save_ori=True
overwrite=True
smoke_test=50
batch_size=1
num_gpus=1
num_workers=0

## Dataset and Model Params ##
dataset_name=ffhq
config_name="${dataset_name}256_uncond"
model="${dataset_name}_uncond"
loader=imagenet256_ddrm

square_sizes=(128 64)

for square_size in "${square_sizes[@]}"; do

echo "Running DPS square inpainting: square_size=$square_size"

### Degradation parameters ###
deg_file=in2_square_${square_size}
mask_count=1000
sigma_y=0.005

### Tunable params ###
algo_name=dps
eta=0.5
t_start=0
t_end=1000
difussion_steps=1000
grad_term_weight=1.0

samples_root=\"task=${deg_file}_eta=${eta}_grad-term-weight=${grad_term_weight}_steps=${difussion_steps}\"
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
    deg=${deg_file} \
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

done
