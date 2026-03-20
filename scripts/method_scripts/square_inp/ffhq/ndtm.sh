exp_root=${DATA_ROOT}/exps/ffhq/square_inp/sota/
ROOT_DIR=$(pwd)
ckpt_root=${ROOT_DIR}/ckpts
save_deg=True
save_ori=True
overwrite=True
smoke_test=50
batch_size=5

## Dataset and Model Params ##
config_name=ffhq256_uncond
model=ffhq_uncond
loader=imagenet256_ddrm
num_workers=0
num_gpus=1

# Paper's random inpainting hyperparams for FFHQ (Table 9)
Ms=(2)
etas=(0.2)
gammas=(4.0)
t_ends=(500)
square_sizes=(128 64)

for square_size in "${square_sizes[@]}"; do
for t_end in "${t_ends[@]}"; do
for combine_fn_gamma_t in "${gammas[@]}"; do
for M in "${Ms[@]}"; do
for eta in "${etas[@]}"; do

echo "Running NDTM square inpainting: square_size=$square_size t_end=$t_end gamma_t=$combine_fn_gamma_t"

### Tunable params ###
algo=ndtm
w_terminal=1.0
w_control=zero
w_score=zero
algo_init_xT=guided
algo_init_control=zero
combine_fn_name=additive
u_lr=0.01
u_lr_scheduler=linear

### Degradation parameters ###
deg_file=in2_square_${square_size}
mask_count=1000
sigma_y=0.005

### Fixed params ###
diffusion_steps=50
t_start=0

samples_root=\"${algo}_${model}_num_steps=${diffusion_steps}_u_lr=${u_lr}_init_xT=${algo_init_xT}_M=${M}_t_start=${t_start}_t_end=${t_end}_gamma_t=${combine_fn_gamma_t}_eta=${eta}_w_terminal=${w_terminal}_w_control=${w_control}_w_score=${w_score}_${deg_file}\"

RANDOM_PORT=$((8000 + RANDOM % 1000))
echo "Using random port: $RANDOM_PORT"

python main.py \
    --config-name=$config_name \
    diffusion=ddpm \
    classifier=none \
    algo=$algo \
    algo.denoise=False \
    algo.M=$M \
    algo.sigma_y=$sigma_y \
    algo.u_lr=$u_lr \
    algo.u_lr_scheduler=$u_lr_scheduler \
    algo.eta=$eta \
    algo.w_terminal=$w_terminal \
    algo.w_score=$w_score \
    algo.w_control=$w_control \
    algo.init_xT=${algo_init_xT} \
    algo.init_control=${algo_init_control} \
    algo.combine_fn.name=${combine_fn_name} \
    algo.combine_fn.gamma_t=${combine_fn_gamma_t} \
    deg=${deg_file} \
    deg.mask_count=$mask_count \
    loader=$loader \
    loader.batch_size=$batch_size \
    loader.num_workers=$num_workers \
    dist.num_processes_per_node=$num_gpus \
    dist.port=$RANDOM_PORT \
    exp.t_start=$t_start \
    exp.t_end=$t_end \
    exp.num_steps=${diffusion_steps} \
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

echo "Job completed on $(date)"

done
done
done
done
done
