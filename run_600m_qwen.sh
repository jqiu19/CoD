# Define the set of learning rates and normalization types
norm_type=$1
learning_rates=5e-4
export NORM_TYPE=$norm_type
export POST_NUM=$2
initialization_method='Gaussian_default'
gpu="0,1,2,3,4,5,6,7"

export NORM_TYPE="$norm_type"
export POST_NUM="$2"
#export WANDB_MODE=disabled
export WANDB_MODE=offline

# Function to run a single training task

echo "Training with learning rate: $learning_rates, norm type: $norm_type on GPU $gpu"

CUDA_VISIBLE_DEVICES=$gpu torchrun --nproc_per_node 8 --master_port=29519 torchrun_main_qwen.py \
  --model_config configs/qwen3_600m.json \
  --lr "$learning_rates" \
  --batch_size 32 \
  --total_batch_size 512 \
  --num_training_steps 90000 \
  --warmup_steps 9000 \
  --dtype bfloat16 \
  --eval_every 1000 \
  --optimizer adam \
  --grad_clipping 0.0 \
  --run_name "qwen3_600m_${norm_type}_lr${learning_rates}_${initialization_method}" \
  --save_dir "qwen3_600m_${norm_type}_lr${learning_rates}_${initialization_method}" \
  --initialization "$initialization_method" \
  --init_name "qr"
