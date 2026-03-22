# Define the set of learning rates and normalization types
norm_type=$1
learning_rates=5e-4
export NORM_TYPE=$norm_type
export POST_NUM=$2
initialization_method='Kaiming_FFN_SFLI'
gpu="0,1,2,3"
# Function to run a single training task

#export WANDB_MODE=disabled
export WANDB_MODE=offline

echo "Training with learning rate: $learning_rates, norm type: $norm_type on GPU $gpu"

CUDA_VISIBLE_DEVICES=$gpu torchrun --nproc_per_node 4 --master_port=29502 torchrun_main.py \
    --model_config configs/llama_350m.json \
    --lr $learning_rates \
    --batch_size 128 \
    --total_batch_size 512 \
    --num_training_steps 60000 \
    --warmup_steps 6000 \
    --weight_decay 0 \
    --dtype bfloat16 \
    --eval_every 1000 \
    --optimizer adam \
    --grad_clipping 0.0 \
    --run_name "350m_res_${norm_type}_lr${learning_rates}_initialization${initialization_method}_Kaiming_ALLFFN_SFLI_hdcoeffs0.5 * (768 ** (1 / 768) - 1)/10_bias1/768_basestd1.0_multiplegpu_c4" \
    --save_dir "350m_res_${norm_type}_lr${learning_rates}_initialization${initialization_method}_Kaiming_ALLFFN_SFLI_hdcoeffs0.5 * (768 ** (1 / 768) - 1)/10_bias1/768_basestd1.0_multiplegpu_c4" \
    --initialization "$initialization_method" \
    --init_name "qr"

    #_SFLI_hdcoeffs0.5 * (768 ** (1 / 768) - 1)/10_bias1/768_basestd1.0