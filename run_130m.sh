#!/usr/bin/env bash

norm_type=$1
learning_rates=2e-3
initialization_method='gaussian_FFN_SFLI'
gpu="2,3"   # 使用 GPU 0,1,2 三张卡

export NORM_TYPE="$norm_type"
export POST_NUM="$2"
#export WANDB_MODE=disabled
export WANDB_MODE=offline


echo "Training with learning rate: $learning_rates, norm type: $norm_type on GPUs $gpu"

CUDA_VISIBLE_DEVICES=$gpu torchrun --nproc_per_node 2 --master_port=29502 torchrun_main.py \
    --model_config configs/llama_130m.json \
    --lr "$learning_rates" \
    --batch_size 64 \
    --total_batch_size 512 \
    --num_training_steps 20000 \
    --warmup_steps 2000 \
    --weight_decay 0 \
    --dtype bfloat16 \
    --eval_every 1000 \
    --optimizer adam \
    --grad_clipping 0.0 \
    --run_name "130m_res_${norm_type}_lr${learning_rates}_${initialization_method}_LNS_Gaussian_ALLFFN_SFLI_hdcoeffs0.5 * (768 ** (1 / 768) - 1)/10_bias1/768_basestd1.0_multiplegpu_c4" \
    --save_dir "130m_res_${norm_type}_lr${learning_rates}_${initialization_method}_LNS_Gaussian_ALLFFN_SFLI_hdcoeffs0.5 * (768 ** (1 / 768) - 1)/10_bias1/768_basestd1.0_multiplegpu_c4" \
    --initialization "$initialization_method" \
    --init_name "qr"

    #ALLFFN_SFLI_hdcoeffs0.5 * (768 ** (1 / 768) - 1)/10_bias1/768_basestd1.0
    #hdcoeffs0.5 * (768 ** (1 / 768) - 1)/10_bias1/768_basestd1.0


