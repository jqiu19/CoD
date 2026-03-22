# hf-mirror 官方推荐的方法（专门为国内网络做的）是用它自带的下载工具 hfd.sh，基于 aria2，断点续传很稳
# bash 里设export HF_ENDPOINT="https://hf-mirror.com
# ./hfd.sh allenai/c4 --dataset \
#   --tool aria2c \
#   -x 8 \   最多 8 线程下载，可以按带宽改小/改大
#   --local-dir ./allenai-c4 \ 下载到当前目录下的 allenai-c4 文件夹，需要创建一个存数据集的目录
#   --include "c4.py" "en/*"  只下载 c4.py 和 en 目录下的文件


from datasets import load_dataset

local_dir = "/home/qjw/code/python_code/LLM/CoD/LayerNorm-Scaling/c4/allenai-c4"  # 换成 hfd 下载的目录

train_ds = load_dataset(local_dir, split="train")
print(train_ds)
