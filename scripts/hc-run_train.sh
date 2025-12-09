time python3 tasks/CMRC/cmrc_trainer.py \
      --bert_path hc-ChineseBERT-base \
      --data_dir hc-ChineseBERT-base/data/CMRC-2018/train \
      --save_path output/CMRC-2018/hc-train \
      --gpus=0,1, \
      --batch_size=8 \
      --lr=3e-5 \
      --max_epochs=10 \
      --warmup_proporation 0.1 \
      --save_topk 1 \
