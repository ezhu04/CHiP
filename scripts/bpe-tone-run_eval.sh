python3 tasks/CMRC/cmrc_evaluate.py \
    --bert_path bpe-tone-ChineseBERT-base \
    --save_path output/CMRC-2018/bpe_tone-train  \
    --test_file bpe-tone-ChineseBERT-base/data/CMRC-2018/train/trial.json  \
    --pretrain_checkpoint output/CMRC-2018/bpe_tone-train/checkpoint/epoch=9-val_loss=3.8202.ckpt \
    --gpus=0,1