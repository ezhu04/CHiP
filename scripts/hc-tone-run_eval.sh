python3 tasks/CMRC/cmrc_evaluate.py \
    --bert_path hc-tone-ChineseBERT-base \
    --save_path output/CMRC-2018/hc_tone-train  \
    --test_file hc-tone-ChineseBERT-base/data/CMRC-2018/train/trial.json  \
    --pretrain_checkpoint output/CMRC-2018/hc_tone-train/checkpoint/epoch=2-val_loss=4.3779.ckpt \
    --gpus=0,1,
