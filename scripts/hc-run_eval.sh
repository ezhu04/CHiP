python3 tasks/CMRC/cmrc_evaluate.py \
    --bert_path hc-ChineseBERT-base \
    --save_path output/CMRC-2018/hc-train  \
    --test_file hc-ChineseBERT-base/data/CMRC-2018/train/trial.json  \
    --pretrain_checkpoint output/CMRC-2018/hc-train/checkpoint/epoch=8-val_loss=4.3691.ckpt \
    --gpus=0,1,
