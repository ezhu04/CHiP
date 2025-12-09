python3 tasks/CMRC/cmrc_evaluate.py \
    --bert_path bpe-ChineseBERT-base \
    --save_path output/CMRC-2018/bpe-train  \
    --test_file bpe-ChineseBERT-base/data/CMRC-2018/train/trial.json  \
    --pretrain_checkpoint output/CMRC-2018/bpe-train/checkpoint/epoch=6-val_loss=4.4132.ckpt \
    --gpus=0,1,
