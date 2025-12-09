python tasks/ChnSetiCorp/ChnSetiCorp_trainer.py \
  --bert_path bpe-ChineseBERT-base \
  --data_dir chn/bpe_tsv \
  --save_path output/chn/bpe-train \
  --max_epoch=10 \
  --lr=2e-5 \
  --warmup_proporation 0.1 \
  --batch_size=16 \
  --weight_decay=0.0001 \
  --gpus=0,1 \
  --best_ckpt_path epoch=9-val_loss=0.3916-val_acc=0.8400.ckpt
  # --best_ckpt_path epoch=8-val_loss=0.3788-val_acc=0.8425.ckpt
  # --best_ckpt_path epoch=9-val_loss=0.3842-val_acc=0.8442.ckpt