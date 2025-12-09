python tasks/ChnSetiCorp/ChnSetiCorp_trainer.py \
  --bert_path hc-tone-ChineseBERT-base \
  --data_dir chn/hc_tone_tsv \
  --save_path output/chn/hc_tone-train \
  --max_epoch=10 \
  --lr=2e-5 \
  --warmup_proporation 0.1 \
  --batch_size=16 \
  --weight_decay=0.0001 \
  --gpus=0,1 \
  --best_ckpt_path epoch=6-val_loss=0.6424-val_acc=0.6467.ckpt
  # --best_ckpt_path epoch=9-val_loss=0.6430-val_acc=0.6475.ckpt
  # --best_ckpt_path epoch=9-val_loss=0.6444-val_acc=0.6425.ckpt