python tasks/ChnSetiCorp/ChnSetiCorp_trainer.py \
  --bert_path bpe-tone-ChineseBERT-base \
  --data_dir chn/bpe_tone_tsv \
  --save_path output/chn/bpe_tone-train \
  --max_epoch=10 \
  --lr=2e-5 \
  --warmup_proporation 0.1 \
  --batch_size=16 \
  --weight_decay=0.0001 \
  --gpus=0,1 \
  --best_ckpt_path epoch=7-val_loss=0.5856-val_acc=0.6967.ckpt
  # --best_ckpt_path epoch=8-val_loss=0.5778-val_acc=0.6983.ckpt
  # --best_ckpt_path epoch=8-val_loss=0.5867-val_acc=0.6950.ckpt