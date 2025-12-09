python tasks/ChnSetiCorp/ChnSetiCorp_trainer.py \
  --bert_path hc-ChineseBERT-base \
  --data_dir chn/hc_tsv \
  --save_path output/chn/hc-train \
  --max_epoch=10 \
  --lr=2e-5 \
  --warmup_proporation 0.1 \
  --batch_size=16 \
  --weight_decay=0.0001 \
  --gpus=0,1 \
  --best_ckpt_path epoch=9-val_loss=0.3902-val_acc=0.8367.ckpt
  # --best_ckpt_path epoch=9-val_loss=0.3816-val_acc=0.8433.ckpt
  # --best_ckpt_path epoch=6-val_loss=0.3925-val_acc=0.8358.ckpt