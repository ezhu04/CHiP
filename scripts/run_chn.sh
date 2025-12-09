python tasks/ChnSetiCorp/ChnSetiCorp_trainer.py \
  --bert_path ChineseBERT-base \
  --data_dir chn/old_tsv \
  --save_path output/chn/train \
  --max_epoch=10 \
  --lr=2e-5 \
  --warmup_proporation 0.1 \
  --batch_size=16 \
  --weight_decay=0.0001 \
  --gpus=0,1 \
  --use_pretrained=true \
  --best_ckpt_path epoch=3-val_loss=0.1816-val_acc=0.9567.ckpt
  # --best_ckpt_path epoch=5-val_loss=0.2213-val_acc=0.9533.ckpt
  # --best_ckpt_path epoch=5-val_loss=0.2483-val_acc=0.9508.ckpt