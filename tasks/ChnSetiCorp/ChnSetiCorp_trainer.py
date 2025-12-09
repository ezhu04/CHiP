#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@file  : ChnSetiCorp_trainer.py
@author: zijun
@contact : zijun_sun@shannonai.com
@date  : 2021/6/30 15:35
@version: 1.0
@desc  : code for ChnSetiCorp task
"""
import argparse
import json
import os
import random
from functools import partial
from torchmetrics import Accuracy

import sys
# Add project root to Python path
REPO_PATH = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_PATH not in sys.path:
    sys.path.insert(0, REPO_PATH)

import pytorch_lightning as pl
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks.model_checkpoint import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy
from torch.nn import functional as F
from torch.nn.modules import CrossEntropyLoss
from torch.utils.data.dataloader import DataLoader
from transformers import BertConfig, get_linear_schedule_with_warmup
from torch.optim import AdamW

from datasets.chn_senti_corp_dataset import ChnSentCorpDataset
from datasets.collate_functions import collate_to_max_length
from models.modeling_glycebert import GlyceBertForSequenceClassification
from utils.random_seed import set_random_seed

from tokenizers import BertWordPieceTokenizer


set_random_seed(2333)
# set_random_seed(0)
# set_random_seed(8)


class ChnSentiClassificationTask(pl.LightningModule):

    def __init__(
        self,
        args: argparse.Namespace
    ):
        """Initialize a models, tokenizer and config."""
        super().__init__()
        self.args = args
        if isinstance(args, argparse.Namespace):
            self.save_hyperparameters(args)
        self.bert_dir = args.bert_path
        
        if args.use_pretrained == True:
            self.bert_config = BertConfig.from_pretrained(self.bert_dir, output_hidden_states=False)
            self.model = GlyceBertForSequenceClassification.from_pretrained(self.bert_dir)
        else:
            self.bert_config = BertConfig.from_json_file(self.bert_dir + "/config.json")
            self.bert_config.output_hidden_states=False
            self.model = GlyceBertForSequenceClassification(self.bert_config)

        self.loss_fn = CrossEntropyLoss()
        self.acc = Accuracy(num_classes=self.bert_config.num_labels, task="multiclass")
        gpus_string = self.args.gpus if not self.args.gpus.endswith(',') else self.args.gpus[:-1]
        self.num_gpus = len(gpus_string.split(","))
        
        self.validation_step_outputs = []
        self.test_step_outputs = []
        self.test_predictions = []
        self.test_labels = []

        self.tokenizer = BertWordPieceTokenizer(
            self.bert_dir + "/vocab.txt",
            lowercase=True
        )

    def configure_optimizers(self):
        """Prepare optimizer and schedule (linear warmup and decay)"""
        model = self.model
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
                "weight_decay": self.args.weight_decay,
            },
            {
                "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        optimizer = AdamW(optimizer_grouped_parameters,
                          betas=(0.9, 0.98),  # according to RoBERTa paper
                          lr=self.args.lr,
                          eps=self.args.adam_epsilon)
        t_total = len(self.train_dataloader()) // self.args.accumulate_grad_batches * self.args.max_epochs
        warmup_steps = int(self.args.warmup_proporation * t_total)
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps,
                                                    num_training_steps=t_total)

        return [optimizer], [{"scheduler": scheduler, "interval": "step"}]

    def forward(self, input_ids, pinyin_ids):
        """"""
        attention_mask = (input_ids != 0).long()
        return self.model(input_ids, pinyin_ids, attention_mask=attention_mask)

    def compute_loss_and_acc(self, batch):
        input_ids, pinyin_ids, labels = batch
        batch_size, length = input_ids.shape
        pinyin_ids = pinyin_ids.view(batch_size, length, 8)
        y = labels.view(-1)
        y_hat = self.forward(
            input_ids=input_ids,
            pinyin_ids=pinyin_ids
        )
        # compute loss
        loss = self.loss_fn(y_hat[0], y)
        # compute acc
        predict_scores = F.softmax(y_hat[0], dim=1)
        predict_labels = torch.argmax(predict_scores, dim=-1)
        acc = self.acc(predict_labels, y)

        self.test_predictions.extend(predict_labels.cpu().tolist())
        self.test_labels.extend(y.cpu().tolist())
        return loss, acc

    def training_step(self, batch, batch_idx):
        """"""
        loss, acc = self.compute_loss_and_acc(batch)
        tf_board_logs = {
            "train_loss": loss,
            "train_acc": acc,
            "lr": self.trainer.optimizers[0].param_groups[0]['lr']
        }
        return {'loss': loss, 'log': tf_board_logs}

    def validation_step(self, batch, batch_idx):
        """"""
        loss, acc = self.compute_loss_and_acc(batch)
        self.log("val_loss", loss, prog_bar=True, sync_dist=True)
        self.log("val_acc", acc, prog_bar=True, sync_dist=True)
        d = {'val_loss': loss, "val_acc": acc}
        self.validation_step_outputs.append(d)
        # return {'val_loss': loss, "val_acc": acc}
        return d

    def on_validation_epoch_end(self):
        """"""
        avg_loss = torch.stack([x['val_loss'] for x in self.validation_step_outputs]).mean()
        avg_acc = torch.stack([x['val_acc'] for x in self.validation_step_outputs]).mean() / self.num_gpus
        tensorboard_logs = {'val_loss': avg_loss, 'val_acc': avg_acc}
        print(avg_loss, avg_acc)
        self.validation_step_outputs.clear()
        self.test_predictions.clear()
        return {'val_loss': avg_loss, 'log': tensorboard_logs}

    def train_dataloader(self) -> DataLoader:
        return self.get_dataloader("train")

    def val_dataloader(self):
        return self.get_dataloader("dev")

    def get_dataloader(self, prefix="train") -> DataLoader:
        """get training dataloader"""

        dataset = ChnSentCorpDataset(data_path=os.path.join(self.args.data_dir, prefix + '.tsv'),
                                     chinese_bert_path=self.args.bert_path,
                                     max_length=self.args.max_length)

        dataloader = DataLoader(
            dataset=dataset,
            batch_size=self.args.batch_size,
            num_workers=self.args.workers,
            collate_fn=partial(collate_to_max_length, fill_values=[0, 0, 0]),
            drop_last=False
        )
        return dataloader

    def test_dataloader(self):
        return self.get_dataloader("test")

    def test_step(self, batch, batch_idx):
        loss, acc = self.compute_loss_and_acc(batch)
        d = {'test_loss': loss, "test_acc": acc}
        self.test_step_outputs.append(d)
        return d

    def on_test_epoch_end(self):
        test_loss = torch.stack([x['test_loss'] for x in self.test_step_outputs]).mean()
        test_acc = torch.stack([x['test_acc'] for x in self.test_step_outputs]).mean() / self.num_gpus
        tensorboard_logs = {'test_loss': test_loss, 'test_acc': test_acc}
        self.save_test_predictions()
        self.test_step_outputs.clear()
        self.test_predictions.clear()
        return {'test_loss': test_loss, 'log': tensorboard_logs}

    
    def save_test_predictions(self):
        """Save test predictions to a file"""
        if len(self.test_predictions) == 0:
            return
        
        # Create predictions file path
        predictions_file = os.path.join(self.args.save_path, "test_predictions.txt")
        
        print(f"\nSaving {len(self.test_predictions)} test predictions to {predictions_file}")
        
        with open(predictions_file, 'w', encoding='utf-8') as f:
            f.write("Index\tTrue_Label\tPredicted_Label\tCorrect\n")
            f.write("=" * 50 + "\n")
            
            correct_count = 0
            for idx, (true_label, pred_label) in enumerate(zip(self.test_labels, self.test_predictions)):
                is_correct = 1 if true_label == pred_label else 0
                correct_count += is_correct
                f.write(f"{idx}\t{true_label}\t{pred_label}\t{is_correct}\n")
            
            f.write("=" * 50 + "\n")
            f.write(f"Total: {len(self.test_predictions)}\n")
            f.write(f"Correct: {correct_count}\n")
            f.write(f"Accuracy: {correct_count / len(self.test_predictions):.4f}\n")
        
        print(f"Predictions saved! Accuracy: {correct_count / len(self.test_predictions):.4f}")
        print(f"{len(self.test_predictions) = }")
        print(f"First 10 predictions:")
        for idx in range(min(10, len(self.test_predictions))):
            print(f"  Example {idx}: True={self.test_labels[idx]}, Pred={self.test_predictions[idx]}")
    


def get_parser():
    parser = argparse.ArgumentParser(description="Training")
    parser.add_argument("--bert_path", required=True, type=str, help="bert config file")
    parser.add_argument("--data_dir", required=True, type=str, help="train data path")
    parser.add_argument("--save_path", required=True, type=str, help="train data path")
    parser.add_argument("--batch_size", type=int, default=8, help="batch size")
    parser.add_argument("--lr", type=float, default=2e-5, help="learning rate")
    parser.add_argument("--workers", type=int, default=3, help="num workers for dataloader")
    parser.add_argument("--weight_decay", default=0.0, type=float, help="Weight decay if we apply some.")
    parser.add_argument("--adam_epsilon", default=1e-8, type=float, help="Epsilon for Adam optimizer.")
    parser.add_argument("--warmup_steps", default=0, type=int, help="warmup steps")
    parser.add_argument("--use_memory", action="store_true", help="load datasets to memory to accelerate.")
    parser.add_argument("--max_length", default=512, type=int, help="max length of datasets")
    parser.add_argument("--checkpoint_path", type=str, help="train checkpoint")
    parser.add_argument("--save_topk", default=1, type=int, help="save topk checkpoint")
    parser.add_argument("--mode", default='train', type=str, help="train or evaluate")
    parser.add_argument("--warmup_proporation", default=0.01, type=float, help="warmup proporation")

    parser.add_argument("--gpus", type=str, default=None, help="GPUs to use (e.g., '0,1,2,3')")
    parser.add_argument("--max_epochs", type=int, default=None, help="Maximum number of epochs")
    parser.add_argument("--val_check_interval", type=float, default=None, help="How often to check validation set")
    parser.add_argument("--accumulate_grad_batches", type=int, default=1, help="Number of batches to accumulate gradients")
    parser.add_argument("--use_pretrained", type=bool, default=False, help="Whether or not we want to use a pretrained model")
    parser.add_argument("--best_ckpt_path", type=str, default=None, help="Best .ckpt path")

    return parser


def evaluate(args, model):
    ckpt_path = os.path.join(args.save_path, f'checkpoint/{args.best_ckpt_path}')
    checkpoint = torch.load(ckpt_path, map_location=torch.device('cpu'))
    model.load_state_dict(checkpoint['state_dict'])
    
    trainer = pl.Trainer(
        accelerator='gpu',
        devices="0,", # use 1 gpu to avoid interleaving when writing to test_predictions.txt
    )
    trainer.test(model)

def main():
    """main"""
    parser = get_parser()
    args = parser.parse_args()

    # create save path if doesn't exit
    if not os.path.exists(args.save_path):
        os.mkdir(args.save_path)

    model = ChnSentiClassificationTask(args)

    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(args.save_path, 'checkpoint'),
        filename='{epoch}-{val_loss:.4f}-{val_acc:.4f}',
        save_top_k=args.save_topk,
        save_last=False,
        monitor="val_acc",
        mode="max",
    )
    logger = TensorBoardLogger(
        save_dir=args.save_path,
        name='log'
    )

    # save args
    with open(os.path.join(args.save_path, 'checkpoint', "args.json"), 'w') as f:
        args_dict = args.__dict__
        json.dump(args_dict, f, indent=4)

    trainer = pl.Trainer(
        accelerator='gpu',
        devices=args.gpus,
        max_epochs=args.max_epochs if hasattr(args, 'max_epochs') else None,
        strategy=DDPStrategy(find_unused_parameters=True),
        val_check_interval=args.val_check_interval if hasattr(args, 'val_check_interval') else None,
        accumulate_grad_batches=args.accumulate_grad_batches if hasattr(args, 'accumulate_grad_batches') else None,
        callbacks=[checkpoint_callback],
        logger=logger
    )

    trainer.fit(model) # comment out if not training
    # evaluate(args, model) # comment out if not evaluating


if __name__ == '__main__':
    from multiprocessing import freeze_support

    freeze_support()
    main()
