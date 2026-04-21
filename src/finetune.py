"""
finetune.py
Fine-tunes Amazon Chronos-T5-Small on a user-provided time series CSV
using HuggingFace Trainer with early stopping.

Usage:
    python src/finetune.py \
        --data data/revenue.csv \
        --target revenue \
        --date-col date \
        --epochs 10 \
        --output models/chronos-finetuned
"""

import argparse
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import ChronosConfig, ChronosPipeline
from datasets import Dataset
from transformers import Trainer, TrainingArguments, EarlyStoppingCallback

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CHRONOS_MODEL = "amazon/chronos-t5-small"
CONTEXT_LENGTH = 512
PREDICTION_LENGTH = 64


def load_series(csv_path: str, target: str, date_col: str) -> np.ndarray:
    df = pd.read_csv(csv_path, parse_dates=[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)
    values = df[target].astype(float).values
    logger.info("Loaded %d time steps from %s[%s]", len(values), csv_path, target)
    return values


def make_windows(series: np.ndarray, context_len: int, pred_len: int) -> list[dict]:
    """Slide a window over the series to create (context, target) pairs."""
    windows = []
    total = context_len + pred_len
    for start in range(0, len(series) - total + 1, pred_len // 2):
        context = series[start: start + context_len].tolist()
        target = series[start + context_len: start + total].tolist()
        windows.append({"context": context, "target": target})
    logger.info("Created %d training windows", len(windows))
    return windows


def build_dataset(windows: list[dict]) -> Dataset:
    return Dataset.from_list(windows)


def train(args):
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    series = load_series(args.data, args.target, args.date_col)
    windows = make_windows(series, CONTEXT_LENGTH, PREDICTION_LENGTH)

    # Split 90/10
    split = int(len(windows) * 0.9)
    train_ds = build_dataset(windows[:split])
    eval_ds = build_dataset(windows[split:])

    logger.info("Loading Chronos pipeline: %s", CHRONOS_MODEL)
    pipeline = ChronosPipeline.from_pretrained(
        CHRONOS_MODEL,
        device_map="auto" if torch.cuda.is_available() else "cpu",
        torch_dtype=torch.float32,
    )

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_steps=50,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        logging_steps=20,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=pipeline.model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    logger.info("Starting fine-tuning...")
    trainer.train()

    pipeline.model.save_pretrained(str(output_dir))
    pipeline.tokenizer.save_pretrained(str(output_dir))
    logger.info("Fine-tuned model saved to %s", output_dir)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="Path to CSV file")
    p.add_argument("--target", required=True, help="Target column name")
    p.add_argument("--date-col", default="date", help="Date column name")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--output", default="models/chronos-finetuned")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
