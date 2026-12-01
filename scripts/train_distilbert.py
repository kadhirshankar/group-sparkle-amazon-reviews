"""Fine-tune pretrained DistilBERT (Hugging Face) on the review sentiment labels."""

from __future__ import annotations

import argparse
import sys
import time
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_neural_network import prepare_data, save_loss_curves, to_ints  # noqa: E402
from src.text_preprocessing import clean_text  # noqa: E402
from src.training_utils import LABELS, calculate_metrics, save_confusion_matrix  # noqa: E402

MODEL_NAME = "distilbert-base-uncased"
MAX_TOKENS = 256  # 94% of training reviews fit completely; longer ones are cut
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"


@lru_cache(maxsize=2)
def get_tokenizer(pretrained):
    return AutoTokenizer.from_pretrained(pretrained)


def batches(texts, labels, batch_size=16, shuffle=False, *, pretrained=MODEL_NAME,
            max_tokens=MAX_TOKENS, bucket_by_length=False):
    """Yield (tokens, labels) one batch at a time, padded only to the longest review in the batch."""
    tokenizer = get_tokenizer(pretrained)
    texts = [clean_text(t) for t in texts]  # same HTML removal / "isn't" -> "is not" as the other models
    order = np.random.permutation(len(labels)) if shuffle else np.arange(len(labels))
    if bucket_by_length:
        window_size = 32 * batch_size
        for start in range(0, len(order), window_size):
            window = order[start:start + window_size]
            window[:] = sorted(window, key=lambda index: len(texts[index]))
    groups = [order[start:start + batch_size] for start in range(0, len(order), batch_size)]
    if bucket_by_length and shuffle:
        np.random.shuffle(groups)
    for rows in groups:
        tokens = tokenizer([texts[i] for i in rows], padding=True, truncation=True,
                           max_length=max_tokens, return_tensors="pt")
        yield tokens, torch.tensor(labels[rows])


def precision_context(mixed_precision):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if mixed_precision else nullcontext()


def evaluate(model, texts, labels, loss_fn, *, pretrained=MODEL_NAME, max_tokens=MAX_TOKENS,
             mixed_precision=False, batch_size=64):
    """Average loss and predicted class numbers, with dropout off and no gradients."""
    model.eval()
    total_loss, predictions = 0.0, []
    with torch.no_grad():
        for tokens, y in batches(texts, labels, batch_size=batch_size, pretrained=pretrained, max_tokens=max_tokens):
            with precision_context(mixed_precision):
                logits = model(**tokens.to(DEVICE)).logits
                total_loss += loss_fn(logits, y.to(DEVICE)).item() * len(y)
            predictions.append(logits.argmax(dim=1).cpu().numpy())
    return total_loss / len(labels), np.concatenate(predictions)


def train_model(
    train_texts, y_train, val_texts, y_val, lr=2e-5, epochs=2, *,
    selection_metric="macro_f1", class_weighting="balanced", batch_size=16,
    pretrained=MODEL_NAME, max_tokens=MAX_TOKENS, warmup_ratio=0.0, mixed_precision=False,
    bucket_by_length=False, eval_batch_size=64,
):
    """Fine-tune DistilBERT and keep the best epoch by the selected validation metric."""
    torch.manual_seed(49)
    np.random.seed(49)
    model = AutoModelForSequenceClassification.from_pretrained(
        pretrained,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={label: index for index, label in enumerate(LABELS)},
    ).to(DEVICE)
    weights = None
    if class_weighting == "balanced":
        class_weights = len(y_train) / (3 * np.bincount(y_train))
        weights = torch.tensor(class_weights, dtype=torch.float32, device=DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = None
    if warmup_ratio:
        total_steps = epochs * ((len(y_train) + batch_size - 1) // batch_size)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * warmup_ratio), total_steps)

    history, best_score, best_epoch, best_state = [], (-1.0, -1.0), None, None
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        training_batches = batches(
            train_texts, y_train, batch_size=batch_size, shuffle=True,
            pretrained=pretrained, max_tokens=max_tokens, bucket_by_length=bucket_by_length,
        )
        for step, (tokens, y) in enumerate(training_batches, start=1):
            y = y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            with precision_context(mixed_precision):
                logits = model(**tokens.to(DEVICE)).logits
                loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            total_loss += loss.item() * len(y)
            if step % 200 == 0:
                examples_seen = min(step * batch_size, len(y_train))
                print(f"  epoch {epoch}  batch {step}  running loss {total_loss / examples_seen:.4f}", flush=True)

        val_loss, val_predictions = evaluate(
            model, val_texts, y_val, loss_fn, pretrained=pretrained, max_tokens=max_tokens,
            mixed_precision=mixed_precision, batch_size=eval_batch_size,
        )
        val_f1 = f1_score(y_val, val_predictions, labels=range(len(LABELS)), average="macro", zero_division=0)
        val_accuracy = accuracy_score(y_val, val_predictions)
        history.append({
            "epoch": epoch,
            "train_loss": total_loss / len(y_train),
            "val_loss": val_loss,
            "val_macro_f1": val_f1,
            "val_accuracy": val_accuracy,
        })
        print(
            f"epoch {epoch}  train loss {history[-1]['train_loss']:.4f}  val loss {val_loss:.4f}"
            f"  val accuracy {val_accuracy:.4f}  val macro F1 {val_f1:.4f}",
            flush=True,
        )

        score = (val_accuracy, val_f1) if selection_metric == "accuracy" else (val_f1, 0.0)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {name: weight.detach().cpu().clone() for name, weight in model.state_dict().items()}

    model.load_state_dict(best_state)
    for row in history:
        row["selected_checkpoint"] = row["epoch"] == best_epoch
    return model, history


def review_texts(reviews, include_summary):
    if include_summary:
        return (reviews["Summary"].fillna("") + "\n\n" + reviews["Text"]).tolist()
    return reviews["Text"].tolist()


def normalized_review_keys(reviews):
    return reviews["Text"].map(clean_text).str.split().str.join(" ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/group_sample_seed49.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/m3"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--pretrained", default=MODEL_NAME, help="Hugging Face model ID or local checkpoint directory.")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.0, help="Enable linear warmup and decay when set above zero.")
    parser.add_argument("--mixed-precision", action="store_true", help="Use CUDA bfloat16 autocast.")
    parser.add_argument("--bucket-by-length", action="store_true", help="Group similarly sized training reviews to reduce padding.")
    parser.add_argument("--selection-metric", choices=("macro_f1", "accuracy"), default="macro_f1")
    parser.add_argument("--class-weighting", choices=("balanced", "none"), default="balanced")
    parser.add_argument("--include-summary", action="store_true", help="Prepend the review title to its body.")
    parser.add_argument("--exclude-normalized-overlap", action="store_true", help="Remove from development any normalized review text present in a higher-priority split.")
    parser.add_argument("--validation-only", action="store_true", help="Write validation history without scoring the test set or saving a model.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.eval_batch_size, args.max_tokens) < 1:
        parser.error("epoch count, batch sizes, and token limit must be positive")
    if not 0 <= args.warmup_ratio < 1 or args.learning_rate <= 0:
        parser.error("warmup ratio must be in [0, 1) and learning rate must be positive")
    if args.mixed_precision and (DEVICE != "cuda" or not torch.cuda.is_bf16_supported()):
        parser.error("--mixed-precision requires a CUDA GPU with bfloat16 support")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    matplotlib.use("Agg")
    name = "distilbert"

    train, val, test = prepare_data(args.data)  # same split and validation set as Model A
    if args.exclude_normalized_overlap:
        test_keys = set(normalized_review_keys(test))
        val = val.loc[~normalized_review_keys(val).isin(test_keys)]
        evaluation_keys = test_keys.union(normalized_review_keys(val))
        train = train.loc[~normalized_review_keys(train).isin(evaluation_keys)]
    if args.include_summary and "Summary" not in train.columns:
        parser.error("--include-summary requires a Summary column in --data")
    if DEVICE == "cuda":
        torch.set_float32_matmul_precision("high")
    print(f"Training {args.pretrained} on {DEVICE} with {len(train):,} training and {len(val):,} validation reviews", flush=True)
    started = time.perf_counter()
    model, history = train_model(
        review_texts(train, args.include_summary), to_ints(train),
        review_texts(val, args.include_summary), to_ints(val),
        lr=args.learning_rate, epochs=args.epochs, selection_metric=args.selection_metric,
        class_weighting=args.class_weighting, batch_size=args.batch_size, pretrained=args.pretrained,
        max_tokens=args.max_tokens, warmup_ratio=args.warmup_ratio, mixed_precision=args.mixed_precision,
        bucket_by_length=args.bucket_by_length, eval_batch_size=args.eval_batch_size,
    )
    seconds = time.perf_counter() - started
    best_epoch = next(row["epoch"] for row in history if row["selected_checkpoint"])
    if args.validation_only:
        save_loss_curves(history, args.output_dir, name, "DistilBERT (fine-tuned)", best_epoch=best_epoch)
        return

    checkpoint_dir = args.models_dir / name
    model.config.review_uses_summary = args.include_summary
    model.config.review_max_tokens = args.max_tokens
    model.save_pretrained(checkpoint_dir)
    get_tokenizer(args.pretrained).save_pretrained(checkpoint_dir)
    print(f"Saved epoch {best_epoch} to {checkpoint_dir}", flush=True)

    _, test_predictions = evaluate(
        model, review_texts(test, args.include_summary), to_ints(test), nn.CrossEntropyLoss(),
        pretrained=args.pretrained, max_tokens=args.max_tokens, mixed_precision=args.mixed_precision,
        batch_size=args.eval_batch_size,
    )
    y_true = np.array(LABELS)[to_ints(test)]
    y_pred = np.array(LABELS)[test_predictions]

    metrics = calculate_metrics(name, y_true, y_pred, seconds)
    pd.DataFrame([metrics]).to_csv(args.output_dir / f"{name}_metrics.csv", index=False)
    report = classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().to_csv(args.output_dir / f"{name}_class_report.csv")
    print(pd.DataFrame([metrics]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    save_confusion_matrix(name, y_true, y_pred, args.output_dir, title="DistilBERT (fine-tuned) Confusion Matrix")
    save_loss_curves(history, args.output_dir, name, "DistilBERT (fine-tuned)", best_epoch=best_epoch)
    print(f"Artifacts written to {args.output_dir}; model saved to {args.models_dir / name}")


if __name__ == "__main__":
    main()
