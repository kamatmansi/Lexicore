"""
evaluate_classifier.py
Reproduces the LEGAL-BERT classification metrics on the held-out test set.

Run:
    python evaluate_classifier.py

This recomputes, on your own machine, the accuracy figure quoted in the
report. The test set is the one saved during training in
data/cuad_paragraph.json - 101 contracts that were never seen during
training, split by CONTRACT rather than by sample so no contract appears
in both sets.

Takes a few minutes on CPU (2,919 samples). Use --sample N for a quick
check during a demo.
"""

import argparse
import json
import os
import time

DATA = os.path.join("data", "cuad_paragraph.json")
MODEL_DIR = os.path.join("models", "legalbert-cuad")
BATCH = 32
MAX_LEN = 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0,
                    help="evaluate only the first N test samples (quick check)")
    ap.add_argument("--report", action="store_true",
                    help="also print the per-class breakdown")
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from sklearn.metrics import (accuracy_score, f1_score,
                                 classification_report)

    if not os.path.exists(DATA):
        raise SystemExit(f"{DATA} not found. This is the train/test split "
                         f"saved during training in Colab.")
    if not os.path.isdir(MODEL_DIR):
        raise SystemExit(f"{MODEL_DIR} not found. Extract the fine-tuned "
                         f"checkpoint there.")

    with open(DATA, encoding="utf-8") as f:
        d = json.load(f)

    test = d["test"]
    if args.sample:
        test = test[:args.sample]

    texts = [r["clause_text"] for r in test]
    gold = [r["clause_type"] for r in test]
    contracts = {r["contract"] for r in test}
    train_contracts = {r["contract"] for r in d["train"]}

    print("=" * 64)
    print("LEGAL-BERT CLAUSE CLASSIFICATION - held-out test set")
    print("=" * 64)
    print(f"Model          : {MODEL_DIR}")
    print(f"Test samples   : {len(test)}")
    print(f"Test contracts : {len(contracts)}")
    print(f"Train contracts: {len(train_contracts)}")
    print(f"Overlap        : {len(contracts & train_contracts)}  "
          f"(must be 0 - split is by contract, not by sample)")
    print()

    print("Loading model...")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    print(f"Classes        : {len(model.config.id2label)}")
    print()

    preds = []
    started = time.perf_counter()

    for i in range(0, len(texts), BATCH):
        batch = texts[i:i + BATCH]
        enc = tok(batch, truncation=True, max_length=MAX_LEN,
                  padding=True, return_tensors="pt")
        with torch.no_grad():
            logits = model(**enc).logits
        for j in logits.argmax(dim=-1).tolist():
            preds.append(model.config.id2label[j])

        done = min(i + BATCH, len(texts))
        print(f"\r  {done}/{len(texts)} samples", end="", flush=True)

    elapsed = time.perf_counter() - started
    print(f"\n  done in {elapsed:.1f}s\n")

    acc = accuracy_score(gold, preds)
    f1m = f1_score(gold, preds, average="macro", zero_division=0)
    f1w = f1_score(gold, preds, average="weighted", zero_division=0)

    print("=" * 64)
    print("RESULTS")
    print("=" * 64)
    print(f"  Accuracy     : {acc:.4f}")
    print(f"  F1 macro     : {f1m:.4f}")
    print(f"  F1 weighted  : {f1w:.4f}")
    print()
    print("  Accuracy is higher than F1 macro because the classes are")
    print("  imbalanced: common types (Parties, ~2,250 training samples)")
    print("  score well, rare ones (Third Party Beneficiary, ~39) drag the")
    print("  macro average down. F1 macro treats every class equally.")
    print()
    print("  Baseline for comparison: TF-IDF + logistic regression, 0.677 -")
    print("  but measured on a leaky sample-level split, i.e. an easier test.")

    if args.report:
        print()
        print("=" * 64)
        print("PER-CLASS BREAKDOWN")
        print("=" * 64)
        print(classification_report(gold, preds, zero_division=0))


if __name__ == "__main__":
    main()