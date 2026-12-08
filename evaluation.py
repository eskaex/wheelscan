import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)

from features import CLASSES, DISPLAY_EN


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return fn(*a, **k)


def evaluate_split(y_true, y_pred, proba=None):
    present = [c for c in CLASSES if c in set(y_true)]
    out = {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(_quiet(balanced_accuracy_score, y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, labels=present, average="macro",
                                                       zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, labels=present, average="macro",
                                                 zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)), 4),
        "report": classification_report(y_true, y_pred, labels=present, zero_division=0, output_dict=True),
    }
    if proba is not None and len(present) > 2:
        cols = [CLASSES.index(c) for c in present]
        p = proba[:, cols]
        p = p / np.clip(p.sum(1, keepdims=True), 1e-12, None)
        try:
            out["roc_auc_ovr"] = round(float(roc_auc_score(y_true, p, labels=present, multi_class="ovr",
                                                           average="macro")), 4)
        except ValueError:
            pass
    return out


def save_confusion(y_true, y_pred, title, path):
    present = [c for c in CLASSES if c in set(y_true) or c in set(y_pred)]
    cm = confusion_matrix(y_true, y_pred, labels=present)
    row = cm.sum(1, keepdims=True)
    norm = np.divide(cm, row, out=np.zeros_like(cm, dtype=float), where=row > 0)
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    names = [DISPLAY_EN[c] for c in present]
    ax.set_xticks(range(len(present)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(present)), names)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label asli")
    ax.set_title(title)
    ax.grid(False)
    for i in range(len(present)):
        for j in range(len(present)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}" if cm[i, j] else "0", ha="center", va="center",
                    fontsize=7, color="white" if norm[i, j] > 0.55 else "#1f1f1f")
    fig.colorbar(im, ax=ax, fraction=0.046, label="Proporsi per label asli (recall)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
