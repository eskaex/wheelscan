"""
Langkah 3: latih CNN buatan sendiri sebagai pembanding akhir.

CNN tidak memakai tabel fitur; ia belajar langsung dari piksel 128x128.
Jalankan di Colab atau Kaggle dengan GPU T4 (Colab: Runtime > Change runtime type > T4 GPU).

Contoh:
  python train_cnn.py
  python train_cnn.py --epochs 10 --no-augment
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score

from cnn import WheelScanCNN, to_tensor
from data_utils import load_manifest, split_masks
from evaluation import evaluate_split, save_confusion
from features import CLASSES, preprocess

RESULTS = Path("results")
MODELS = Path("models")


def load_images(paths):
    return np.stack([preprocess(Image.open(p)) for p in paths])


def augment(x):
    """Augmentasi ringan di GPU: flip horizontal + geser acak (pad 8 lalu crop)."""
    n = x.shape[0]
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    pad = nn.functional.pad(x, (8, 8, 8, 8), mode="reflect")
    i, j = np.random.randint(0, 17, size=2)
    x = pad[:, :, i:i + 128, j:j + 128]
    # variasi kecerahan
    return x * (1 + 0.2 * (torch.rand(n, 1, 1, 1, device=x.device) - 0.5))


@torch.no_grad()
def predict_proba(model, imgs, mean, std, device, bs=256):
    model.eval()
    out = []
    for s in range(0, len(imgs), bs):
        xb = to_tensor(imgs[s:s + bs], mean, std).to(device)
        out.append(torch.softmax(model(xb), 1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--no-augment", action="store_true")
    a = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device, "(disarankan GPU)" if device == "cpu" else "")
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    man = load_manifest()
    sets = {k: man[m] for k, m in split_masks(man).items()}
    imgs = {k: load_images(v.path) for k, v in sets.items() if len(v)}
    labels = {k: v.label.to_numpy() for k, v in sets.items() if len(v)}
    cls_idx = {c: i for i, c in enumerate(CLASSES)}
    ytr = torch.tensor([cls_idx[c] for c in labels["train"]])

    mean = (imgs["train"].reshape(-1, 3).mean(0) / 255).tolist()
    std = (imgs["train"].reshape(-1, 3).std(0) / 255).tolist()

    counts = np.bincount(ytr.numpy(), minlength=len(CLASSES)).astype(float)
    weights = torch.tensor(counts.sum() / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32)

    model = WheelScanCNN(len(CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * int(np.ceil(len(ytr) / a.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=0.1)

    best_f1, best_state, history, best_ep = -1, None, [], 0
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(ytr))
        total = 0.0
        for s in range(0, len(perm), a.batch):
            bt = perm[s:s + a.batch]
            b = bt.numpy()
            xb = to_tensor(imgs["train"][b], mean, std).to(device)
            if not a.no_augment:
                xb = augment(xb)
            yb = ytr[bt].to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        pv = np.array(CLASSES)[predict_proba(model, imgs["val"], mean, std, device).argmax(1)]
        f1 = f1_score(labels["val"], pv, average="macro")
        # macro-F1 latih pada 2.000 foto latih (tanpa augmentasi) untuk memantau overfitting
        sub = np.random.RandomState(ep).choice(len(ytr), min(2000, len(ytr)), replace=False)
        pt = np.array(CLASSES)[predict_proba(model, imgs["train"][sub], mean, std, device).argmax(1)]
        f1_tr = f1_score(labels["train"][sub], pt, average="macro")
        history.append({"epoch": ep, "loss": total / len(ytr), "train_macro_f1": float(f1_tr),
                        "val_macro_f1": float(f1), "val_acc": float((pv == labels["val"]).mean())})
        print(f"epoch {ep:2d}/{a.epochs} | loss {total/len(ytr):.3f} | latih F1 {f1_tr:.3f} "
              f"| val macro-F1 {f1:.3f}", flush=True)
        if f1 > best_f1:
            best_f1, best_ep = f1, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_time = time.time() - t0
    model.load_state_dict(best_state)

    torch.save({"state_dict": best_state, "classes": CLASSES, "mean": mean, "std": std, "img_size": 128},
               MODELS / "cnn.pt")

    res = {"model": "CNN", "type": "pembanding", "epochs": a.epochs, "augment": not a.no_augment,
           "train_time_s": round(train_time, 2), "n_train": int(len(ytr)), "device": device,
           "best_epoch": best_ep, "history": history,
           "preprocessing": {"resize": "128x128 bilinear", "normalisasi": "mean/std per kanal data latih",
                             "mean": mean, "std": std,
                             "augmentasi": "flip horizontal, geser acak ±8 px, kecerahan ±10%"
                             if not a.no_augment else "tidak ada",
                             "bobot_kelas": [round(float(w), 3) for w in weights]}}
    preds = {}
    for sp in ("train", "val", "test", "d2"):
        if sp not in imgs:
            continue
        # waktu prediksi diukur di CPU, satu per satu dari file foto, sama seperti di aplikasi
        if sp == "test":
            cpu_model = WheelScanCNN(len(CLASSES))
            cpu_model.load_state_dict(best_state)
            paths = sets[sp]["path"].to_numpy()[:200]
            t = time.time()
            for p in paths:
                predict_proba(cpu_model, preprocess(Image.open(p))[None], mean, std, "cpu")
            res["predict_ms_per_image"] = round(1000 * (time.time() - t) / len(paths), 3)
        proba = predict_proba(model, imgs[sp], mean, std, device)
        pred = np.array(CLASSES)[proba.argmax(1)]
        preds[f"{sp}_proba"], preds[f"{sp}_y"] = proba, labels[sp]
        preds[f"{sp}_path"] = sets[sp]["path"].to_numpy()
        if sp == "train":
            res["train"] = {"macro_f1": round(float(f1_score(labels[sp], pred, average="macro")), 4)}
            continue
        res[sp] = evaluate_split(labels[sp], pred, proba)
        if sp == "test":
            save_confusion(labels[sp], pred, "CNN - uji Dataset 1", RESULTS / "cm_cnn_test.png")
        if sp == "d2":
            save_confusion(labels[sp], pred, "CNN - uji Dataset 2", RESULTS / "cm_cnn_d2.png")
        print(f"  {sp:5s} acc {res[sp]['accuracy']:.3f} | macro-F1 {res[sp]['macro_f1']:.3f}")

    (RESULTS / "preds").mkdir(exist_ok=True)
    np.savez_compressed(RESULTS / "preds" / "cnn.npz", **preds)
    (RESULTS / "cnn.json").write_text(json.dumps(res, indent=2))
    print("Selesai. models/cnn.pt dan results/cnn.json tersimpan.")


if __name__ == "__main__":
    main()
