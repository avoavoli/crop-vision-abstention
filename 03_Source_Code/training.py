"""Fine-tune an ImageNet-pretrained EfficientNet-B0 on the 29 known classes.

Two variants are trained so that they can be compared:

    baseline : light augmentation  (random crop 80-100 %, horizontal flip)
    strong   : field-like augmentation (big crops, rotation, colour jitter,
               blur, random erasing) - tries to mimic messy real-farm photos.

Usage:  python training.py --name baseline
        python training.py --name strong --strong
"""
import argparse
import random
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config as C
import preprocessing as P


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed=C.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_model(n_classes, pretrained=True):
    return timm.create_model(C.BACKBONE, pretrained=pretrained, num_classes=n_classes)


def load_model(name, device=None):
    """Load a trained checkpoint from 05_Model/<name>.pt"""
    ck = torch.load(C.MODEL_DIR / f"{name}.pt", map_location="cpu")
    m = make_model(len(ck["classes"]), pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.to(device or get_device()).eval(), ck["classes"]


@torch.no_grad()
def forward_with_features(model, x):
    """Return (logits, 1280-d pooled features) in one pass."""
    feats = model.forward_head(model.forward_features(x), pre_logits=True)
    return model.get_classifier()(feats), feats


@torch.no_grad()
def evaluate_accuracy(model, loader, device):
    model.eval()
    correct = n = 0
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        correct += (pred == y).sum().item()
        n += len(y)
    return correct / n


def train(name, strong, epochs=C.EPOCHS):
    seed_everything()
    dev = get_device()
    df = P.load_index()
    classes = P.load_known_classes()
    tr = df[df.split == "pv_train"]
    va = df[df.split == "pv_val"]
    print(f"[{name}] device={dev}  train={len(tr)}  val={len(va)}  classes={len(classes)}")

    mk = lambda d, tf, shuf: DataLoader(P.ImageSet(d, tf), batch_size=C.BATCH_SIZE,
                                        shuffle=shuf, num_workers=C.NUM_WORKERS,
                                        persistent_workers=C.NUM_WORKERS > 0)
    tl = mk(tr, P.train_transform(strong), True)
    vl = mk(va, P.eval_transform(), False)

    model = make_model(len(classes)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=C.LR, epochs=epochs,
                                                steps_per_epoch=len(tl))
    lossf = nn.CrossEntropyLoss()
    log, best = [], 0.0
    C.MODEL_DIR.mkdir(exist_ok=True)
    for ep in range(1, epochs + 1):
        model.train()
        t0, run, seen = time.time(), 0.0, 0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = lossf(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item() * len(y)
            seen += len(y)
        acc = evaluate_accuracy(model, vl, dev)
        log.append(dict(epoch=ep, train_loss=run / seen, val_acc=acc, seconds=time.time() - t0))
        print(f"[{name}] epoch {ep}/{epochs}  loss {run / seen:.4f}  val_acc {acc:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        if acc >= best:
            best = acc
            torch.save({"state_dict": model.state_dict(), "classes": classes,
                        "backbone": C.BACKBONE, "strong_aug": strong, "val_acc": acc},
                       C.MODEL_DIR / f"{name}.pt")
    C.RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(log).to_csv(C.RESULTS / f"training_log_{name}.csv", index=False)
    print(f"[{name}] best val acc {best:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--strong", action="store_true")
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    a = ap.parse_args()
    train(a.name, a.strong, a.epochs)
