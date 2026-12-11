"""Single-image inference with abstention.

    python inference.py path/to/leaf.jpg [--model strong]

Returns a decision: ACCEPT (with class + calibrated confidence) or ABSTAIN.
"""
import argparse
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from scipy.linalg import solve_triangular

import algorithms as A
import config as C
import preprocessing as P
import training as TR


@dataclass
class Decision:
    accepted: bool
    predicted: str
    confidence: float          # temperature-scaled softmax probability
    fused_score: float
    threshold: float
    energy: float
    mahalanobis: float
    top3: list                 # [(class_name, prob), ...]
    reason: str


class Predictor:
    def __init__(self, model_name="strong", keep_fraction=None):
        self.dev = TR.get_device()
        self.model, self.classes = TR.load_model(model_name, self.dev)
        z = np.load(C.MODEL_DIR / f"abstention_{model_name}.npz")
        self.T = float(z["T"])
        self.mu_w, self.L = z["mu_w"], z["L"]
        self.fmu, self.fsd = z["fmu"], z["fsd"]
        self.val_fusion = z["val_fusion"]
        names = list(z["thr_names"])
        self.default_thr = float(z["thr_vals"][names.index("Fusion(E+M)")])
        self.set_strictness(keep_fraction)
        self.tf = P.eval_transform()

    def set_strictness(self, keep_fraction=None):
        """keep_fraction = share of familiar validation images that must be accepted.
        Higher -> fewer abstentions but more risk. None -> default 0.95."""
        self.thr = (self.default_thr if keep_fraction is None
                    else A.threshold_for_tpr(self.val_fusion, keep_fraction))

    @torch.no_grad()
    def predict(self, image: Image.Image) -> Decision:
        x = self.tf(image.convert("RGB")).unsqueeze(0).to(self.dev)
        logits, feats = TR.forward_with_features(self.model, x)
        lg, ft = logits.cpu().numpy(), feats.cpu().numpy().astype(np.float64)
        energy = float(A.energy_score(lg)[0])
        u = solve_triangular(self.L, ft.T, lower=True).T
        maha = float((-(((u[:, None, :] - self.mu_w[None]) ** 2).sum(-1)).min(1))[0])
        fused = float((energy - self.fmu[0]) / self.fsd[0] + (maha - self.fmu[1]) / self.fsd[1])
        prob = A.softmax(lg, self.T)[0]
        order = np.argsort(-prob)
        top3 = [(self.classes[i], float(prob[i])) for i in order[:3]]
        accepted = fused >= self.thr
        if accepted:
            reason = "Image resembles the training data (logit energy and feature-space distance are normal)."
        else:
            reason = ("Image looks unfamiliar (unusual crop, non-leaf object, or very different "
                      "field conditions) - prediction withheld.")
        return Decision(accepted, top3[0][0], top3[0][1], fused, float(self.thr), energy, maha, top3, reason)


def pretty(cls: str) -> str:
    crop, _, disease = cls.partition("___")
    crop = crop.split("_(")[0].replace(",_", " ").replace("_", " ")
    return f"{crop} - {disease.replace('_', ' ').strip()}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="strong")
    a = ap.parse_args()
    d = Predictor(a.model).predict(Image.open(a.image))
    if d.accepted:
        print(f"ACCEPT  {pretty(d.predicted)}  (confidence {d.confidence:.1%})")
    else:
        print("ABSTAIN  - image looks unfamiliar; no prediction given")
    print(f"fused score {d.fused_score:.2f} vs threshold {d.threshold:.2f}")
