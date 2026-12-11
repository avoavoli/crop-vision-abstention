"""Evaluation of the abstention system.

For every trained model (baseline, strong) this script

  1. extracts logits + 1280-d features for every image set (cached),
  2. fits temperature scaling (on pv_val), the Mahalanobis model (on pv_train)
     and the abstention thresholds (95 % of familiar pv_val accepted),
  3. computes all metrics required by the problem statement:
        - accuracy on familiar data           (pv_test)
        - error detection                     (can confidence separate right from wrong?)
        - calibration                         (ECE, Brier, NLL, before/after temperature scaling)
        - performance on unseen farms         (PlantDoc field photos)
        - unfamiliar-image detection          (AUROC, FPR@95TPR, rejection rate)
  4. writes 06_Results/Evaluation_Results.csv, results_summary.json and all graphs.

Usage:  python evaluation.py --models baseline strong
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader

import algorithms as A
import config as C
import preprocessing as P
import training as TR

SETS = ["pv_train", "pv_val", "pv_test", "pv_novel", "pd_known", "pd_novel", "dtd"]
OOD_SETS = {"pv_novel": "Unfamiliar crops (lab)", "pd_novel": "Unfamiliar crops (field)",
            "dtd": "Non-leaf textures"}
METHODS = ["MSP", "MSP+TS", "Energy", "Mahalanobis", "Fusion(E+M)"]

GREEN, LEAF, ORANGE, GREY, RED = "#1B5E20", "#6BA43A", "#E08A1E", "#7A7A7A", "#C62828"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
                     "figure.dpi": 130, "savefig.bbox": "tight"})


# ----------------------------------------------------------------------------
# 1. Feature extraction (cached)
# ----------------------------------------------------------------------------
@torch.no_grad()
def extract_all(name, force=False):
    C.CACHE.mkdir(parents=True, exist_ok=True)
    df = P.load_index()
    model = dev = None
    out = {}
    for s in SETS:
        f = C.CACHE / f"{name}_{s}.npz"
        sub = df[df.split == s].reset_index(drop=True)
        if f.exists() and not force:
            d = np.load(f)
            out[s] = dict(logits=d["logits"], feats=d["feats"], labels=d["labels"], paths=sub.path.values)
            continue
        if model is None:
            dev = TR.get_device()
            model, _ = TR.load_model(name, dev)
        dl = DataLoader(P.ImageSet(sub, P.eval_transform()), batch_size=64,
                        num_workers=C.NUM_WORKERS)
        L, F = [], []
        for x, _ in dl:
            lg, ft = TR.forward_with_features(model, x.to(dev))
            L.append(lg.cpu().numpy())
            F.append(ft.cpu().numpy())
        d = dict(logits=np.concatenate(L), feats=np.concatenate(F), labels=sub.label.values)
        np.savez_compressed(f, **d)
        out[s] = dict(d, paths=sub.path.values)
        print(f"[{name}] extracted {s}: {len(sub)}", flush=True)
    return out


# ----------------------------------------------------------------------------
# 2. Fit abstention components + score every set
# ----------------------------------------------------------------------------
def fit_system(D):
    T = A.fit_temperature(D["pv_val"]["logits"], D["pv_val"]["labels"])
    maha = A.MahalanobisScorer(shrinkage=0.1).fit(D["pv_train"]["feats"], D["pv_train"]["labels"],
                                                  int(D["pv_train"]["labels"].max()) + 1)
    val = D["pv_val"]
    fuse = A.ZFuse().fit(A.energy_score(val["logits"]), maha.score(val["feats"]))
    return dict(T=T, maha=maha, fuse=fuse)


def all_scores(sys_, d):
    lg, ft, T = d["logits"], d["feats"], sys_["T"]
    e, m = A.energy_score(lg), sys_["maha"].score(ft)
    return {"MSP": A.msp_score(lg), "MSP+TS": A.msp_score(lg, T), "Energy": e,
            "Mahalanobis": m, "Fusion(E+M)": sys_["fuse"](e, m)}


# ----------------------------------------------------------------------------
# 3. Metrics
# ----------------------------------------------------------------------------
def analyse(name, D):
    sys_ = fit_system(D)
    S = {s: all_scores(sys_, D[s]) for s in SETS}
    pred = {s: D[s]["logits"].argmax(1) for s in SETS}
    correct = {s: pred[s] == D[s]["labels"] for s in ("pv_val", "pv_test", "pd_known")}
    thr = {m: A.threshold_for_tpr(S["pv_val"][m], C.TARGET_TPR) for m in METHODS}
    rows = []                      # (model, method, dataset, metric, value)

    def add(method, dataset, metric, value):
        rows.append((name, method, dataset, metric, float(value)))

    T = sys_["T"]
    add("-", "pv_val", "temperature_T", T)
    # ---- accuracy + calibration -------------------------------------------------
    for s in ("pv_test", "pd_known"):
        y, p, lg = D[s]["labels"], pred[s], D[s]["logits"]
        add("-", s, "accuracy", (p == y).mean())
        add("-", s, "macro_f1", f1_score(y, p, average="macro"))
        for tag, t in (("raw", 1.0), ("TS", T)):
            conf = A.softmax(lg, t).max(1)
            add(f"softmax({tag})", s, "ECE", A.expected_calibration_error(conf, correct[s]))
            add(f"softmax({tag})", s, "NLL", A.nll(lg, y, t))
            add(f"softmax({tag})", s, "Brier", A.brier_score(lg, y, t))
            add(f"softmax({tag})", s, "mean_confidence", conf.mean())
    # crop-level accuracy: is at least the CROP right (ignoring the disease)?
    crops = np.array([c.split("___")[0] for c in P.load_known_classes()])
    for s_ in ("pv_test", "pd_known"):
        add("-", s_, "crop_accuracy", (crops[pred[s_]] == crops[D[s_]["labels"]]).mean())
    # ---- error detection + selective prediction ----------------------------------
    for s in ("pv_test", "pd_known"):
        ok = correct[s]
        for m in METHODS:
            sc = S[s][m]
            if 0 < ok.sum() < len(ok):
                add(m, s, "error_detection_AUROC", A.auroc(sc[ok], sc[~ok]))
            cov, risk, aurc = A.risk_coverage_curve(sc, ok)
            add(m, s, "AURC", aurc)
            for c in (0.5, 0.8, 0.9):
                add(m, s, f"acc@coverage{int(c * 100)}", A.selective_accuracy_at_coverage(sc, ok, c))
            acc = sc >= thr[m]
            add(m, s, "coverage@tau", acc.mean())
            add(m, s, "selective_accuracy@tau", ok[acc].mean() if acc.any() else np.nan)
    # ---- unfamiliar-image detection ----------------------------------------------
    for o in OOD_SETS:
        for m in METHODS:
            kn, od = S["pv_test"][m], S[o][m]
            add(m, o, "AUROC_vs_pv_test", A.auroc(kn, od))
            add(m, o, "FPR@95TPR", A.fpr_at_tpr(kn, od, C.TARGET_TPR))
            add(m, o, "rejection_rate@tau", (od < thr[m]).mean())
    for m in METHODS:               # domain-matched test: field photos of familiar vs unfamiliar crops
        add(m, "pd_novel", "AUROC_vs_pd_known", A.auroc(S["pd_known"][m], S["pd_novel"][m]))
        add(m, "pd_novel", "FPR@95TPR_vs_pd_known", A.fpr_at_tpr(S["pd_known"][m], S["pd_novel"][m], C.TARGET_TPR))
    for m in METHODS:               # false-reject rate on familiar data
        add(m, "pv_test", "rejection_rate@tau", (S["pv_test"][m] < thr[m]).mean())
        add(m, "pd_known", "rejection_rate@tau", (S["pd_known"][m] < thr[m]).mean())
    # ---- mixed field stream: pd_known + pd_novel + dtd ------------------------------
    for m in METHODS:
        sc = np.concatenate([S["pd_known"][m], S["pd_novel"][m], S["dtd"][m]])
        good = np.concatenate([correct["pd_known"], np.zeros(len(S["pd_novel"][m]) + len(S["dtd"][m]), bool)])
        cov, risk, aurc = A.risk_coverage_curve(sc, good)
        add(m, "mixed_stream", "AURC", aurc)
        acc = sc >= thr[m]
        add(m, "mixed_stream", "coverage@tau", acc.mean())
        add(m, "mixed_stream", "accepted_error_rate@tau", 1 - good[acc].mean() if acc.any() else np.nan)
        add(m, "mixed_stream", "baseline_error_rate_no_abstain", 1 - good.mean())
    R = pd.DataFrame(rows, columns=["model", "method", "dataset", "metric", "value"])
    return dict(sys=sys_, S=S, pred=pred, correct=correct, thr=thr, table=R)


# ----------------------------------------------------------------------------
# 4. Plots
# ----------------------------------------------------------------------------
def savefig(fig, name):
    C.GRAPHS.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.GRAPHS / name)
    plt.close(fig)


def plot_reliability(name, D, res):
    T = res["sys"]["T"]
    fig, axs = plt.subplots(2, 2, figsize=(8, 7.6), constrained_layout=True)
    for r, s in enumerate(("pv_test", "pd_known")):
        for c, (tag, t) in enumerate((("before TS", 1.0), (f"after TS (T={T:.2f})", T))):
            ax = axs[r, c]
            conf = A.softmax(D[s]["logits"], t).max(1)
            cen, acc, mc, cnt = A.reliability_bins(conf, res["correct"][s])
            ok = cnt > 0
            ax.bar(cen[ok], acc[ok], width=1 / 15, color=LEAF, edgecolor=GREEN, label="accuracy")
            ax.plot([0, 1], [0, 1], "--", color=GREY, label="perfect")
            ece = A.expected_calibration_error(conf, res["correct"][s])
            ax.set_title(f"{'Lab test' if s == 'pv_test' else 'Field (PlantDoc)'} - {tag}\nECE = {ece:.3f}",
                         fontsize=10)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
    axs[0, 0].legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Reliability diagrams - model '{name}'", fontweight="bold")
    savefig(fig, f"reliability_{name}.png")


def plot_risk_coverage(name, res):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    cols = dict(zip(METHODS, [GREY, "#8C6D31", ORANGE, "#3B7EA1", GREEN]))
    for m in METHODS:
        cov, risk, aurc = A.risk_coverage_curve(res["S"]["pd_known"][m], res["correct"]["pd_known"])
        axs[0].plot(cov, risk * 100, color=cols[m], lw=2 if m == "Fusion(E+M)" else 1.4,
                    label=f"{m} (AURC {aurc:.3f})")
    axs[0].set(xlabel="coverage (fraction answered)", ylabel="error rate on answered (%)",
               title="Unseen-field images (PlantDoc, familiar classes)")
    axs[0].legend(fontsize=8)
    D = res["_D"]
    for m in METHODS:
        sc = np.concatenate([res["S"][s][m] for s in ("pd_known", "pd_novel", "dtd")])
        good = np.concatenate([res["correct"]["pd_known"],
                               np.zeros(len(res["S"]["pd_novel"][m]) + len(res["S"]["dtd"][m]), bool)])
        cov, risk, aurc = A.risk_coverage_curve(sc, good)
        axs[1].plot(cov, risk * 100, color=cols[m], lw=2 if m == "Fusion(E+M)" else 1.4,
                    label=f"{m} (AURC {aurc:.3f})")
    axs[1].set(xlabel="coverage", ylabel="error rate on answered (%)",
               title="Mixed field stream (familiar + unfamiliar + non-leaf)")
    axs[1].legend(fontsize=8)
    fig.suptitle(f"Risk-coverage curves - model '{name}' (lower is better)", fontweight="bold")
    savefig(fig, f"risk_coverage_{name}.png")


def plot_score_hist(name, res):
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    groups = [("pv_test", "Familiar lab (test)", GREEN), ("pd_known", "Familiar class, field", LEAF),
              ("pv_novel", "Unfamiliar crop (lab)", ORANGE), ("pd_novel", "Unfamiliar crop (field)", RED),
              ("dtd", "Non-leaf texture", GREY)]
    for ax, m in zip(axs, ["MSP", "Energy", "Fusion(E+M)"]):
        allv = np.concatenate([res["S"][g][m] for g, _, _ in groups])
        lo, hi = np.percentile(allv, [0.5, 99.5])
        bins = np.linspace(lo, hi, 50)
        for g, lab, col in groups:
            ax.hist(np.clip(res["S"][g][m], lo, hi), bins=bins, alpha=.55, color=col, label=lab, density=True)
        ax.axvline(res["thr"][m], color="k", ls="--", lw=1.2)
        ax.set_title(f"{m}  (dashed = abstention threshold)", fontsize=10)
        ax.set_xlabel("score (higher = more familiar)"); ax.set_yticks([])
    axs[0].legend(fontsize=7)
    fig.suptitle(f"Score distributions - model '{name}'", fontweight="bold")
    savefig(fig, f"score_hist_{name}.png")


def plot_ood_bars(res_by_model):
    rows = []
    for name, res in res_by_model.items():
        t = res["table"]
        for o, lab in OOD_SETS.items():
            for m in METHODS:
                v = t[(t.method == m) & (t.dataset == o) & (t.metric == "AUROC_vs_pv_test")].value.iloc[0]
                rows.append((name, lab, m, v))
    df = pd.DataFrame(rows, columns=["model", "set", "method", "auroc"])
    fig, axs = plt.subplots(1, len(res_by_model), figsize=(6.2 * len(res_by_model), 4), sharey=True, squeeze=False)
    for ax, (name, g) in zip(axs[0], df.groupby("model", sort=False)):
        pv = g.pivot(index="set", columns="method", values="auroc")[METHODS]
        pv.loc[list(OOD_SETS.values())].plot.bar(ax=ax, color=[GREY, "#8C6D31", ORANGE, "#3B7EA1", GREEN],
                                                 width=.8, edgecolor="white")
        ax.set_title(f"model '{name}'"); ax.set_ylim(0.4, 1.02); ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=15); ax.legend(fontsize=7, loc="lower right")
    axs[0, 0].set_ylabel("AUROC (1.0 = perfect rejection)")
    fig.suptitle("Detecting unfamiliar images", fontweight="bold")
    savefig(fig, "ood_auroc.png")


def plot_domain_gap(res_by_model):
    fig, ax = plt.subplots(figsize=(5.6, 4))
    names = list(res_by_model)
    x = np.arange(len(names))
    for i, (s, lab, col) in enumerate((("pv_test", "Lab test (familiar farm)", GREEN),
                                       ("pd_known", "Field photos (unseen farms)", ORANGE))):
        v = [res_by_model[n]["table"].query("dataset==@s and metric=='accuracy'").value.iloc[0] * 100 for n in names]
        b = ax.bar(x + (i - .5) * .36, v, .36, color=col, label=lab)
        for r in b:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 1, f"{r.get_height():.1f}", ha="center", fontsize=9)
    ax.set_xticks(x, [f"model '{n}'" for n in names]); ax.set_ylim(0, 110)
    ax.set_ylabel("top-1 accuracy (%)"); ax.legend(fontsize=8)
    ax.set_title("Accuracy drop from lab to unseen field images", fontsize=11, fontweight="bold")
    savefig(fig, "domain_gap.png")


def plot_confusion(name, D, res, classes):
    y, p = D["pv_test"]["labels"], res["pred"]["pv_test"]
    cm = confusion_matrix(y, p, labels=range(len(classes)))
    cm = cm / cm.sum(1, keepdims=True).clip(1)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Greens", vmin=0, vmax=1)
    short = [c.replace("___", " - ").replace("_(", " (")[:26] for c in classes]
    ax.set_xticks(range(len(classes)), short, rotation=90, fontsize=6)
    ax.set_yticks(range(len(classes)), short, fontsize=6)
    ax.grid(False); ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"Confusion matrix on lab test set - model '{name}'", fontsize=10, fontweight="bold")
    fig.colorbar(im, fraction=.04)
    savefig(fig, f"confusion_{name}.png")


def plot_training(names):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for n, col in zip(names, [GREY, GREEN]):
        f = C.RESULTS / f"training_log_{n}.csv"
        if f.exists():
            t = pd.read_csv(f)
            axs[0].plot(t.epoch, t.train_loss, "-o", color=col, label=n)
            axs[1].plot(t.epoch, t.val_acc * 100, "-o", color=col, label=n)
    axs[0].set(xlabel="epoch", ylabel="training loss", title="Training loss")
    axs[1].set(xlabel="epoch", ylabel="validation accuracy (%)", title="Validation accuracy")
    axs[0].legend()
    savefig(fig, "training_curves.png")


def plot_samples(name, D, res, classes):
    """Annotated sample outputs for the poster/manual: accepted, abstained, failure."""
    from PIL import Image
    m = "Fusion(E+M)"
    thr = res["thr"][m]
    T = res["sys"]["T"]

    def card(split, i, title_color):
        d = D[split]
        im = Image.open(C.ROOT / d["paths"][i]).convert("RGB")
        pr = A.softmax(d["logits"][i:i + 1], T)[0]
        k = int(pr.argmax())
        accepted = res["S"][split][m][i] >= thr
        return im, classes[k], pr[k], accepted

    picks = []
    rng = np.random.default_rng(C.SEED)
    kn = np.where(res["correct"]["pd_known"] & (res["S"]["pd_known"][m] >= thr))[0]
    ab = np.where(res["S"]["pd_novel"][m] < thr)[0]
    fl = np.where(~res["correct"]["pd_known"] & (res["S"]["pd_known"][m] >= thr))[0]
    dt = np.where(res["S"]["dtd"][m] < thr)[0]
    spec = [("pd_known", kn, "ACCEPTED - correct", GREEN), ("pd_novel", ab, "ABSTAINED - unfamiliar crop", ORANGE),
            ("dtd", dt, "ABSTAINED - not a leaf", ORANGE), ("pd_known", fl, "FAILURE - confident but wrong", RED)]
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.6), constrained_layout=True)
    meta = []
    for ax, (split, pool, label, col) in zip(axs, spec):
        if len(pool) == 0:
            ax.axis("off"); continue
        i = int(rng.choice(pool))
        im, cls, conf, acc = card(split, i, col)
        w_, h_ = im.size; sq = min(w_, h_)
        ax.imshow(im.crop(((w_ - sq) // 2, (h_ - sq) // 2, (w_ + sq) // 2, (h_ + sq) // 2))); ax.axis("off")
        true = D[split]["paths"][i].split("/")[-2]
        txt = (f"{label}\npredicted: {cls.split('___')[0][:12]} {cls.split('___')[-1][:18]}\n"
               f"calibrated conf {conf:.2f}")
        ax.set_title(txt, fontsize=9, color=col, linespacing=1.3)
        meta.append(dict(kind=label, split=split, path=D[split]["paths"][i], predicted=cls, conf=float(conf)))
        Image.open(C.ROOT / D[split]["paths"][i]).convert("RGB").save(C.GRAPHS / f"sample_{len(meta)}_{label.split()[0].lower()}.jpg")
    fig.suptitle(f"Representative outputs (Fusion E+M, model '{name}')", fontweight="bold")
    savefig(fig, f"sample_outputs_{name}.png")
    (C.GRAPHS / f"sample_outputs_{name}.json").write_text(json.dumps(meta, indent=1))


def per_class_plantdoc(name, D, res, classes):
    y, p = D["pd_known"]["labels"], res["pred"]["pd_known"]
    rows = []
    for k, c in enumerate(classes):
        m = y == k
        if m.any():
            rows.append((c, int(m.sum()), float((p[m] == k).mean())))
    df = pd.DataFrame(rows, columns=["class", "n_images", "accuracy"]).sort_values("accuracy")
    df.to_csv(C.RESULTS / f"plantdoc_per_class_{name}.csv", index=False)


# ----------------------------------------------------------------------------
def save_deployment(name, res):
    """Store everything the demo app needs (temperature, Mahalanobis, thresholds)."""
    s = res["sys"]
    np.savez(C.MODEL_DIR / f"abstention_{name}.npz", T=s["T"], mu_w=s["maha"].mu_w, L=s["maha"].L,
             fmu=np.array(s["fuse"].mu), fsd=np.array(s["fuse"].sd),
             thr_names=np.array(METHODS), thr_vals=np.array([res["thr"][m] for m in METHODS]),
             val_fusion=res["S"]["pv_val"]["Fusion(E+M)"])


def main(models):
    classes = P.load_known_classes()
    all_res, tables = {}, []
    for name in models:
        print(f"=== {name} ===", flush=True)
        D = extract_all(name)
        D["_classes"] = classes
        res = analyse(name, D)
        res["_D"] = D
        all_res[name] = res
        tables.append(res["table"])
        plot_reliability(name, D, res)
        plot_risk_coverage(name, res)
        plot_score_hist(name, res)
        plot_confusion(name, D, res, classes)
        plot_samples(name, D, res, classes)
        per_class_plantdoc(name, D, res, classes)
        save_deployment(name, res)
    plot_ood_bars(all_res)
    plot_domain_gap(all_res)
    plot_training(models)
    full = pd.concat(tables, ignore_index=True)
    full.to_csv(C.RESULTS / "Evaluation_Results.csv", index=False)
    print(full.query("metric in ['accuracy','ECE','AUROC_vs_pv_test'] and method in ['-','softmax(raw)','softmax(TS)','Fusion(E+M)','MSP']")
          .to_string(index=False))
    return all_res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["baseline", "strong"])
    main(ap.parse_args().models)
