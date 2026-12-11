"""Dataset indexing, leaf-aware splitting, transforms and PyTorch datasets.

`build_index()` scans the downloaded images and writes ONE csv file
(04_Dataset/metadata/index.csv) with a row per image:

    path, source, class_name, crop, known, label, group, split

source : pv (PlantVillage lab) | pd (PlantDoc field) | dtd (textures)
split  : pv_train / pv_val / pv_test        -> known crops, lab images
         pv_novel                           -> held-out crops, lab images
         pd_known / pd_novel                -> field images (known / held-out crop)
         dtd                                -> non-leaf textures
label  : index 0..28 into KNOWN_CLASSES, or -1 when the image is unfamiliar
"""
import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

import config as C

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------
# Class bookkeeping
# ----------------------------------------------------------------------------
def crop_of(class_name: str) -> str:
    return class_name.split("___")[0].split("_(")[0].split(",")[0]


def all_pv_classes():
    return list(C.PV_CLASSES)


def known_classes():
    return [c for c in all_pv_classes() if crop_of(c) not in C.NOVEL_CROPS]


# ----------------------------------------------------------------------------
# Leaf grouping  (images of the SAME physical leaf must not be split apart)
# ----------------------------------------------------------------------------
def leaf_group(file_name: str, class_name: str, leaf_map: dict) -> str:
    ident = file_name.replace("_final_masked", "")
    if "___" in ident:
        ident = ident.split("___")[-1]
    ident = ident.split("copy")[0]
    for ext in (".jpg", ".JPG", ".png", ".PNG"):
        ident = ident.replace(ext, "")
    ident = ident.strip()
    sugg = leaf_map.get(ident.lower())
    if not sugg:
        return f"fallback_{ident}"
    if len(sugg) == 1:
        return sugg[0]
    for s in sugg:
        if class_name in s:
            return s
    return f"fallback_{ident}"


def group_split(groups_of_class: dict, rng, fracs=(0.70, 0.15, 0.15)):
    """Assign whole GROUPS to train/val/test so ~fracs of the images go to each.
    O(n log n) because of the shuffle; groups never straddle two splits."""
    gids = list(groups_of_class)
    rng.shuffle(gids)
    total = sum(len(v) for v in groups_of_class.values())
    out, seen = {}, 0
    for g in gids:
        r = seen / total
        split = "pv_train" if r < fracs[0] else ("pv_val" if r < fracs[0] + fracs[1] else "pv_test")
        for p in groups_of_class[g]:
            out[p] = split
        seen += len(groups_of_class[g])
    return out


# ----------------------------------------------------------------------------
def build_index() -> pd.DataFrame:
    rng = random.Random(C.SEED)
    leaf_map = json.loads((C.DATA / "leaf-map.json").read_text())
    kc = known_classes()
    kidx = {c: i for i, c in enumerate(kc)}
    rows = []

    # ---- PlantVillage -------------------------------------------------------
    for cls in all_pv_classes():
        crop = crop_of(cls)
        files = sorted((C.PV_DIR / cls).glob("*.jpg"))
        if not files:
            continue
        if crop in C.NOVEL_CROPS:
            for f in files:
                rows.append((f, "pv", cls, crop, False, -1, "", "pv_novel"))
            continue
        groups = defaultdict(list)
        for f in files:
            groups[leaf_group(f.name, cls, leaf_map)].append(f)
        assign = group_split(groups, rng)
        for f in files:
            g = leaf_group(f.name, cls, leaf_map)
            rows.append((f, "pv", cls, crop, True, kidx[cls], g, assign[f]))

    # ---- PlantDoc (field photos) ----------------------------------------------
    for f in sorted(C.PD_DIR.glob("*/*/*.jpg")):
        pd_cls = f.parent.name
        if pd_cls not in C.PLANTDOC_TO_PV:
            continue
        pv_cls = C.PLANTDOC_TO_PV[pd_cls]
        crop = crop_of(pv_cls)
        if crop in C.NOVEL_CROPS:
            rows.append((f, "pd", pv_cls, crop, False, -1, "", "pd_novel"))
        else:
            rows.append((f, "pd", pv_cls, crop, True, kidx[pv_cls], "", "pd_known"))

    # ---- DTD textures (not leaves at all) -------------------------------------
    for f in sorted(C.DTD_DIR.glob("*.jpg")):
        rows.append((f, "dtd", "texture", "none", False, -1, "", "dtd"))

    df = pd.DataFrame(rows, columns=["path", "source", "class_name", "crop",
                                     "known", "label", "group", "split"])
    df["path"] = df["path"].map(lambda p: str(Path(p).relative_to(C.ROOT)))
    C.META_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.META_DIR / "index.csv", index=False)
    (C.META_DIR / "known_classes.json").write_text(json.dumps(kc, indent=1))
    return df


def load_index() -> pd.DataFrame:
    return pd.read_csv(C.META_DIR / "index.csv")


def load_known_classes():
    return json.loads((C.META_DIR / "known_classes.json").read_text())


def check_no_leakage(df: pd.DataFrame) -> int:
    """Return the number of leaf groups that appear in more than one split (must be 0)."""
    d = df[df.split.isin(["pv_train", "pv_val", "pv_test"]) & ~df.group.str.startswith("fallback")]
    return int((d.groupby("group")["split"].nunique() > 1).sum())


# ----------------------------------------------------------------------------
# Transforms
# ----------------------------------------------------------------------------
def eval_transform():
    return T.Compose([T.Resize(C.IMG_SIZE), T.CenterCrop(C.IMG_SIZE),
                      T.ToTensor(), T.Normalize(MEAN, STD)])


def train_transform(strong: bool):
    if not strong:                       # BASELINE: light augmentation
        return T.Compose([T.RandomResizedCrop(C.IMG_SIZE, scale=(0.8, 1.0)),
                          T.RandomHorizontalFlip(),
                          T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([                   # PROPOSED: field-like augmentation
        T.RandomResizedCrop(C.IMG_SIZE, scale=(0.35, 1.0), ratio=(0.7, 1.4)),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.RandomRotation(30),
        T.ColorJitter(0.4, 0.4, 0.4, 0.08),
        T.RandomApply([T.GaussianBlur(5, (0.1, 1.5))], p=0.3),
        T.ToTensor(), T.Normalize(MEAN, STD),
        T.RandomErasing(p=0.4, scale=(0.02, 0.25), value="random"),
    ])


class ImageSet(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.paths = [str(C.ROOT / p) for p in df.path]
        self.labels = df.label.astype(int).tolist()
        self.tf = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.labels[i]


if __name__ == "__main__":
    df = build_index()
    print(df.groupby(["source", "split"]).size())
    print("known classes:", len(load_known_classes()))
    print("leaf groups leaking across splits:", check_no_leakage(df))
