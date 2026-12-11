"""Download a balanced SAMPLE of the three public datasets used in the project.

The complete datasets are several GB, so this script fetches only what the
experiment needs:

* PlantVillage  - read individual files out of the remote 2.2 GB zip using
                  HTTP range requests (no need to download the whole archive).
* PlantDoc      - all test images + a small sample of the train images.
* DTD textures  - random non-leaf images, used as "obviously unfamiliar" input.

Usage:   python download_data.py            (downloads everything)
         python download_data.py --only pv  (pv | plantdoc | dtd)
"""
import argparse
import io
import json
import random
import struct
import urllib.parse
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image
from remotezip import RemoteZip

import config as C

PV_ZIP = "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/data.zip"
PV_LEAFMAP = ("https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/"
              "leaf_grouping/leaf-map.json")
PD_RAW = "https://raw.githubusercontent.com/pratikkayal/PlantDoc-Dataset/master/"
PD_TREE = "https://api.github.com/repos/pratikkayal/PlantDoc-Dataset/git/trees/master?recursive=1"
DTD_REPO = "cansa/Describable-Textures-Dataset-DTD"
DTD_RAW = f"https://huggingface.co/datasets/{DTD_REPO}/resolve/main/"
THREADS = 24


def save_resized(raw: bytes, dest: Path) -> bool:
    """Decode image bytes, shrink the short side to STORE_SIZE, save as JPEG."""
    try:
        im = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return False
    w, h = im.size
    s = C.STORE_SIZE / min(w, h)
    if s < 1:
        im = im.resize((round(w * s), round(h * s)), Image.BILINEAR)
    dest.parent.mkdir(parents=True, exist_ok=True)
    im.save(dest, "JPEG", quality=92)
    return True


def http_get(url, headers=None, tries=4):
    for t in range(tries):
        try:
            r = requests.get(url, headers=headers, timeout=60)
            if r.status_code in (200, 206):
                return r.content
        except requests.RequestException:
            pass
    return None


def run_pool(fn, items, label):
    ok = 0
    with ThreadPoolExecutor(THREADS) as ex:
        for i, res in enumerate(ex.map(fn, items), 1):
            ok += bool(res)
            if i % 250 == 0 or i == len(items):
                print(f"  [{label}] {i}/{len(items)} done ({ok} ok)", flush=True)
    return ok


# ----------------------------------------------------------------------------
def download_plantvillage():
    rng = random.Random(C.SEED)
    C.PV_DIR.mkdir(parents=True, exist_ok=True)
    (C.DATA).mkdir(parents=True, exist_ok=True)
    leaf = C.DATA / "leaf-map.json"
    if not leaf.exists():
        leaf.write_bytes(http_get(PV_LEAFMAP))
    print("Reading remote zip directory (about 40 s)...", flush=True)
    with RemoteZip(PV_ZIP) as z:
        infos = [i for i in z.infolist()
                 if i.filename.startswith("raw/color/") and not i.is_dir()]
    by_class = {}
    for i in infos:
        by_class.setdefault(i.filename.split("/")[2], []).append(i)
    chosen = []
    for cls, lst in sorted(by_class.items()):
        crop = cls.split("___")[0].split("_(")[0].split(",")[0]
        cap = C.PV_PER_NOVEL_CLASS if crop in C.NOVEL_CROPS else C.PV_PER_KNOWN_CLASS
        lst = sorted(lst, key=lambda i: i.filename)
        rng.shuffle(lst)
        chosen += lst[:cap]
    print(f"PlantVillage: {len(by_class)} classes, fetching {len(chosen)} images", flush=True)

    def fetch(info):
        dest = C.PV_DIR / "/".join(info.filename.split("/")[2:])
        dest = dest.with_suffix(".jpg")
        if dest.exists():
            return True
        start = info.header_offset
        span = 30 + len(info.filename.encode()) + 400 + info.compress_size
        blob = http_get(PV_ZIP, {"Range": f"bytes={start}-{start + span}"})
        if blob is None:
            return False
        n, m = struct.unpack("<HH", blob[26:30])
        data = blob[30 + n + m: 30 + n + m + info.compress_size]
        raw = zlib.decompress(data, -15) if info.compress_type == 8 else data
        return save_resized(raw, dest)

    run_pool(fetch, chosen, "PlantVillage")


# ----------------------------------------------------------------------------
def download_plantdoc():
    rng = random.Random(C.SEED)
    listing = C.META_DIR / "plantdoc_files.txt"   # file list of the GitHub repo (fixed snapshot)
    if listing.exists():
        files = listing.read_text().splitlines()
    else:                                         # fall back to the GitHub API
        tree = json.loads(http_get(PD_TREE, {"Accept": "application/vnd.github+json"}) or b"{}")
        files = [t["path"] for t in tree.get("tree", [])
                 if t["type"] == "blob" and t["path"].lower().endswith((".jpg", ".jpeg", ".png"))]
    if not files:
        raise SystemExit("Could not obtain the PlantDoc file list (GitHub API rate limit?).")
    test = [f for f in files if f.startswith("test/")]
    train_by_cls = {}
    for f in (f for f in files if f.startswith("train/")):
        train_by_cls.setdefault(f.split("/")[1], []).append(f)
    chosen = list(test)
    for cls, lst in sorted(train_by_cls.items()):
        lst = sorted(lst)
        rng.shuffle(lst)
        chosen += lst[:C.PD_TRAIN_PER_CLASS]
    print(f"PlantDoc: fetching {len(chosen)} images", flush=True)

    def fetch(path):
        dest = (C.PD_DIR / path).with_suffix(".jpg")
        if dest.exists():
            return True
        raw = http_get(PD_RAW + urllib.parse.quote(path))
        return bool(raw) and save_resized(raw, dest)

    run_pool(fetch, chosen, "PlantDoc")


# ----------------------------------------------------------------------------
def download_dtd():
    rng = random.Random(C.SEED)
    from huggingface_hub import HfApi
    files = [f.path for f in HfApi().list_repo_tree(DTD_REPO, repo_type="dataset",
                                                    path_in_repo="images", recursive=True)
             if f.path.lower().endswith(".jpg")]
    files.sort()
    rng.shuffle(files)
    chosen = files[:C.DTD_N_IMAGES]
    print(f"DTD: fetching {len(chosen)} texture images", flush=True)

    def fetch(path):
        dest = C.DTD_DIR / Path(path).name
        if dest.exists():
            return True
        raw = http_get(DTD_RAW + urllib.parse.quote(path))
        return bool(raw) and save_resized(raw, dest)

    run_pool(fetch, chosen, "DTD")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["pv", "plantdoc", "dtd"])
    a = ap.parse_args()
    if a.only in (None, "plantdoc"):
        download_plantdoc()
    if a.only in (None, "dtd"):
        download_dtd()
    if a.only in (None, "pv"):
        download_plantvillage()
    print("Download complete.")
