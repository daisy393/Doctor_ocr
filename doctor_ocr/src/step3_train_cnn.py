# letters_knn_persist.py
# Train ONCE, reuse FOREVER — NO TensorFlow. Uses OpenCV + NumPy (k-NN on HOG).
# - Works with lowercase/uppercase class folders (a..z or A..Z)
# - Persisted model: artifacts/letters_knn_model.npz
# - Inference never retrains; it only loads the saved model
#
# Install:
#   pip install opencv-python numpy
#
# Typical layout (one of):
#   C:\data\letters\a\*.png ... z\*.png
#   C:\data\train\a\*.png  (+ optional C:\data\val\a\*.png)
#
# Usage:
#   # 1) Build the model once from your dataset root (folder that directly contains class folders):
#   python letters_knn_persist.py build --data_root "C:\\Users\\Admin\\Desktop\\doctor_ocr\\data\\letters"
#
#   # 2) Single-character inference (reuses saved model):
#   python letters_knn_persist.py infer_char --img_path "C:\\Users\\Admin\\Desktop\\doctor_ocr\\data\\image13.png"
#
#   # 3) Whole-word inference (simple segmentation):
#   python letters_knn_persist.py infer_word --img_path "C:\\Users\\Admin\\Desktop\\doctor_ocr\\data\\word.png"

import os, json, argparse, pathlib, random
from typing import List, Tuple, Optional
import numpy as np
import cv2

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

IMG_SIZE = 32
OUT_DIR = "artifacts"
MODEL_PATH = os.path.join(OUT_DIR, "letters_knn_model.npz")
os.makedirs(OUT_DIR, exist_ok=True)

# HOG params for 32x32
HOG_WIN  = (IMG_SIZE, IMG_SIZE)
HOG_BLK  = (16, 16)
HOG_STR  = (8, 8)
HOG_CELL = (8, 8)
HOG_NB   = 9
_HOG = cv2.HOGDescriptor(HOG_WIN, HOG_BLK, HOG_STR, HOG_CELL, HOG_NB)

# ----------------------- utilities -----------------------

def ensure_gray32(img: np.ndarray) -> np.ndarray:
    if img is None:
        raise FileNotFoundError("Image not found or unreadable.")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def compute_hog(images: List[np.ndarray]) -> np.ndarray:
    feats = []
    for im in images:
        feats.append(_HOG.compute(ensure_gray32(im)).ravel())
    return np.asarray(feats, dtype=np.float32)


def fit_standardizer(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma[sigma < 1e-8] = 1e-8
    return mu, sigma


def apply_standardizer(X: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return (X - mu) / sigma

# ----------------------- dataset loading -----------------------

def _is_image_file(p: pathlib.Path) -> bool:
    return p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _has_class_dirs(root: pathlib.Path) -> bool:
    return any(d.is_dir() and any(_is_image_file(f) for f in d.rglob('*')) for d in root.iterdir() if d.is_dir())


def resolve_data_root(user_path: str) -> Tuple[pathlib.Path, Optional[pathlib.Path]]:
    """Return (train_root, val_root) where each directly contains class folders.
    Accepts:\n- root with class dirs (e.g., .../letters)\n- root/train (+ optional root/val)\n- path to a class folder (e.g., .../letters/a) → lift to parent
    """
    p = pathlib.Path(user_path).resolve()
    if not p.exists():
        raise SystemExit(f"Data path not found: {p}")

    if p.is_dir() and p.name.lower() in [chr(c) for c in range(ord('a'), ord('z')+1)] and p.parent.exists():
        cand = p.parent
        if _has_class_dirs(cand):
            return cand, None

    if (p / "train").exists() and _has_class_dirs(p / "train"):
        val_root = (p / "val") if (p / "val").exists() and _has_class_dirs(p / "val") else None
        return (p / "train"), val_root

    if p.is_dir() and _has_class_dirs(p):
        return p, None

    if p.parent.exists() and _has_class_dirs(p.parent):
        return p.parent, None

    raise SystemExit("Could not locate class folders. Expected e.g. '\\letters\\a\\*.png' (and b..z).")


def list_class_dirs(root: pathlib.Path) -> List[pathlib.Path]:
    dirs = [d for d in root.iterdir() if d.is_dir() and any(_is_image_file(f) for f in d.rglob('*'))]
    return sorted(dirs, key=lambda x: x.name.lower())


def load_split(train_root: pathlib.Path, val_root: Optional[pathlib.Path], val_split=0.12):
    class_dirs = list_class_dirs(train_root)
    if not class_dirs:
        raise SystemExit(f"No class folders with images under: {train_root}")
    class_names = [d.name for d in class_dirs]
    name_to_idx = {n: i for i, n in enumerate(class_names)}

    def read_dir(droot: pathlib.Path):
        X, y = [], []
        for d in list_class_dirs(droot):
            lab = name_to_idx.get(d.name)
            if lab is None:
                continue
            for f in d.rglob('*'):
                if f.is_file() and _is_image_file(f):
                    img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        continue
                    X.append(ensure_gray32(img))
                    y.append(lab)
        return np.array(X), np.array(y, dtype=np.int32)

    Xtr, ytr = read_dir(train_root)
    if val_root is not None:
        Xva, yva = read_dir(val_root)
    else:
        n = len(Xtr)
        if n < 2:
            raise SystemExit("Not enough images to split; please add more samples per class.")
        idx = np.arange(n)
        np.random.shuffle(idx)
        cut = max(1, int(n * (1.0 - val_split)))
        tr, va = idx[:cut], idx[cut:]
        Xva, yva = Xtr[va], ytr[va]
        Xtr, ytr = Xtr[tr], ytr[tr]

    return class_names, Xtr, ytr, Xva, yva

# ----------------------- k-NN core -----------------------

def knn_predict_batch(Xq: np.ndarray, Xdb: np.ndarray, ydb: np.ndarray, k: int = 3) -> np.ndarray:
    # ||x - y||^2 = ||x||^2 + ||y||^2 - 2x·y
    x2 = (Xq**2).sum(axis=1, keepdims=True)
    y2 = (Xdb**2).sum(axis=1)[None, :]
    xy = Xq @ Xdb.T
    d2 = x2 + y2 - 2*xy
    nn_idx = np.argpartition(d2, k, axis=1)[:, :k]
    votes = ydb[nn_idx]
    preds = np.apply_along_axis(lambda arr: np.bincount(arr, minlength=int(ydb.max())+1).argmax(), 1, votes)
    return preds

# ----------------------- model I/O -----------------------

def save_model(model_path: str, class_names: List[str], Xtr_h: np.ndarray, ytr: np.ndarray, mu: np.ndarray, sigma: np.ndarray):
    np.savez_compressed(
        model_path,
        class_names=np.array(class_names),
        X=Xtr_h,
        y=ytr,
        mu=mu,
        sigma=sigma,
        IMG_SIZE=np.array([IMG_SIZE], dtype=np.int32),
        HOG_BLK=np.array(HOG_BLK),
        HOG_STR=np.array(HOG_STR),
        HOG_CELL=np.array(HOG_CELL),
        HOG_NB=np.array([HOG_NB], dtype=np.int32),
    )
    with open(os.path.join(OUT_DIR, "class_names.json"), "w") as f:
        json.dump(class_names, f)


def load_model(model_path: str):
    if not os.path.exists(model_path):
        raise SystemExit(f"Model not found: {model_path}. Run 'build' first.")
    data = np.load(model_path, allow_pickle=True)
    class_names = list(data['class_names'])
    X = data['X']
    y = data['y']
    mu = data['mu']
    sigma = data['sigma']
    return class_names, X, y, mu, sigma

# ----------------------- public API -----------------------

def build_model(data_root: str, k: int = 3):
    train_root, val_root = resolve_data_root(data_root)
    class_names, Xtr, ytr, Xva, yva = load_split(train_root, val_root)

    Xtr_h = compute_hog(Xtr)
    Xva_h = compute_hog(Xva)
    mu, sigma = fit_standardizer(Xtr_h)
    Xtr_h = apply_standardizer(Xtr_h, mu, sigma)
    Xva_h = apply_standardizer(Xva_h, mu, sigma)

    preds = knn_predict_batch(Xva_h, Xtr_h, ytr, k)
    acc = (preds == yva).mean()

    save_model(MODEL_PATH, class_names, Xtr_h, ytr, mu, sigma)

    print(f"Model saved → {MODEL_PATH}")
    print(f"Validation accuracy (k={k}): {acc:.4f} on {len(yva)} samples")
    print("Classes:", class_names)


def predict_char(img_path: str, k: int = 3) -> str:
    class_names, Xdb, ydb, mu, sigma = load_model(MODEL_PATH)
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    feat = apply_standardizer(compute_hog([img]), mu, sigma)
    pred = int(knn_predict_batch(feat, Xdb, ydb, k)[0])
    return class_names[pred]


def _segment_word(gray: np.ndarray) -> List[np.ndarray]:
    gray = cv2.GaussianBlur(gray, (3,3), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    if bw.mean() > 127:
        bw = 255 - bw
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8), iterations=1)

    proj = bw.sum(axis=0)
    thresh = 0.05 * proj.max()
    cuts, in_stroke, start = [], False, 0
    for i, v in enumerate(proj):
        if (v > thresh) and not in_stroke:
            in_stroke, start = True, i
        if (v <= thresh) and in_stroke:
            in_stroke = False
            cuts.append((start, i))
    if in_stroke:
        cuts.append((start, len(proj)-1))

    h, w = bw.shape
    rows = bw.sum(axis=1)
    rmask = rows > (0.02 * rows.max())
    top = int(np.argmax(rmask))
    bot = int(h - np.argmax(rmask[::-1]))

    crops = []
    for (l, r) in cuts:
        pad = max(1, int(0.03 * w))
        l2, r2 = max(0, l - pad), min(w, r + pad)
        crop = gray[top:bot, l2:r2]
        if crop.size > 0:
            crops.append(crop)
    return crops


def predict_word(img_path: str, k: int = 3) -> Tuple[str, List[str]]:
    class_names, Xdb, ydb, mu, sigma = load_model(MODEL_PATH)
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError("Word image not found.")
    chars = _segment_word(img)
    letters = []
    for ch in chars:
        feat = apply_standardizer(compute_hog([ch]), mu, sigma)
        pred = int(knn_predict_batch(feat, Xdb, ydb, k)[0])
        letters.append(class_names[pred])
    return "".join(letters), letters

# ----------------------- CLI -----------------------

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="Train once and save model")
    b.add_argument("--data_root", required=True, help="Folder that contains class folders (or /train)")
    b.add_argument("--k", type=int, default=3)

    c = sub.add_parser("infer_char", help="Predict a single character image")
    c.add_argument("--img_path", required=True)
    c.add_argument("--k", type=int, default=3)

    w = sub.add_parser("infer_word", help="Predict a whole-word image (simple splitter)")
    w.add_argument("--img_path", required=True)
    w.add_argument("--k", type=int, default=3)

    args = ap.parse_args()

    if args.cmd == "build":
        build_model(args.data_root, k=args.k)
    elif args.cmd == "infer_char":
        print(predict_char(args.img_path, k=args.k))
    elif args.cmd == "infer_word":
        word, letters = predict_word(args.img_path, k=args.k)
        print("Word:", word)
        print("Letters:", letters)

if __name__ == "__main__":
    main()
