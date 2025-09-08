# src/finetune_from_crops.py
# Fine-tune your existing letter CNN using the CURRENT Step-2 crops and a target string.
# Usage:
#   python src/finetune_from_crops.py test --epochs 6
#
# This does NOT change your dataset on disk; it just fine-tunes your model weights
# with light augmentation so the model learns your "e" and "s" as they actually look in words.

import argparse, json
from pathlib import Path
import numpy as np
import cv2

from keras.models import load_model
from keras import layers, models
from keras.utils import to_categorical
from keras.optimizers import Adam

MODEL_IMG_SIZE = 28
CHARS_DIR = Path("outputs/chars")
CLASS_PATH = Path("models/class_list.json")
MODEL_CANDIDATES = [Path("models/letter_cnn.keras"), Path("models/letter_cnn.h5")]

# ---------- helpers (same style as your quick_letter_check) ----------
def find_project_root(script_dir: Path) -> Path:
    if script_dir.name.lower() == "src" and (script_dir.parent / "models").exists():
        return script_dir.parent
    cur = script_dir
    for _ in range(4):
        if (cur / "models").exists():
            return cur
        cur = cur.parent
    return script_dir

def find_model(root: Path) -> Path:
    for p in [root / "models" / "letter_cnn.keras", root / "models" / "letter_cnn.h5"]:
        if p.exists(): return p
    raise FileNotFoundError("No model found at models/letter_cnn.keras or models/letter_cnn.h5")

def load_class_list(root: Path):
    p = root / "models" / "class_list.json"
    if p.exists():
        try: return json.loads(p.read_text(encoding="utf-8"))
        except Exception: pass
    return list("abcdefghijklmnopqrstuvwxyz")

def pad28(img):
    if img.mean() < 127:
        img = 255 - img
    h, w = img.shape
    s = MODEL_IMG_SIZE / max(h, w)
    nh, nw = max(1, int(h*s)), max(1, int(w*s))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = 255*np.ones((MODEL_IMG_SIZE, MODEL_IMG_SIZE), np.uint8)
    y0 = (MODEL_IMG_SIZE - nh)//2; x0 = (MODEL_IMG_SIZE - nw)//2
    canvas[y0:y0+nh, x0:x0+nw] = small
    x = 1.0 - (canvas.astype(np.float32)/255.0)  # ink=1, bg=0
    return x

def load_word_crops():
    meta_path = CHARS_DIR / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta = sorted(meta, key=lambda m: (int(m["word_idx"]), int(m["box"][0])))
        files = [CHARS_DIR / m["file"] for m in meta]
    else:
        files = sorted([p for p in CHARS_DIR.glob("*.png") if p.name.lower() != "meta.png"])
    imgs = []
    for p in files:
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is not None:
            imgs.append(im)
    return imgs

# light augmentation (kept small to avoid wrecking your handwriting)
def jitter01(x01: np.ndarray) -> np.ndarray:
    # x01 is 28x28 float [0,1], ink=1
    g = (1.0 - x01) * 255.0
    g = g.astype(np.uint8)
    # random small rotation / shift
    ang = np.random.uniform(-8, 8)
    M = cv2.getRotationMatrix2D((MODEL_IMG_SIZE//2, MODEL_IMG_SIZE//2), ang, 1.0)
    g = cv2.warpAffine(g, M, (MODEL_IMG_SIZE, MODEL_IMG_SIZE),
                       flags=cv2.INTER_LINEAR, borderValue=255)
    # random slight dilation/erosion
    if np.random.rand() < 0.5:
        ksz = np.random.choice([1,2,3])
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz,ksz))
        if np.random.rand() < 0.5:
            g = cv2.dilate(g, k, 1)
        else:
            g = cv2.erode(g, k, 1)
    # small gaussian noise
    noise = np.random.normal(0, 6, g.shape).astype(np.int16)
    g = np.clip(g.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    out = 1.0 - (g.astype(np.float32)/255.0)
    return out

def build_simple(num_classes: int):
    m = models.Sequential([
        layers.Input(shape=(MODEL_IMG_SIZE, MODEL_IMG_SIZE, 1)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(128, 3, activation="relu"),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ])
    m.compile(optimizer=Adam(1e-4), loss="categorical_crossentropy", metrics=["accuracy"])
    return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", type=str, help="Ground-truth string for current crops (e.g., test)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--aug", type=int, default=20, help="augmentations per crop")
    args = ap.parse_args()

    script_dir = Path(__file__).resolve().parent
    root = find_project_root(script_dir)
    classes = load_class_list(root)
    cls_to_idx = {c:i for i,c in enumerate(classes)}

    crops = load_word_crops()
    if len(crops) != len(args.text):
        print(f"[ERROR] Crops={len(crops)} but text length={len(args.text)}. "
              f"Make sure Step 2 produced one box per letter.")
        return

    # Build small fine-tune set from current crops
    X, y = [], []
    for im, ch in zip(crops, args.text.lower()):
        if ch not in cls_to_idx:
            print(f"[WARN] '{ch}' not in class list; skipping.")
            continue
        base = pad28(im)
        X.append(base)
        y.append(cls_to_idx[ch])
        for _ in range(args.aug):
            X.append(jitter01(base))
            y.append(cls_to_idx[ch])

    X = np.array(X, dtype=np.float32)[..., None]
    y = np.array(y, dtype=np.int64)
    yoh = to_categorical(y, num_classes=len(classes))

    # Load existing model if present, else build fresh
    try:
        model_path = find_model(root)
        print(f"[INFO] Loading model: {model_path}")
        model = load_model(str(model_path))
        # re-compile with small LR for fine-tuning
        model.compile(optimizer=Adam(1e-4), loss="categorical_crossentropy", metrics=["accuracy"])
    except FileNotFoundError:
        print("[WARN] No saved model found; building new one.")
        model = build_simple(len(classes))

    print(f"[INFO] Fine-tuning on {X.shape[0]} samples (aug={args.aug}/crop) for {args.epochs} epochs")
    model.fit(X, yoh, epochs=args.epochs, batch_size=64, verbose=2, validation_split=0.1, shuffle=True)

    # Save
    (root / "models").mkdir(exist_ok=True)
    model.save(str(root / "models" / "letter_cnn.h5"))
    try:
        model.save(str(root / "models" / "letter_cnn.keras"))
    except Exception:
        pass
    print("[OK] Fine-tuned model saved to models/letter_cnn.*")

if __name__ == "__main__":
    main()
