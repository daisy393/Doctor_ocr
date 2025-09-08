# src/finetune_from_crops.py
# Fine-tune the letter CNN on CURRENT crops in outputs/chars/ for a target word you provide.
# Example:
#   python src/finetune_from_crops.py test --epochs 12 --aug 40 --lr 5e-4 --freeze-last
#
# Pairs crops (left→right) with your text, builds heavy augmentation, and updates the model.

import cv2, json, argparse
import numpy as np
from pathlib import Path
from keras.models import load_model
from keras import optimizers
import tensorflow as tf

CHARS_DIR = Path("outputs/chars")
MODEL_DIR  = Path("models")
MODEL_IMG  = 28

def find_model():
    for p in [MODEL_DIR/"letter_cnn.keras", MODEL_DIR/"letter_cnn.h5"]:
        if p.exists(): return p
    raise FileNotFoundError("No model found at models/letter_cnn.keras or .h5")

def load_class_list():
    p = MODEL_DIR / "class_list.json"
    if p.exists():
        try: return json.loads(p.read_text(encoding="utf-8"))
        except: pass
    return list("abcdefghijklmnopqrstuvwxyz")

def pad28(img_gray: np.ndarray) -> np.ndarray:
    # white bg, dark ink
    if img_gray.mean() < 127: img_gray = 255 - img_gray
    h, w = img_gray.shape
    s = MODEL_IMG / max(h, w)
    nh, nw = max(1,int(h*s)), max(1,int(w*s))
    small = cv2.resize(img_gray, (nw,nh), interpolation=cv2.INTER_AREA)
    canvas = 255*np.ones((MODEL_IMG, MODEL_IMG), np.uint8)
    y0 = (MODEL_IMG-nh)//2; x0 = (MODEL_IMG-nw)//2
    canvas[y0:y0+nh, x0:x0+nw] = small
    x = 1.0 - (canvas.astype(np.float32)/255.0)  # ink=1, bg=0
    return x[..., None]

def load_crops_left_to_right():
    pngs = sorted([p for p in CHARS_DIR.glob("*.png") if p.name.lower() != "meta.png"])
    if not pngs:
        raise FileNotFoundError(f"No crops in {CHARS_DIR}. Run Step 2 first.")
    meta = CHARS_DIR / "meta.json"
    if meta.exists():
        try:
            raw = json.loads(meta.read_text(encoding="utf-8"))
            pos = {m["file"]: int(m["box"][0]) for m in raw if "file" in m and "box" in m}
            items = [(p, pos.get(p.name, 10**9)) for p in pngs]
            items.sort(key=lambda t: (t[1], t[0].name))
            return [p for p,_ in items]
        except Exception:
            pass
    # fallback: numeric filename order
    def numkey(p: Path):
        try: return int(p.stem)
        except: return 10**9
    return sorted(pngs, key=numkey)

def jitter_img01(img01: np.ndarray) -> np.ndarray:
    # img01: (28,28,1) ink in [0,1]
    g = (1.0 - img01) * 255.0
    g = g.astype(np.uint8)[..., 0]

    # small rotation + translation
    M = cv2.getRotationMatrix2D((14,14), np.random.uniform(-10,10), 1.0)
    M[:,2] += np.random.uniform(-2,2, size=2)
    g = cv2.warpAffine(g, M, (28,28), flags=cv2.INTER_LINEAR, borderValue=255)

    # thicken/thin
    if np.random.rand() < 0.6:
        k = np.random.choice([3,5])
        op = cv2.MORPH_DILATE if np.random.rand() < 0.5 else cv2.MORPH_ERODE
        g = cv2.morphologyEx(g, op, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))

    # blur + noise
    if np.random.rand() < 0.4:
        g = cv2.GaussianBlur(g, (3,3), 0)
    if np.random.rand() < 0.6:
        noise = np.random.normal(0, 10, g.shape).astype(np.int16)
        g = np.clip(g.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    out = 1.0 - (g.astype(np.float32)/255.0)
    return out[..., None]

def build_argparser():
    ap = argparse.ArgumentParser(description="Fine-tune on current crops with target text")
    ap.add_argument("text", type=str, help="Target text (same length as number of crops), e.g. test")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--aug", type=int, default=24, help="augmented samples per crop")
    ap.add_argument("--lr", type=float, default=5e-4, help="learning rate")
    ap.add_argument("--freeze-last", action="store_true",
                    help="Freeze all layers except the last Dense (helps when data is tiny)")
    return ap

def main():
    args = build_argparser().parse_args()
    target = args.text.strip().lower()

    files = load_crops_left_to_right()
    if len(files) != len(target):
        raise ValueError(f"Text length ({len(target)}) must equal number of crops ({len(files)}).")

    model_path = find_model()
    print(f"[INFO] Loading model: {model_path}")
    classes = load_class_list()
    label_map = {c:i for i,c in enumerate(classes)}
    for ch in target:
        if ch not in label_map:
            raise ValueError(f"Character '{ch}' not in model classes: {''.join(classes)}")

    # Build dataset
    # Boost letters that were often confused in your logs (e, s) a bit more
    BOOST = {"e": 1.5, "s": 1.5}
    X, y = [], []
    for p, ch in zip(files, target):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        base = pad28(img)
        X.append(base); y.append(label_map[ch])

        aug_n = int(args.aug * BOOST.get(ch, 1.0))
        for _ in range(aug_n):
            X.append(jitter_img01(base))
            y.append(label_map[ch])

    X = np.stack(X, axis=0).astype(np.float32)               # (N,28,28,1)
    y = np.array(y, dtype=np.int64)
    num_classes = len(classes)
    y_onehot = np.eye(num_classes, dtype=np.float32)[y]

    # Shuffle + split
    rng = np.random.default_rng(123)
    idx = np.arange(len(X)); rng.shuffle(idx)
    X, y_onehot = X[idx], y_onehot[idx]
    n_tr = max(1, int(0.9 * len(X)))
    Xtr, Xval = X[:n_tr], X[n_tr:]
    ytr, yval = y_onehot[:n_tr], y_onehot[n_tr:]

    print(f"[INFO] Fine-tuning on {len(X)} samples "
          f"(train={len(Xtr)} val={len(Xval)})  epochs={args.epochs}  lr={args.lr}")

    # Load model, optionally freeze all but last dense
    model = load_model(str(model_path))
    if args.freeze_last:
        for layer in model.layers:
            layer.trainable = False
        # unfreeze last Dense
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Dense):
                layer.trainable = True
                break

    model.compile(optimizer=optimizers.Adam(learning_rate=args.lr),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(Xtr, ytr, validation_data=(Xval, yval),
              epochs=args.epochs, batch_size=64, verbose=2)

    # Save
    model.save(str(MODEL_DIR/"letter_cnn.keras"))
    try: model.save(str(MODEL_DIR/"letter_cnn.h5"))
    except Exception: pass
    print("[OK] Fine-tuned model saved to models/letter_cnn.*")

if __name__ == "__main__":
    main()
