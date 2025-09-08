# src/step4_decode_chars.py
# Per-letter decoding using: CNN softmax + Prototype similarity from your data.
# No word heuristics. One crop -> one letter. Designed to avoid "model not called" errors.

import cv2, json, numpy as np
from pathlib import Path
from keras.models import load_model, Model
from keras import layers

# ---------- Paths ----------
CHARS_DIR   = Path("outputs/chars")
MODEL_CAND  = [Path("models/letter_cnn.keras"), Path("models/letter_cnn.h5")]
CLASS_PATH  = Path("models/class_list.json")
LETTERS_DIR = Path("data/letters")   # your handwriting per class (a..z)

# ---------- Knobs ----------
IMG_SIZE    = 28
USE_TTA     = True
TTA_SHIFTS  = (-1, 0, +1)
TTA_BLUR    = True

ALPHA       = 0.55     # weight for CNN softmax (0..1). Lower -> more prototype influence
PROTO_TEMP  = 18.0     # temperature for softmax over cosine sims (higher = sharper)
MAX_PER_CLASS_FOR_PROTOS = 400  # cap per-class samples to keep it fast

# --------------------------------- Utilities ---------------------------------
def find_model_path() -> Path:
    for p in MODEL_CAND:
        if p.exists():
            return p
    raise FileNotFoundError("No model at models/letter_cnn.(keras|h5)")

def load_classes():
    if CLASS_PATH.exists():
        try:
            return json.loads(CLASS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return list("abcdefghijklmnopqrstuvwxyz")

def pad28(gray: np.ndarray) -> np.ndarray:
    """Convert arbitrary gray crop to (1,28,28,1) with ink=1,bg=0."""
    g = gray
    if g.mean() < 127: g = 255 - g
    h, w = g.shape
    s = IMG_SIZE / max(h, w)
    nh, nw = max(1, int(h*s)), max(1, int(w*s))
    small = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = 255*np.ones((IMG_SIZE, IMG_SIZE), np.uint8)
    y0 = (IMG_SIZE - nh)//2; x0 = (IMG_SIZE - nw)//2
    canvas[y0:y0+nh, x0:x0+nw] = small
    x = 1.0 - (canvas.astype(np.float32)/255.0)
    return x[None, ..., None]

def tta_batch(gray: np.ndarray) -> np.ndarray:
    """Small test-time augmentation: shifts and blur."""
    if not USE_TTA:
        return pad28(gray)
    bases = [gray]
    if TTA_BLUR:
        bases.append(cv2.GaussianBlur(gray, (3,3), 0))
    out = []
    for base in bases:
        for dx in TTA_SHIFTS:
            if dx == 0:
                out.append(pad28(base))
            else:
                M = np.float32([[1,0,dx],[0,1,0]])
                shifted = cv2.warpAffine(base, M, (base.shape[1], base.shape[0]),
                                         flags=cv2.INTER_LINEAR, borderValue=255)
                out.append(pad28(shifted))
    return np.concatenate(out, axis=0)

def load_ordered_crops():
    files = [p for p in CHARS_DIR.glob("*.png") if p.name.lower() != "meta.png"]
    meta_p = CHARS_DIR / "meta.json"
    if meta_p.exists():
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            items = []
            for m in meta:
                fn = m.get("file"); box = m.get("box", [0,0,0,0])
                if not fn: continue
                fp = CHARS_DIR / fn
                if not fp.exists(): continue
                x = int(box[0]) if isinstance(box[0], (int, float, np.integer)) else 0
                items.append((fp, x))
            if items:
                items.sort(key=lambda t: t[1])
                return [fp for fp,_ in items]
        except Exception:
            pass
    return sorted(files)  # fallback by filename order

# ---------------------- Prototype (your handwriting) ----------------------
def preprocess_stack(img_paths, limit=None):
    xs = []
    for i, p in enumerate(img_paths):
        if limit is not None and i >= limit: break
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if g is None: continue
        xs.append(pad28(g)[0])   # (28,28,1)
    if not xs:
        return np.zeros((0, IMG_SIZE, IMG_SIZE, 1), np.float32)
    return np.stack(xs, axis=0)

def l2norm(a, axis=1, eps=1e-9):
    n = np.linalg.norm(a, axis=axis, keepdims=True)
    return a / np.maximum(n, eps)

def build_feature_model(base_model) -> Model:
    """
    Create a feature-extractor that outputs the penultimate layer.
    We rebuild a small graph so we don't rely on base_model having been 'called'.
    """
    inp = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1))
    x = inp
    # apply all layers except the last Dense (softmax) to get embeddings
    for lyr in base_model.layers[:-1]:
        x = lyr(x)
    return Model(inp, x)

def compute_prototypes(feature_model: Model, classes):
    """Mean L2-normalized embeddings per class from your data/letters/<class>."""
    protos = []
    has_proto = []
    for c in classes:
        cls_dir = LETTERS_DIR / c
        imgs = sorted([p for p in cls_dir.glob("*")
                       if p.suffix.lower() in (".png",".jpg",".jpeg",".bmp")])
        X = preprocess_stack(imgs, limit=MAX_PER_CLASS_FOR_PROTOS)
        if len(X) == 0:
            # no samples for this class
            protos.append(None)
            has_proto.append(False)
            continue
        feats = feature_model.predict(X, verbose=0)     # (N, D)
        feats = l2norm(feats, axis=1)
        proto = feats.mean(axis=0)
        proto = proto / (np.linalg.norm(proto) + 1e-9)
        protos.append(proto.astype(np.float32))
        has_proto.append(True)
    # pack into array (fill missing with zeros but keep mask)
    D = protos[0].shape[0] if any(has_proto) else 256
    P = np.zeros((len(classes), D), np.float32)
    for i, ok in enumerate(has_proto):
        if ok: P[i] = protos[i]
    return P, np.array(has_proto, dtype=bool)

def prototype_probs(gray: np.ndarray, feat_model: Model, P: np.ndarray, mask_ok: np.ndarray):
    """Cosine-similarity softmax over prototypes; uniform for classes without prototypes."""
    x = pad28(gray)[0:1]
    f = feat_model.predict(x, verbose=0)[0]   # (D,)
    f = f / (np.linalg.norm(f) + 1e-9)
    sims = P @ f                               # (C,)
    # classes without prototypes -> neutral (logit = 0)
    sims = np.where(mask_ok, sims, 0.0)
    logits = sims * PROTO_TEMP
    m = np.max(logits)
    e = np.exp(logits - m)
    p = e / (e.sum() + 1e-9)
    # for classes with no prototype, replace with uniform mass to stay neutral
    if (~mask_ok).any():
        p_uniform = 1.0 / len(p)
        p = np.where(mask_ok, p, p_uniform)
        p = p / p.sum()
    return p

# --------------------------------- Main ---------------------------------
def main():
    print("\n============================================================")
    print("Step 4 — Decode from CROPS (CNN + Prototype blend)")
    print("============================================================")

    model_path = find_model_path()
    model = load_model(str(model_path))
    classes = load_classes()
    files = load_ordered_crops()
    if not files:
        print("[ERROR] No crops in outputs/chars. Run Step 2 first."); return

    print(f"Model : {model_path}")
    print(f"Found {len(files)} crops in {CHARS_DIR}")

    # build feature extractor and prototypes from YOUR handwriting
    feat_model = build_feature_model(model)
    P, mask_ok = compute_prototypes(feat_model, classes)

    rows = []
    letters = []
    for i, fp in enumerate(files):
        g = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
        if g is None: continue

        # softmax (CNN)
        if USE_TTA:
            X = tta_batch(g)
            soft = model.predict(X, verbose=0).mean(axis=0)
        else:
            soft = model.predict(pad28(g), verbose=0)[0]

        soft = np.clip(soft, 1e-9, 1.0)

        # prototype probs (cosine over embeddings)
        proto = prototype_probs(g, feat_model, P, mask_ok)
        proto = np.clip(proto, 1e-9, 1.0)

        # blend
        comb = (soft ** ALPHA) * (proto ** (1.0 - ALPHA))
        comb = comb / comb.sum()

        j = int(np.argmax(comb))
        ch = classes[j] if 0 <= j < len(classes) else "?"
        conf = float(comb[j])
        order = np.argsort(comb)[::-1][:3]
        top3 = ", ".join(f"{classes[k]}:{comb[k]*100:.1f}%" for k in order)

        rows.append((i, fp.name, ch, conf, top3))
        letters.append(ch)

    print("\n[Per-letter]")
    print("idx  file        char   conf     top-3 (combined)")
    for i, fn, ch, conf, top3 in rows:
        print(f"{i:3d}  {fn:10s}   {ch:>2s}   {conf*100:6.1f}%   {top3}")

    text = "".join(letters)
    (CHARS_DIR/"decoded.txt").write_text(text+"\n", encoding="utf-8")
    (CHARS_DIR/"decoded.json").write_text(json.dumps({
        "letters":[{"idx":int(i), "file":fn, "char":ch, "conf":float(conf), "top3":top3}
                   for (i,fn,ch,conf,top3) in rows],
        "text":text
    }, indent=2), encoding="utf-8")

    print("\n" + "="*60 + "\nResult\n" + "="*60)
    print(f'Text : "{text}"')

if __name__ == "__main__":
    main()
