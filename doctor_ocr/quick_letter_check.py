# src/quick_letter_check.py
import cv2, json, sys
from pathlib import Path
import numpy as np
from keras.models import load_model

MODEL_IMG_SIZE = 28

def find_project_root(script_dir: Path) -> Path:
    # If this file is under src/, root is parent. Otherwise use its own dir.
    if script_dir.name.lower() == "src" and (script_dir.parent / "models").exists():
        return script_dir.parent
    # If running from root or anywhere else, prefer the nearest dir with /models
    cur = script_dir
    for _ in range(4):
        if (cur / "models").exists():
            return cur
        cur = cur.parent
    return script_dir  # fallback

def find_model(root: Path) -> Path:
    candidates = [root / "models" / "letter_cnn.keras",
                  root / "models" / "letter_cnn.h5"]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Model not found. Looked for:\n  " + "\n  ".join(str(c) for c in candidates)
    )

def load_class_list(root: Path):
    cls_path = root / "models" / "class_list.json"
    if cls_path.exists():
        try:
            return json.loads(cls_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return list("abcdefghijklmnopqrstuvwxyz")

def pad28(img):
    # Expect white background, dark ink
    if img.mean() < 127:
        img = 255 - img
    h, w = img.shape
    s = MODEL_IMG_SIZE / max(h, w)
    nh, nw = max(1, int(h * s)), max(1, int(w * s))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = 255 * np.ones((MODEL_IMG_SIZE, MODEL_IMG_SIZE), np.uint8)
    y0 = (MODEL_IMG_SIZE - nh) // 2
    x0 = (MODEL_IMG_SIZE - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = small
    x = 1.0 - (canvas.astype(np.float32) / 255.0)  # ink=1, bg=0 (matches training)
    return x[None, ..., None]

def main(img_path: Path):
    script_dir = Path(__file__).resolve().parent
    root = find_project_root(script_dir)
    model_path = find_model(root)
    class_list = load_class_list(root)

    # Resolve image path (allow relative to project root)
    if not img_path.is_absolute():
        img_path = (root / img_path).resolve()

    print(f"Using model : {model_path}")
    print(f"Using image : {img_path}")

    model = load_model(str(model_path))
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    x = pad28(img)
    p = model.predict(x, verbose=0)[0]
    order = np.argsort(p)[::-1][:5]

    print("\nTop-5:")
    for k in order:
        name = class_list[k] if 0 <= k < len(class_list) else f"cls{int(k)}"
        print(f"  {name} : {p[k]*100:.1f}%")

if __name__ == "__main__":
    # Default to data/image3.png under the project root if no arg given
    arg_path = Path(sys.argv[1]) if len(sys.argv) >= 2 else Path("data/image2.png")
    main(arg_path)
