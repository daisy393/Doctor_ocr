import cv2, numpy as np, string
from pathlib import Path
import random

ROOT = Path("data/letters")
AUG_PER_IMAGE = 30  # how many new variants per original
TARGET = 64         # canvas size for augmentation

def augment(img):
    h, w = img.shape

    # 1) random small rotation (-12..+12 deg)
    angle = random.uniform(-12, 12)
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    rot = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)

    # 2) random translation
    tx = random.randint(-2, 2)
    ty = random.randint(-2, 2)
    M2 = np.float32([[1,0,tx],[0,1,ty]])
    trans = cv2.warpAffine(rot, M2, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)

    # 3) random thickness tweak via morphology
    k = random.choice([1,1,2,3])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    if random.random() < 0.5:
        morphed = cv2.erode(trans, kernel, 1)
    else:
        morphed = cv2.dilate(trans, kernel, 1)

    # 4) slight gaussian blur sometimes
    if random.random() < 0.3:
        morphed = cv2.GaussianBlur(morphed, (3,3), 0)

    return morphed

def ensure_white_bg(img):
    """Return grayscale with white background (255) and dark ink."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # If overall image is dark (likely white-on-black), invert.
    if img.mean() < 127:
        img = 255 - img
    return img

def center_on_canvas(img, target=TARGET):
    """Resize keeping aspect ratio and center on a white target canvas."""
    h, w = img.shape
    # leave a small margin so transforms don't clip
    max_side = max(h, w)
    scale = min((target - 8) / max_side, 1.0)  # keep within canvas (with margin)
    nh = max(1, int(h * scale))
    nw = max(1, int(w * scale))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = 255 * np.ones((target, target), dtype=np.uint8)
    y0 = (target - nh) // 2
    x0 = (target - nw) // 2
    y1 = y0 + nh
    x1 = x0 + nw

    # Safe write (in case of rounding)
    canvas[y0:y1, x0:x1] = small
    return canvas

def main():
    for ch in string.ascii_lowercase:
        folder = ROOT / ch
        if not folder.exists():
            continue

        # take all original files (png/jpg/jpeg)
        originals = [p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
        for path in originals:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            img = ensure_white_bg(img)
            base = center_on_canvas(img, TARGET)

            # generate variants
            # start index after existing PNGs to avoid overwrite
            existing_png = len(list(folder.glob("*.png")))
            idx = existing_png

            for _ in range(AUG_PER_IMAGE):
                aug = augment(base)
                # keep output size consistent
                out = cv2.resize(aug, (TARGET, TARGET), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(folder / f"aug_{idx:05d}.png"), out)
                idx += 1

    print("[OK] Augmentation complete. You can train now.")

if __name__ == "__main__":
    main()
