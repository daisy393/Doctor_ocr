# src/step1_preprocess.py — lighting normalize, binarize, save debug
import cv2, numpy as np
from pathlib import Path

IN_PATH  = "data/image1.png"            # change if needed
OUT_DIR  = Path("outputs"); OUT_DIR.mkdir(exist_ok=True)

def preprocess(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    norm = cv2.divide(gray, bg, scale=255)
    blur = cv2.GaussianBlur(norm, (3, 3), 0)
    _, bin_ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # ensure text white
    if bin_.mean() > 127: bin_ = 255 - bin_
    # light open to clean specs
    clean = cv2.morphologyEx(bin_, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT,(2,2)), 1)
    return gray, norm, clean

def main():
    bgr = cv2.imread(IN_PATH)
    if bgr is None:
        print(f"[ERROR] can't read {IN_PATH}"); return
    gray, norm, bin_ = preprocess(bgr)
    cv2.imwrite(str(OUT_DIR/"01_gray.png"), gray)
    cv2.imwrite(str(OUT_DIR/"02_normalized.png"), norm)
    cv2.imwrite(str(OUT_DIR/"03_binary.png"), bin_)
    print("[OK] Step1 done → outputs/01_*.png, 02_*.png, 03_*.png")

if __name__ == "__main__":
    main()
