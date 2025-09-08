import cv2, numpy as np, string
from pathlib import Path
from keras.models import load_model


CHARS_DIR = Path("outputs/chars")   # crops from Step 2
MODEL_PATH = Path("models/letter_cnn.h5")
IMG_SIZE = 28
alphabet = list(string.ascii_lowercase)

def preprocess(img):
    # make white bg, dark ink; center-pad to 28x28; return 0..1 (ink=1)
    if img.mean() < 127:
        img = 255 - img
    h, w = img.shape
    scale = IMG_SIZE / max(h, w)
    nh, nw = max(1, int(h*scale)), max(1, int(w*scale))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = 255*np.ones((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    y0 = (IMG_SIZE - nh)//2; x0 = (IMG_SIZE - nw)//2
    canvas[y0:y0+nh, x0:x0+nw] = small
    return (1.0 - (canvas.astype(np.float32)/255.0))[..., None]

def predict_one(model, img):
    x = preprocess(img)[None, ...]
    p = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(p)); conf = float(p[idx])
    return alphabet[idx], conf

def concat_h(a, b):
    h = max(a.shape[0], b.shape[0])
    def pad(im):
        t = (h - im.shape[0])//2; btm = h - im.shape[0] - t
        return cv2.copyMakeBorder(im, t, btm, 0, 0, cv2.BORDER_CONSTANT, value=255)
    return cv2.hconcat([pad(a), pad(b)])

def main():
    if not MODEL_PATH.exists():
        print("[ERROR] Model not found at", MODEL_PATH); return
    model = load_model(str(MODEL_PATH))

    files = sorted(CHARS_DIR.glob("*.png"))
    if not files:
        print("[ERROR] No character crops in outputs/chars/. Run Step 2 first."); return

    pieces = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in files]

    i, out = 0, []
    while i < len(pieces):
        img = pieces[i]
        if img is None: i += 1; continue
        letter, conf = predict_one(model, img)

        # Auto-fix split letters by merging with next when helpful
        small_piece = img.shape[1] < 10      # was 8; a bit more forgiving
        low_conf = conf < 0.55
        if (small_piece or low_conf) and i+1 < len(pieces):
            merged = concat_h(img, pieces[i+1])
            m_letter, m_conf = predict_one(model, merged)
            if m_conf > conf + 0.12:
                out.append(m_letter); i += 2; continue

        out.append(letter); i += 1

    word = "".join(out)
    print("[PREDICTED WORD]:", word)

if __name__ == "__main__":
    main()
