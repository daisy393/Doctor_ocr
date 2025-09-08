# src/step2_segment_chars.py
# Segments one line into letters with auto-tuning + classifier-aware fixes.
# No manual retuning required for typical single-line, white-bg, dark-ink images.

import cv2, numpy as np, json
from pathlib import Path

# ---------- IO ----------
IMAGE_PATH = "data/image1.png"
CHARS_DIR  = Path("outputs/chars"); CHARS_DIR.mkdir(parents=True, exist_ok=True)

# ---------- Classifier (optional but recommended) ----------
MODEL_IMG = 28
MODEL_CAND = [Path("models/letter_cnn.keras"), Path("models/letter_cnn.h5")]
CLASS_LIST_F = Path("models/class_list.json")

def _try_load_model():
    try:
        from keras.models import load_model
        for p in MODEL_CAND:
            if p.exists(): 
                cls = list("abcdefghijklmnopqrstuvwxyz")
                if CLASS_LIST_F.exists():
                    try: cls = json.loads(CLASS_LIST_F.read_text(encoding="utf-8"))
                    except: pass
                return load_model(str(p)), cls
    except Exception:
        pass
    return None, list("abcdefghijklmnopqrstuvwxyz")

def _pad28(gray):
    # white bg, dark ink -> pad to 28x28, output ink=1, bg=0
    if gray.mean() < 127: gray = 255 - gray
    h,w = gray.shape
    s = MODEL_IMG / max(h,w)
    nh, nw = max(1,int(h*s)), max(1,int(w*s))
    small = cv2.resize(gray, (nw,nh), interpolation=cv2.INTER_AREA)
    canvas = 255*np.ones((MODEL_IMG, MODEL_IMG), np.uint8)
    y0 = (MODEL_IMG-nh)//2; x0 = (MODEL_IMG-nw)//2
    canvas[y0:y0+nh, x0:x0+nw] = small
    x = 1.0 - (canvas.astype(np.float32)/255.0)
    return x[None,...,None]

def _conf(model, crop):
    """Return (label, conf, top3_str)."""
    import numpy as np
    x = _pad28(crop)
    p = model.predict(x, verbose=0)[0]
    j = int(np.argmax(p))
    return j, float(p[j]), p

# ---------- Preprocess ----------
def binarize(path):
    bgr = cv2.imread(path)
    if bgr is None: raise FileNotFoundError(path)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bg   = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT,(15,15)))
    norm = cv2.divide(gray, bg, scale=255)
    blur = cv2.GaussianBlur(norm, (3,3), 0)
    # Otsu
    _, bin_ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    if bin_.mean() > 127: bin_ = 255 - bin_  # text white
    return bgr, gray, bin_

def find_line_box(bin_):
    ys, xs = np.where(bin_>0)
    if len(xs)==0: return None
    x0,x1 = int(xs.min()), int(xs.max())
    y0,y1 = int(ys.min()), int(ys.max())
    # add small margin
    pad = max(2, int(0.01*bin_.shape[1]))
    x0 = max(0, x0-pad); x1 = min(bin_.shape[1]-1, x1+pad)
    y0 = max(0, y0-pad); y1 = min(bin_.shape[0]-1, y1+pad)
    return (x0,y0,x1-x0+1,y1-y0+1)

# ---------- Projection cutting (auto-thresholded) ----------
def projection_cuts(word_bin):
    col = (word_bin>0).sum(axis=0).astype(np.float32)
    # Smooth sigma as fraction of width (auto)
    sigma = max(2.0, word_bin.shape[1]/120.0)
    col = cv2.GaussianBlur(col.reshape(1,-1),(0,0),sigma).ravel()
    # Threshold from distribution (auto)
    nz = col[col>0]
    thr = (np.percentile(nz, 12) if nz.size else 1.0) * 0.9
    below = col < thr

    cuts=[]; i=0; W=len(col)
    MIN_GAP = max(8, int(W/80))   # auto min gap
    while i<W:
        if below[i]:
            j=i
            while j<W and below[j]: j+=1
            k = i + int(np.argmin(col[i:j]))
            if not cuts or (k - cuts[-1]) >= MIN_GAP:
                cuts.append(k)
            i=j
        else:
            i+=1
    # keep cuts away from borders
    return [c for c in cuts if 2<=c<=W-3]

def initial_boxes(word_bin, word_box):
    x,y,w,h = word_box
    cuts = projection_cuts(word_bin)
    bounds=[0]+cuts+[w]
    out=[]
    for a,b in zip(bounds[:-1], bounds[1:]):
        ww = b-a
        if ww < max(6, int(w*0.01)): continue
        seg = word_bin[:, a:b]
        rows = np.where(seg.any(axis=1))[0]
        if rows.size==0: continue
        yy0, yy1 = rows[0], rows[-1]+1
        hh = yy1-yy0
        if hh < int(0.5*h): continue
        out.append((x+a, y+yy0, ww, hh))
    return out

# ---------- Repair: split wide, merge shards (classifier-aware if available) ----------
def vert_overlap(a,b):
    _,ya,_,ha=a; _,yb,_,hb=b
    top=max(ya,yb); bot=min(ya+ha,yb+hb)
    return max(0,bot-top)/float(max(ha,hb))

def crop_gray(gray, box, pad=2):
    x,y,w,h = box
    H,W = gray.shape[:2]
    x0=max(0,x-pad); y0=max(0,y-pad)
    x1=min(W,x+w+pad); y1=min(H,y+h+pad)
    return gray[y0:y1, x0:x1]

def split_wide(word_bin, word_box, boxes, gray, model):
    if not boxes: return boxes, []
    widths=[w for _,_,w,_ in boxes]
    med = float(np.median(widths)) if widths else 10.0
    changed=[]
    new=[]
    xw,yw,ww,hw = word_box
    for b in boxes:
        x,y,w,h=b
        # wide?
        if w <= 1.7*med:
            new.append(b); continue
        # local bin
        local = word_bin[:, (x-xw):(x-xw+w)]
        # re-cut locally with more sensitive threshold
        col = (local>0).sum(axis=0).astype(np.float32)
        col = cv2.GaussianBlur(col.reshape(1,-1),(0,0),max(1.8, ww/200.0)).ravel()
        nz = col[col>0]
        thr = (np.percentile(nz, 18) if nz.size else 1.0)*0.95
        below = col < thr
        # choose deepest valley in the middle region
        L=len(col); left=int(L*0.25); right=int(L*0.75)
        idxs = np.where(below)[0]
        idxs = idxs[(idxs>=left)&(idxs<=right)]
        if idxs.size==0:
            new.append(b); continue
        # find contiguous region then the min
        best_cut=None; best_score=-1
        i=0
        while i<len(idxs):
            j=i
            while j<len(idxs)-1 and idxs[j+1]==idxs[j]+1: j+=1
            seg = idxs[i:j+1]
            k = int(seg[np.argmin(col[seg])])
            # build two child boxes
            b1=(x, y, max(1, k), h)
            b2=(x+k, y, max(1, w-k), h)
            # ensure reasonable width
            if b1[2] < 8 or b2[2] < 8:
                i=j+1; continue
            # if classifier exists, evaluate conf gain
            if model:
                j1,c1,_ = _conf(model, crop_gray(gray,b1))
                j2,c2,_ = _conf(model, crop_gray(gray,b2))
                score = min(c1,c2)
            else:
                # fallback: heuristic score = valley depth
                score = float(col.max()-col[k])
            if score > best_score:
                best_score = score; best_cut = k
            i=j+1
        if best_cut is None:
            new.append(b); continue
        # accept split if classifier improves or strong valley
        accept = True
        if model:
            _,c0,_ = _conf(model, crop_gray(gray,b))
            # require big improvement in worst-part confidence
            j1,c1,_ = _conf(model, crop_gray(gray,(x,y,best_cut,h)))
            j2,c2,_ = _conf(model, crop_gray(gray,(x+best_cut,y,w-best_cut,h)))
            accept = min(c1,c2) > c0 + 0.15
        if accept:
            new.append((x,y,best_cut,h))
            new.append((x+best_cut,y,w-best_cut,h))
            changed.append(("split", b))
        else:
            new.append(b)
    new.sort(key=lambda z:z[0])
    return new, changed

def merge_narrow(boxes, gray, model):
    if not boxes: return boxes, []
    widths=[w for _,_,w,_ in boxes]
    med = float(np.median(widths)) if widths else 10.0
    out=[]; i=0; changed=[]
    while i < len(boxes):
        a=boxes[i]
        if i+1 < len(boxes):
            b=boxes[i+1]
            # small + close + big vertical overlap
            gap = b[0] - (a[0]+a[2])
            if (a[2] < 0.55*med or b[2] < 0.55*med) and gap <= max(8,int(med*0.2)) and vert_overlap(a,b)>=0.4:
                merged = (min(a[0],b[0]), min(a[1],b[1]),
                          max(a[0]+a[2],b[0]+b[2]) - min(a[0],b[0]),
                          max(a[1]+a[3],b[1]+b[3]) - min(a[1],b[1]))
                accept=True
                if model:
                    _,ca,_ = _conf(model, crop_gray(gray,a))
                    _,cb,_ = _conf(model, crop_gray(gray,b))
                    _,cm,_ = _conf(model, crop_gray(gray,merged))
                    accept = cm > max(ca,cb) + 0.10
                if accept:
                    out.append(merged); changed.append(("merge",a,b)); i+=2; continue
        out.append(a); i+=1
    return out, changed

# ---------- Save & preview ----------
def save_crops(gray, boxes):
    # clean old
    for f in CHARS_DIR.glob("*.png"):
        try: f.unlink()
        except: pass
    meta=[]; k=0
    H,W = gray.shape[:2]
    for (cx,cy,cw,ch) in boxes:
        x0=max(0,cx-2); y0=max(0,cy-2)
        x1=min(W,cx+cw+2); y1=min(H,cy+ch+2)
        crop = gray[y0:y1, x0:x1]
        # for consistency save at TARGET_H=32; step4 will repad
        scale = 32 / max(1, crop.shape[0])
        new_w = max(1, int(crop.shape[1]*scale))
        resized = cv2.resize(crop, (new_w, 32), interpolation=cv2.INTER_AREA)
        fname=f"{k:03d}.png"
        cv2.imwrite(str(CHARS_DIR/fname), resized)
        meta.append({"file":fname,"box":[int(cx),int(cy),int(cw),int(ch)],"word_idx":0,"char_idx":k})
        k+=1
    (CHARS_DIR/"meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return k

def draw_preview(bgr, word_box, boxes, out_path):
    prev = bgr.copy()
    if word_box:
        x,y,w,h = word_box
        cv2.rectangle(prev,(x,y),(x+w,y+h),(255,0,0),2)
    for (cx,cy,cw,ch) in boxes:
        cv2.rectangle(prev,(cx,cy),(cx+cw,cy+ch),(0,255,0),2)
    cv2.imwrite(str(out_path), prev)

# ---------- Main ----------
def main():
    print("\n" + "="*60 + "\nStep 2 — Segment (auto)\n" + "="*60)
    bgr, gray, bin_ = binarize(IMAGE_PATH)
    word_box = find_line_box(bin_)
    if not word_box:
        print("[ERROR] No ink detected."); return
    x,y,w,h = word_box
    wb = bin_[y:y+h, x:x+w]

    # initial segments
    boxes = initial_boxes(wb, word_box)

    # optional model-aware refinement
    model, classes = _try_load_model()
    boxes, ch1 = split_wide(wb, word_box, boxes, gray, model)
    boxes, ch2 = merge_narrow(boxes, gray, model)

    boxes = sorted(boxes, key=lambda b:b[0])

    print(f"Word box: {w}x{h}  |  Letters: {len(boxes)}")
    for tag,*rest in ch1:
        if tag=="split":
            bx = rest[0]
            print(f"  • auto-split at x={bx[0]} w={bx[2]}")
    for tag,*rest in ch2:
        if tag=="merge":
            a,b=rest
            print(f"  • auto-merge near x={a[0]} & {b[0]}")

    n = save_crops(gray, boxes)
    preview = Path("outputs")/f"04_boxes_preview_{Path(IMAGE_PATH).stem}.png"
    Path("outputs").mkdir(exist_ok=True)
    draw_preview(bgr, word_box, boxes, preview)
    print(f"[OK] Crops: {n}  Meta: outputs/chars/meta.json  Preview: {preview}")
    print("→ Next: run Step 4 to decode (it will read outputs/chars).")

if __name__ == "__main__":
    main()
