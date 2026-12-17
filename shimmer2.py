import cv2, numpy as np

cap = cv2.VideoCapture("hd.mp4")
frames = []
while True:
    ok, f = cap.read()
    if not ok: break
    frames.append(f)
cap.release()

W, H = 1280, 720
BG = (640, 0, W, 400)  # background-only strip: cars, trees, pole (right of subject)

gray_all = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]

# background diff per frame
bgd = []
for j in range(1, len(gray_all)):
    x0,y0,x1,y1 = BG
    a = gray_all[j-1][y0:y1, x0:x1]; b = gray_all[j][y0:y1, x0:x1]
    bgd.append(float(np.mean(np.abs(a-b))))
bgd = np.array(bgd)

# stillest 48-frame (2s) background windows
cands = sorted(((bgd[s:s+48].mean(), s) for s in range(0, len(bgd)-48)))[:5]
print("stillest bg windows (mean bg diff, start frame):", [(round(v,2), s) for v,s in cands])

def analyze(s0, n=48, label=""):
    seg = gray_all[s0:s0+n]
    ref = seg[n//2]
    warp = np.eye(2,3,dtype=np.float32)
    aligned = []
    for g in seg:
        x0,y0,x1,y1 = BG
        try:
            (_, w) = cv2.findTransformECC(ref[y0:y1,x0:x1], g[y0:y1,x0:x1], warp,
                                          cv2.MOTION_EUCLIDEAN, (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 60, 1e-5),
                                          inputMask=None, gaussFiltSize=5)
        except cv2.error:
            w = warp
        aligned.append(cv2.warpAffine(g, w, (W,H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    stack = np.stack(aligned)
    std = stack.std(axis=0)
    np.save(f"bgstd_{label}.npy", std)
    print(f"[{label}] frames {s0}-{s0+n}: bg std mean={std[:, BG[0]:].mean():.2f}")
    return std

for k, (v, s) in enumerate(cands[:3]):
    analyze(s, 48, f"w{k}")

# also check per-frame bg diff timeline to spot dissolves/fades (sustained moderate diffs)
print("\nbg diff around candidate windows:")
for v, s in cands[:3]:
    print(f"frame {s}: ", [round(x,1) for x in bgd[s-6:s+54]])
