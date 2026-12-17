import cv2, numpy as np

cap = cv2.VideoCapture("hd.mp4")
frames = []
while True:
    ok, f = cap.read()
    if not ok: break
    frames.append(f)
cap.release()
n = len(frames)

# work at half res for speed, center crop to keep content stable
CROP = (140, 100, 1140, 620)  # x0,y0,x1,y1
crop_frames = [f[100:620, 140:1140] for f in frames]
small = [cv2.resize(c, (500, 260)) for c in crop_frames]
grays = [cv2.cvtColor(s, cv2.COLOR_BGR2GRAY).astype(np.uint8) for s in small]

fwd_err = np.full(n, np.nan)
bwd_err = np.full(n, np.nan)
hf_indep = np.full(n, np.nan)

for t in range(1, n-1):
    g0, g1, g2 = grays[t-1], grays[t], grays[t+1]
    # forward prediction of t from t-1
    flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    pred = cv2.remap(g0, flow, None, cv2.INTER_LINEAR)
    fwd_err[t] = np.mean(np.abs(pred.astype(np.float32) - g1.astype(np.float32)))
    # backward prediction of t from t+1
    flow2 = cv2.calcOpticalFlowFarneback(g2, g1, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    pred2 = cv2.remap(g2, flow2, None, cv2.INTER_LINEAR)
    bwd_err[t] = np.mean(np.abs(pred2.astype(np.float32) - g1.astype(np.float32)))
    # independent HF: Laplacian of t minus Laplacian of forward-warped t-1
    l1 = cv2.Laplacian(g1, cv2.CV_64F)
    lp = cv2.Laplacian(pred, cv2.CV_64F)
    hf_indep[t] = np.mean(np.abs(l1 - lp))

for name, arr in [("fwd_pred_err", fwd_err), ("bwd_pred_err", bwd_err), ("hf_indep", hf_indep)]:
    print(f"--- {name} by phase mod 4 ---")
    for k in range(4):
        v = arr[(np.arange(n) % 4) == k]
        v = v[~np.isnan(v)]
        print(f"  phase {k}: mean={v.mean():.3f} median={np.median(v):.3f}")

# also during motion only (fwd_err above median) to avoid still-frame bias
mot = ~np.isnan(fwd_err)
thr = np.nanpercentile(fwd_err, 60)
mm = fwd_err > thr
print("\n--- during high motion ---")
for k in range(4):
    sel = (np.arange(n) % 4) == k
    v = fwd_err[sel & mm]
    print(f"  fwd_err phase {k}: mean={np.nanmean(v):.3f} n={len(v)}")
print("\n--- hf_indep by phase (all frames) ---")
for k in range(4):
    sel = (np.arange(n) % 4) == k
    v = hf_indep[sel]
    v = v[~np.isnan(v)]
    print(f"  phase {k}: mean={v.mean():.3f}")

# ratio fwd/bwd error per phase (interpolated frames predicted equally well both ways)
ratio = fwd_err / bwd_err
print("\n--- fwd/bwd error ratio by phase mod 4 ---")
for k in range(4):
    v = ratio[(np.arange(n) % 4) == k]
    v = v[~np.isnan(v)]
    print(f"  phase {k}: mean={v.mean():.3f} median={np.median(v):.3f}")

np.save("fwd_err.npy", fwd_err); np.save("bwd_err.npy", bwd_err); np.save("hf_indep.npy", hf_indep)
print("\nfwd_err trace (48..96):", np.round(fwd_err[48:96],2).tolist())
