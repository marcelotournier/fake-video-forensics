import cv2, numpy as np

cap = cv2.VideoCapture("hd.mp4")
frames = []
while True:
    ok, f = cap.read()
    if not ok: break
    frames.append(f)
cap.release()
n = len(frames)

smalls = [cv2.cvtColor(cv2.resize(f,(256,144)), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
v = np.zeros(n-1)
for j in range(1, n):
    (dx,dy),r = cv2.phaseCorrelate(smalls[j-1], smalls[j])
    v[j-1] = np.hypot(dx,dy)*(1280/256)

# velocity by phase mod 2 and mod 4 (only during motion)
mv = v > 4
print(f"moving frames: {mv.sum()}")
for m in [2,4]:
    print(f"--- phase mod {m} ---")
    for k in range(m):
        sel = v[(np.arange(n-1) % m) == k]
        sel = sel[sel > 4]
        print(f"  phase {k}: mean|v|={sel.mean():.3f} n={len(sel)}")

# SHARPNESS per frame: Laplacian variance on center crop (avoid edge warping)
sharp = []
for f in frames:
    c = f[100:620, 300:980]
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    sharp.append(cv2.Laplacian(g, cv2.CV_64F).var())
sharp = np.array(sharp)
print("\nsharpness by phase mod 2:")
for k in range(2):
    s = sharp[(np.arange(n) % 2) == k]
    print(f"  phase {k}: mean={s.mean():.1f} median={np.median(s):.1f}")
print("sharpness by phase mod 4:")
for k in range(4):
    s = sharp[(np.arange(n) % 4) == k]
    print(f"  phase {k}: mean={s.mean():.1f} median={np.median(s):.1f}")

# high-frequency detail per frame: mean of |Laplacian| (more robust to content)
hf = []
for f in frames:
    c = f[100:620, 300:980]
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    hf.append(np.abs(cv2.Laplacian(g, cv2.CV_64F)).mean())
hf = np.array(hf)
print("\nHF detail by phase mod 2:")
for k in range(2):
    h = hf[(np.arange(n) % 2) == k]
    print(f"  phase {k}: mean={h.mean():.3f} median={np.median(h):.3f}")

# per-frame noise level in flat background patch (cars region during still window)
patch_noise = []
for t in range(150, 260):
    f = frames[t]
    g = cv2.cvtColor(f[120:280, 960:1240], cv2.COLOR_BGR2GRAY).astype(np.float32)
    # high-pass: subtract 5x5 blur
    lp = cv2.GaussianBlur(g, (5,5), 0)
    patch_noise.append(float((g-lp).std()))
patch_noise = np.array(patch_noise)
print("\nbackground noise std (t=6.25-10.8s) by phase mod 2:")
for k in range(2):
    p = patch_noise[(np.arange(110) % 2) == k]
    print(f"  phase {k}: mean={p.mean():.3f}")
print("by phase mod 4:")
for k in range(4):
    p = patch_noise[(np.arange(110) % 4) == k]
    print(f"  phase {k}: mean={p.mean():.3f}")

# save alternating sharpness trace
np.save("sharp.npy", sharp)
print("\nsharpness trace (first 48):", np.round(sharp[:48],1).tolist())
