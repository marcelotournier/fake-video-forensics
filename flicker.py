import cv2, numpy as np

cap = cv2.VideoCapture("hd.mp4")
frames = []
while True:
    ok, f = cap.read()
    if not ok: break
    frames.append(f)
cap.release()
n = len(frames)
grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
smalls = [cv2.resize(g,(160,90)) for g in grays]

# stable background patches: pick K random patches, keep those with low motion
# use windows in car area during still segment 179-227 and fence area elsewhere
def patch_series(x, y, s=24):
    return np.array([g[y:y+s, x:x+s].mean() for g in grays])

# choose patches across scene; measure per-patch temporal std and flicker spectrum
patches = []
rng = np.random.RandomState(7)
for trial in range(400):
    x = rng.randint(0, 160-24); y = rng.randint(0, 90-24)
    seq = np.array([smalls[t][y:y+24, x:x+24] for t in range(n)])
    # motion of patch: mean abs diff between consecutive
    mv = np.mean(np.abs(np.diff(seq, axis=0)))
    if mv < 0.35:   # stable patch
        patches.append((x, y, seq.mean(axis=0)))
print(f"stable patches: {len(patches)}")
if not patches:
    print("no stable patches found"); raise SystemExit

# aggregate: temporal mean/std per patch
stds = []
flick = np.zeros(n)
for x, y, pm in patches:
    stds.append(s.std())
    flick += s - s.mean()
stds = np.array(stds)
print(f"patch brightness std: median {np.median(stds):.3f} (in 0-255 units), p90 {np.percentile(stds,90):.3f}, max {stds.max():.3f}")

# flicker autocorrelation (periodicity = generative boiling; aperiodic = sensor noise)
fz = flick / (flick.std()+1e-9)
ac = [float(np.mean(fz[k:]*fz[:-k])) for k in range(1,13)]
print("flicker autocorr lag1-12:", [round(a,2) for a in ac])

# spectrum of aggregated flicker
F = np.abs(np.fft.rfft(flick * np.hanning(n)))
fr = np.fft.rfftfreq(n, d=1/24)
tot = F.sum()
for lo,hi,name in [(0,0.5,'drift'),(0.5,2,'slow'),(2,4,'boil-mid'),(4,8,'boil-fast'),(8,12,'frame-flicker')]:
    m=(fr>=lo)&(fr<hi)
    print(f"  {name:14s}: {F[m].sum()/tot*100:5.1f}%")

# save a flicker map: per-pixel std over the still window using HD frames, background columns only
seg = np.stack([cv2.cvtColor(frames[t], cv2.COLOR_BGR2GRAY).astype(np.float32) for t in range(179, 228)])
stdmap = seg.std(axis=0)
np.save("stdmap_still.npy", stdmap)
EOF = None
