import cv2, numpy as np, os, math

path = "ssstwitter.com_1797523362935.mp4"
cap = cv2.VideoCapture(path)
fps = cap.get(cv2.CAP_PROP_FPS)
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"fps={fps:.2f} frames={n} dur={n/fps:.2f}s size={w}x{h}")

os.makedirs("frames", exist_ok=True)
prev_gray = None
prev_small = None
rows = []
i = 0
saved = 0
save_every = max(1, n // 16)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (64, 36)).astype(np.float32)
    if prev_small is not None:
        d = float(np.mean(np.abs(small - prev_small)))          # mean abs pixel diff (global)
        # motion: diff after compensating global translation
        shift, err = cv2.phaseCorrelate(prev_small, small)
        motion = math.hypot(shift[0], shift[1])
    else:
        d, motion = 0.0, 0.0
    lap = cv2.Laplacian(gray, cv2.CV_64F).var()                 # sharpness
    rows.append((i, d, motion, lap))
    if i % save_every == 0:
        cv2.imwrite(f"frames/f{i:04d}.jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        saved += 1
    prev_gray, prev_small = gray, small
    i += 1
cap.release()
print("saved frames:", saved)

# Detect frozen (static) stretches and huge jumps
static = [(i, r[1]) for i, r in enumerate(rows) if r[1] < 0.15 and i > 0]
jumps = [(i, r[1]) for i, r in enumerate(rows) if r[1] > 12]
print("near-static frames (idx, diff):", static[:30])
print("big-jump frames (idx, diff):", jumps[:30])

darr = np.array([r[1] for r in rows])
marr = np.array([r[2] for r in rows])
sarr = np.array([r[3] for r in rows])
print(f"diff mean={darr.mean():.2f} max={darr.max():.2f}")
print(f"motion mean={marr.mean():.3f} max={marr.max():.3f}")
print(f"sharpness mean={sarr.mean():.1f} min={sarr.min():.1f} max={sarr.max():.1f}")
# sharpness timeline (bucketed every second)
per_sec = int(fps)
for s in range(0, len(rows), per_sec):
    seg = sarr[s:s+per_sec]
    dseg = darr[s:s+per_sec]
    print(f"t={s/per_sec:5.1f}s sharp={seg.mean():7.1f} diff={dseg.mean():6.2f}")
