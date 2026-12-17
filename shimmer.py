import cv2, numpy as np, sys

cap = cv2.VideoCapture("hd.mp4")
frames = []
i = 0
while True:
    ok, f = cap.read()
    if not ok: break
    frames.append(f)
    i += 1
cap.release()
print("loaded", len(frames))

# find stillest 3s window (72 frames) using small-frame diffs
small = [cv2.resize(f, (128,72)).astype(np.float32) for f in frames]
d = [float(np.mean(np.abs(small[j]-small[j-1]))) for j in range(1,len(small))]
best_s, best_v = None, 1e9
for s in range(0, len(d)-72):
    v = sum(d[s:s+72])
    if v < best_v:
        best_v, best_s = v, s
print(f"stillest window: frames {best_s+1}..{best_s+72} (t={ (best_s+1)/24:.2f}-{(best_s+73)/24:.2f}s), sum diff={best_v:.1f}")

seg = frames[best_s+1:best_s+73]
gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in seg]

# align to middle frame with phase correlation (translation)
mid = len(gray)//2
aligned = []
for g in gray:
    (dx, dy), _ = cv2.phaseCorrelate(gray[mid], g)
    M = np.float32([[1,0, dx],[0,1, dy]])
    aligned.append(cv2.warpAffine(g, M, (g.shape[1], g.shape[0])))
stack = np.stack(aligned)
print("shifts px: min", np.min([cv2.phaseCorrelate(gray[mid], g)[0] for g in gray]))

# per-pixel temporal std
std = stack.std(axis=0)
print("std stats: mean", std.mean(), "p50", np.percentile(std,50), "p95", np.percentile(std,95), "p99", np.percentile(std,99), "max", std.max())

# heatmap: normalize and colorize
hm = np.clip(std / np.percentile(std, 99) * 255, 0, 255).astype(np.uint8)
hm_color = cv2.applyColorMap(hm, cv2.COLORMAP_INFERNO)
base = seg[mid]
# overlay edges of heatmap on dimmed base for context
dim = (base * 0.35).astype(np.uint8)
overlay = cv2.addWeighted(dim, 1.0, hm_color, 0.65, 0)
cv2.imwrite("shimmer_overlay.jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 95])
cv2.imwrite("shimmer_heat.jpg", hm_color, [cv2.IMWRITE_JPEG_QUALITY, 95])
cv2.imwrite("shimmer_base.jpg", base, [cv2.IMWRITE_JPEG_QUALITY, 95])

# quantify shimmer in background regions (avoid subject center-left)
regions = {
    "cars_right (bg)":   (900, 90, 1280, 260),
    "trees_upper_right": (850, 0, 1280, 90),
    "fence_right":       (760, 260, 1280, 560),
    "pole":              (700, 0, 780, 400),
    "subject_face":      (260, 60, 640, 420),
    "grass_bottom":      (100, 600, 700, 720),
}
for name, (x0,y0,x1,y1) in regions.items():
    r = std[y0:y1, x0:x1]
    print(f"{name:22s} mean={r.mean():6.2f} p95={np.percentile(r,95):6.2f}")
