import cv2, numpy as np, scipy.io.wavfile as sf

cap = cv2.VideoCapture("hd.mp4")
frames = []
while True:
    ok, f = cap.read()
    if not ok: break
    frames.append(f)
cap.release()
n = len(frames); fps = 24.0

sr, x = sf.read("audio48.wav")
x = x.astype(np.float64)
if x.ndim > 1: x = x[:,0]
hp = np.diff(x, prepend=x[0])
env = np.array([np.sqrt((hp[int(i/fps*sr):int((i+1)/fps*sr)]**2).mean()) for i in range(n)])
env_db = 20*np.log10(env + 1e-9)
talking = env_db > np.percentile(env_db, 55)

grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
smalls = [cv2.resize(g,(160,90)) for g in grays]

# global body motion (exclude frames where whole frame moves)
gmot = np.array([0.0] + [float(np.mean(np.abs(smalls[j]-smalls[j-1]))) for j in range(1,n)])
body = gmot > np.percentile(gmot, 85)

MX, MY, MW, MH = 340, 320, 280, 140

# metric A: raw mouth diff
mmotA = np.array([0.0] + [float(np.mean(np.abs(grays[j][MY:MY+MH, MX:MX+MW]-grays[j-1][MY:MY+MH, MX:MX+MW]))) for j in range(1,n)])

# metric B: motion-compensated mouth diff (subtract global translation effect using phase corr of face region)
mmotB = np.array([0.0])
for j in range(1, n):
    a = grays[j-1][MY-20:MY+MH+20, MX-20:MX+MW+20]
    b = grays[j][MY-20:MY+MH+20, MX-20:MX+MW+20]
    (dx,dy),_ = cv2.phaseCorrelate(a, b)
    M = np.float32([[1,0,dx],[0,1,dy]])
    bw = cv2.warpAffine(b, M, (b.shape[1], b.shape[0]))
    mmotB = np.append(mmotB, float(np.mean(np.abs(bw[20:20+MH, 20:20+MW]-a[20:20+MH, 20:20+MW]))))

# metric C: mouth aperture proxy - vertical gradient energy in mouth area (opens/closes)
mapC = []
for g in grays:
    m = g[MY:MY+MH, MX:MX+MW]
    gx = np.abs(cv2.Sobel(m, cv2.CV_32F, 0, 1, 3)).mean()
    mapC.append(float(gx))
mapC = np.array(mapC)
# aperture change
mmotC = np.array([0.0] + [abs(mapC[j]-mapC[j-1]) for j in range(1,n)])

def norm(a): return (a-a.mean())/(a.std()+1e-9)

mask = talking & ~body & (np.arange(n) > 0)
idx = np.where(mask)[0].astype(int)
print(f"talking still frames used: {len(idx)}")

for name, mm in [("A raw diff", mmotA), ("B motion-comp", mmotB), ("C aperture-change", mmotC)]:
    m = norm(mm); e = norm(env_db)
    res = []
    for L in range(-8, 9):
        ai = idx[(idx+L >= 0) & (idx+L < n)]
        res.append((L, float(np.corrcoef(m[ai], e[ai+L])[0,1])))
    peak = max(res, key=lambda t: abs(t[1]))
    print(f"[{name}] lag0={dict(res)[0]:+.3f}  peak lag={peak[0]:+d} ({peak[0]/fps:+.2f}s) corr={peak[1]:+.3f}")

# per-window consistency: 2s windows during talking, best lag per window
print("\nper-window peak lag (metric B):")
m = norm(mmotB); e = norm(env_db)
for s in range(0, n-48, 24):
    iw = idx[(idx>=s) & (idx<s+48)]
    if len(iw) < 8: continue
    bestL, bestC = None, 0
    for L in range(-6, 7):
        ai = iw[(iw+L >= 0) & (iw+L < n)]
        c = float(np.corrcoef(m[ai], e[ai+L])[0,1])
        if abs(c) > abs(bestC): bestL, bestC = L, c
    print(f"  t={s/fps:5.1f}s n={len(iw):3d} peak lag={bestL:+3d} corr={bestC:+.3f}")
