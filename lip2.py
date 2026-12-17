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

# speech-band emphasized audio envelope at 24fps
hp = np.diff(x, prepend=x[0])
env = []
for i in range(n):
    a = int(i/fps*sr); b = int((i+1)/fps*sr)
    env.append(np.sqrt((hp[a:b]**2).mean()))
env = np.array(env)
env_db = 20*np.log10(env + 1e-9)
talking = env_db > np.percentile(env_db, 55)

# mouth motion per frame: diff inside mouth ROI (HD coords)
MX, MY, MW, MH = 340, 320, 280, 140   # lower face region
grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
mmot = [0.0]
for j in range(1, n):
    a = grays[j-1][MY:MY+MH, MX:MX+MW]
    b = grays[j][MY:MY+MH, MX:MX+MW]
    mmot.append(float(np.mean(np.abs(b-a))))
mmot = np.array(mmot)

def norm(a): return (a-a.mean())/(a.std()+1e-9)

# restrict to talking segments; exclude motion spikes from body movement (global motion mask)
smalls = [cv2.resize(g,(160,90)) for g in grays]
gmot = [0.0]
for j in range(1, n):
    gmot.append(float(np.mean(np.abs(smalls[j]-smalls[j-1]))))
gmot = np.array(gmot)
body = gmot > np.percentile(gmot, 85)

mask = talking & ~body & (np.arange(n) > 0)
print(f"frames used: {mask.sum()} of {n}")

m = norm(mmot); e = norm(env_db)
lags = range(-8, 9)
cors = []
for L in lags:
    idx = np.where(mask)[0]
    a_idx = idx[(idx+L >= 0) & (idx+L < n)]
    c = np.corrcoef(m[a_idx], e[a_idx+L])[0,1]
    cors.append(c)
print("lag(frames) corr  [audio relative to mouth: L>0 means audio later]")
for L, c in zip(lags, cors):
    bar = '#'*int(abs(c)*40)
    print(f"{L:+3d}  {c:+.3f} {bar}")
pk = int(np.argmax(np.abs(cors))) - 8
print(f"peak |corr| at lag {pk:+d} frames ({pk/fps:+.2f}s), value {cors[max(0,pk+8)]:+.3f}")

# fine: with 0.5 frame steps using resampled env
env_fine = np.interp(np.arange(0, n, 0.5), np.arange(n), env_db)
mm_fine = np.interp(np.arange(0, n, 0.5), np.arange(n), mmot)
mask_fine = np.interp(np.arange(0, n, 0.5), np.arange(n), mask.astype(float)) > 0.5
mf = norm(mm_fine); ef = norm(env_fine)
idx = np.where(mask_fine)[0]
best = (0, -2)
res = []
for L in np.arange(-6, 6.5, 0.5):
    ai = idx[(idx+L >= 0) & (idx+L < len(ef))]
    c = np.corrcoef(mf[ai], ef[ai+L])[0,1]
    res.append((L, c))
    if abs(c) > abs(best[1]): best = (L, c)
print("fine-grained best:", f"lag {best[0]:+.1f} frames ({best[0]/2:+.2f} at 24fps -> {best[0]/2/fps:+.3f}s) corr {best[1]:+.3f}")
for L, c in res:
    if abs(L) <= 2:
        print(f"  {L:+4.1f}: {c:+.3f}")
