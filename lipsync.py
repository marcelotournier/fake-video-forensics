import cv2, numpy as np, scipy.io.wavfile as sf

# --- audio envelope per frame interval (24 fps) ---
sr, x = sf.read("audio.wav")
x = x.astype(np.float64)
if x.ndim > 1: x = x[:,0]
fps = 24.0
n_frames = 720
frame_env = []
for i in range(n_frames):
    a = int(i/fps*sr); b = int((i+1)/fps*sr)
    seg = x[a:b]
    frame_env.append(np.sqrt((seg**2).mean()))
env = np.array(frame_env)
env_db = 20*np.log10(env+1e-9)

# --- video: mouth-region motion per frame ---
cap = cv2.VideoCapture("ssstwitter.com_1797523362935.mp4")
motions = []
face_motions = []
prev_gray = None
prev_face = None
FACE = (140, 30, 300, 160)  # x,y,w,h generous face box (from earlier crops)
i = 0
while True:
    ok, f = cap.read()
    if not ok: break
    gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    if prev_gray is not None:
        d = np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32)))
        motions.append(d)
        fx, fy, fw, fh = FACE
        fc = gray[fy:fy+fh, fx:fx+fw]
        pf = prev_gray[fy:fy+fh, fx:fx+fw]
        fd = np.mean(np.abs(fc.astype(np.float32) - pf.astype(np.float32)))
        face_motions.append(fd)
    else:
        motions.append(0.0); face_motions.append(0.0)
    prev_gray = gray
    i += 1
cap.release()
mot = np.array(face_motions)

# normalize both
def norm(a): return (a - a.mean()) / (a.std() + 1e-9)
e = norm(env_db[1:])
m = norm(mot[1:])

# correlation at lags -0.5..+0.5s
print("lag(s)  corr(motion vs audio)")
best = (-2, None)
for lag in range(-12, 13):
    if lag > 0:
        c = np.corrcoef(m[:-lag], e[lag:])[0,1]
    elif lag < 0:
        c = np.corrcoef(m[-lag:], e[:lag])[0,1]
    else:
        c = np.corrcoef(m, e)[0,1]
    print(f"{lag/24:+5.2f}  {c:+.3f}")
    if abs(c) > abs(best[0]): best = (c, lag)
print("best:", best)

# per-shot correlation (shots change scene; use 2s windows, report best per window)
print("\n2s-window best |corr| (motion vs audio, lag -2..+2 frames):")
for s in range(0, 708, 48):
    mw = m[s:s+48]; ew = e[s:s+48]
    bestw = 0
    for lag in range(-2, 3):
        if lag > 0: c = np.corrcoef(mw[:-lag], ew[lag:])[0,1]
        elif lag < 0: c = np.corrcoef(mw[-lag:], ew[:lag])[0,1]
        else: c = np.corrcoef(mw, ew)[0,1]
        bestw = max(bestw, abs(c))
    print(f"t={s/24:5.1f}s  best|corr|={bestw:.3f}")
