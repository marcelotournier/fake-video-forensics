import cv2, numpy as np

cap = cv2.VideoCapture("hd.mp4")
frames = []
while True:
    ok, f = cap.read()
    if not ok: break
    frames.append(f)
cap.release()
n = len(frames)

# Per-frame global displacement via phase correlation on 256x144
smalls = [cv2.cvtColor(cv2.resize(f,(256,144)), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
shifts = []
for j in range(1, n):
    (dx, dy), resp = cv2.phaseCorrelate(smalls[j-1], smalls[j])
    shifts.append((dx, dy, resp))
shifts = np.array(shifts)          # per frame: motion vector in small-frame px
mag = np.hypot(shifts[:,0], shifts[:,1]) * (1280/256)  # in HD px
print("motion magnitude stats: mean %.2f median %.2f p95 %.2f" % (mag.mean(), np.median(mag), np.percentile(mag,95)))

# --- Motion cadence: ratio of consecutive displacements ---
# Native 24fps: ratios ~1.0 uniformly. 30->24 conversion: alternating ~1.5/0.75 (3:2) pattern.
r = mag[1:] / (mag[:-1] + 0.05)
valid = (mag[:-1] > 3) & (mag[1:] > 3)   # only during real movement
rv = r[valid]
print(f"valid ratio samples: {len(rv)}")
print("ratio percentiles: p10 %.2f p25 %.2f p50 %.2f p75 %.2f p90 %.2f" % tuple(np.percentile(rv,[10,25,50,75,90])))
# autocorrelation of ratio sequence at lag 1..5 (cadence periodicity would show at lag ~2-3)
rvz = rv - rv.mean()
ac = [float(np.mean(rvz[k:] * rvz[:-k]) / (rvz.var()+1e-9)) for k in range(1,6)]
print("ratio autocorr lag1..5:", [round(a,3) for a in ac])

# --- Displacement time series spectrum (micro-jitter) ---
# subtract slow drift (moving average 1s) -> residual jitter
k = 24
drift = np.convolve(mag, np.ones(k)/k, mode='same')
jitter = mag - drift
J = np.abs(np.fft.rfft(jitter * np.hanning(len(jitter))))
fr = np.fft.rfftfreq(len(jitter), d=1/24.0)
# band powers
bands = [(0,0.5,'very low drift'), (0.5,2,'slow sway'), (2,4,'hand tremor'), (4,8,'tremor hi'), (8,12,'noise')]
tot = J.sum()
print("\njitter spectrum bands (fraction of power):")
for lo,hi,name in bands:
    m = (fr>=lo)&(fr<hi)
    print(f"  {name:14s} {lo:.1f}-{hi:.1f}Hz : {J[m].sum()/tot*100:5.1f}%")

# --- Direction consistency: real handheld panning has smooth direction changes ---
ang = np.degrees(np.arctan2(shifts[:,1], shifts[:,0]))
mv = mag > 3
angv = ang[mv]
dang = np.abs((np.diff(angv) + 180) % 360 - 180)
print("\ndirection change between moving frames: median %.1f deg, p90 %.1f deg" % (np.median(dang), np.percentile(dang, 90)))

# --- Frame-exact duplicates (real conversions duplicate frames; AI rarely does) ---
dup = 0
for j in range(1, n):
    d = np.mean(np.abs(smalls[j]-smalls[j-1]))
    if d < 0.05: dup += 1
print("exact duplicate frame pairs:", dup, "/", n-1)
