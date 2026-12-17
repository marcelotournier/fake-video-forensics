import cv2, numpy as np

cap = cv2.VideoCapture("hd.mp4")
frames = []
while True:
    ok, f = cap.read()
    if not ok: break
    frames.append(f)
cap.release()
n = len(frames)

smalls = [cv2.cvtColor(cv2.resize(f,(320,180)), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
# global translation per frame vs frame 0 (in 320x180 space)
M = np.eye(2,3,dtype=np.float32)
warped = []
prev = smalls[0]
cur_M = np.eye(2,3,dtype=np.float32)
warped.append(smalls[0])
for t in range(1,n):
    (dx,dy),_ = cv2.phaseCorrelate(smalls[t-1], smalls[t])
    cur_M = np.float32([[1,0, cur_M[0,2]-dx],[0,1, cur_M[1,2]-dy]])
    warped.append(cv2.warpAffine(smalls[t], cur_M, (320,180), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT))
wstack = np.stack(warped)  # n x 180 x 320

# stable = per-pixel temporal std over whole video after alignment
stdmap = wstack.std(axis=0)
print("aligned std: p50 %.2f p90 %.2f p99 %.2f max %.2f" % tuple(np.percentile(stdmap,[50,90,99,100])))

# pick the 40 most stable 24px patches (in 320x180 -> corresponds to 96px HD)
cands = []
for y in range(0, 180-24, 6):
    for x in range(0, 320-24, 6):
        s = stdmap[y:y+24, x:x+24].mean()
        cands.append((s, x, y))
cands.sort()
print("most stable patches (std, x, y):", [(round(s,2),x,y) for s,x,y in cands[:10]])

# per-patch flicker series & aggregated spectrum
flick_acc = np.zeros(n)
chosen = cands[:40]
patch_stds = []
for s, x, y in chosen:
    ser = wstack[:, y:y+24, x:x+24].mean(axis=(1,2))
    ser = ser - ser.mean()
    patch_stds.append(ser.std())
    flick_acc += ser
patch_stds = np.array(patch_stds)
print(f"patch flicker std: median {np.median(patch_stds):.3f} p90 {np.percentile(patch_stds,90):.3f} (units 0-255)")

fz = flick_acc / (flick_acc.std()+1e-9)
ac = [float(np.mean(fz[k:]*fz[:-k])) for k in range(1,13)]
print("aggregated flicker autocorr lag1-12:", [round(a,2) for a in ac])

F = np.abs(np.fft.rfft(flick_acc * np.hanning(n)))
fr = np.fft.rfftfreq(n, d=1/24)
tot = F.sum()
for lo,hi,name in [(0,0.5,'drift'),(0.5,2,'slow'),(2,4,'boil-mid'),(4,8,'boil-fast'),(8,12,'frame-flicker')]:
    m=(fr>=lo)&(fr<hi)
    print(f"  {name:14s}: {F[m].sum()/tot*100:5.1f}%")

# compare: real sensor noise is temporally white; check high-freq content ratio
hi = F[fr>=6].sum()/tot; lo2 = F[fr<2].sum()/tot
print(f"high(>6Hz) {hi*100:.1f}%  low(<2Hz) {lo2*100:.1f}%")

# Save the stable patch flicker traces for a periodicity check
np.save("flick_acc.npy", flick_acc)
print("first 60 flicker samples:", np.round(flick_acc[:60],1).tolist())
