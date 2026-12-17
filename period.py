import cv2, numpy as np, struct

def sharp_trace(path):
    cap = cv2.VideoCapture(path)
    sh = []
    while True:
        ok, f = cap.read()
        if not ok: break
        c = f[100:620, 300:980] if f.shape[0] > 400 else f[60:300, 150:490]
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
        sh.append(cv2.Laplacian(g, cv2.CV_64F).var())
    cap.release()
    return np.array(sh)

hd = sharp_trace("hd.mp4")
sd = sharp_trace("ssstwitter.com_1797523362935.mp4")
print(f"hd frames={len(hd)} sd frames={len(sd)}")

for name, s in [("HD", hd), ("SD", sd)]:
    n = len(s)
    # detrend with 1s moving average
    k = 24
    trend = np.convolve(s, np.ones(k)/k, mode='same')
    d = s - trend
    # FFT
    F = np.abs(np.fft.rfft(d * np.hanning(n)))
    fr = np.fft.rfftfreq(n, d=1/24.0)
    # exclude DC
    m = (fr > 1.0) & (fr < 12)
    pk = fr[m][np.argmax(F[m])]
    print(f"\n[{name}] dominant sharpness oscillation freq: {pk:.2f} Hz (period {24/pk:.2f} frames)")
    top = np.argsort(F[m])[::-1][:5]
    print("  top freqs:", [(round(fr[m][i],2), round(F[m][i]/F[m].sum(),3)) for i in top])
    # bootstrap phase means
    rng = np.random.RandomState(0)
    ph = np.arange(n) % 4
    means = [d[ph==k].mean() for k in range(4)]
    boot = []
    for _ in range(2000):
        idx = rng.randint(0, n, n)
        boot.append([ (d[idx][ph[idx]==k]).mean() for k in range(4)])
    boot = np.array(boot)
    ci = np.percentile(boot, [2.5, 97.5], axis=0)
    print(f"  phase means: {[round(x,2) for x in means]}")
    for kk in range(4):
        print(f"    phase {kk}: {means[kk]:+.2f}  CI [{ci[0,kk]:+.2f}, {ci[1,kk]:+.2f}]")

# parse SD container: stts deltas, ctts offsets, stss sync samples
data = open("ssstwitter.com_1797523362935.mp4","rb").read()
def find_box(data, name, max_hits=3):
    hits = []
    i = 0
    while len(hits) < max_hits:
        j = data.find(name, i)
        if j < 0: break
        hits.append(j)
        i = j + 1
    return hits
import re
# stts: after 'stts' box header: version/flags(4) entry_count(4) then entries (count, delta)
j = data.find(b'stts')
if j > 0:
    body = j+4
    ver = data[body:body+4]; cnt = struct.unpack('>I', data[body+4:body+8])[0]
    print(f"\nstts entries: {cnt}")
    entries = []
    for e in range(min(cnt, 20)):
        c, d = struct.unpack('>II', data[body+8+e*8: body+16+e*8])
        entries.append((c, d))
    print("  (sample_count, delta):", entries[:10])
    total = sum(c for c,d in entries); deltas = [d for c,d in entries]
    mdhd = data.find(b'mdhd')
    ts = struct.unpack('>I', data[mdhd+12:mdhd+16])[0]
    print(f"  timescale={ts}, total samples={total}, fps={ts/ (deltas[0]) if len(deltas)==1 else 'multi'}")
    print(f"  unique deltas: {set(deltas)} -> uniform CFR" if len(set(deltas))==1 else f"  VFR! deltas vary: {set(deltas)}")

j = data.find(b'ctts')
if j > 0:
    body = j+4
    cnt = struct.unpack('>I', data[body+4:body+8])[0]
    entries = [struct.unpack('>iI', data[body+8+e*8: body+16+e*8]) for e in range(min(cnt, 40))]
    print(f"\nctts entries (first 40): {entries[:40]}")
    offs = []
    for c, o in entries: offs.extend([o]*c)
    print("  composition offsets sequence (first 40):", offs[:40])

j = data.find(b'stss')
if j > 0:
    body = j+4
    cnt = struct.unpack('>I', data[body+4:body+8])[0]
    sync = [struct.unpack('>I', data[body+8+e*4: body+12+e*4])[0] for e in range(cnt)]
    print(f"\nstss sync samples: {sync}")
    print("  GOP spacings:", [b-a for a,b in zip(sync, sync[1:])])
