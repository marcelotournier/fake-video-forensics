import scipy.io.wavfile as sf
import numpy as np

sr, x = sf.read("audio48.wav")
x = x.astype(np.float64)
if x.ndim > 1: x = x[:,0]
n = len(x); dur = n/sr
print(f"sr={sr} dur={dur:.2f}s peak={np.abs(x).max():.1f}")

# 20ms frames RMS in dB
win = int(sr*0.02); hop = win//2
frames = [x[i:i+win] for i in range(0, n-win, hop)]
rms = np.array([20*np.log10(np.sqrt((f**2).mean())+1e-9) for f in frames])
t = np.arange(len(rms))*hop/sr

# find speech-active vs pause frames
act = rms > (np.percentile(rms, 20) + 12)  # active threshold
print(f"active frames: {act.mean()*100:.1f}%")

# --- pause segments: noise floor before/after speech ---
# detect pauses > 150ms
pauses = []
i = 0
while i < len(act):
    if not act[i]:
        j = i
        while j < len(act) and not act[j]: j += 1
        if (j-i)*hop/sr >= 0.15:
            pauses.append((i, j))
        i = j
    else:
        i += 1
print(f"pauses >=150ms: {len(pauses)}")
for (a,b) in pauses[:12]:
    seg = x[a*hop:b*hop+win]
    # noise floor level & flatness
    rms_p = 20*np.log10(np.sqrt((seg**2).mean())+1e-9)
    # spectral flatness (geometric/arithmetic mean)
    S = np.abs(np.fft.rfft(seg*np.hanning(len(seg)))) + 1e-12
    flat = np.exp(np.log(S).mean()) / S.mean()
    print(f"  pause t={a*hop/sr:5.2f}-{b*hop/sr:5.2f}s dur={ (b-a)*hop/sr:4.2f}s floor={rms_p:5.1f}dB flatness={flat:.3f}")

# --- breath sounds: broadband low-energy bursts right before speech onset ---
# speech onsets
onsets = []
for i in range(1, len(act)):
    if act[i] and not act[i-1]:
        onsets.append(i)
print(f"speech onsets: {len(onsets)}")
breath_like = 0
for oi in onsets:
    pre = x[max(0,(oi-6)*hop):oi*hop+win]   # 120ms before onset
    if len(pre) < 100: continue
    e = np.sqrt((pre**2).mean())
    S = np.abs(np.fft.rfft(pre*np.hanning(len(pre))))+1e-12
    freqs = np.fft.rfftfreq(len(pre), 1/sr)
    hf = S[freqs>2000].sum()/S.sum()
    if e > np.percentile(rms, 30)/20 and hf > 0.3:  # soft broadband noise before speech
        breath_like += 1
print(f"onsets with pre-speech broadband (breath-like) noise: {breath_like}/{len(onsets)}")

# --- reverb tail: decay time after last speech end ---
ends = [i for i in range(1,len(act)) if not act[i] and act[i-1]]
print("speech ends:", len(ends))
for ei in ends[:8]:
    post = x[ei*hop:(ei+20)*hop+win]  # 400ms after
    if len(post) < 1000: continue
    env = np.array([np.sqrt((post[k:k+win]**2).mean()) for k in range(0, len(post)-win, hop)])
    if env[0] > 0:
        drop = 20*np.log10(env[-1]/env[0] + 1e-9)
        print(f"  end t={ei*hop/sr:5.2f}s decay over 400ms: {drop:6.1f} dB {'(abrupt cut)' if drop < -12 else ''}")

# --- spectral centroid trajectory of speech (formant realism proxy) ---
from numpy.fft import rfft
cents = []
for i in range(0, n-win, hop*4):
    seg = x[i:i+win]
    e = np.sqrt((seg**2).mean())
    if e < np.percentile(rms, 35)/20: continue
    S = np.abs(rfft(seg*np.hanning(win))) + 1e-12
    fr = np.fft.rfftfreq(win, 1/sr)
    c = (S*fr).sum()/S.sum()
    cents.append(c)
cents = np.array(cents)
print(f"\nspectral centroid of speech: mean {cents.mean():.0f}Hz std {cents.std():.0f} min {cents.min():.0f} max {cents.max():.0f}")

# --- click/pop detection (concatenation artifacts): isolated single-sample spikes ---
d = np.diff(x)
spikes = np.where(np.abs(d) > 8000)[0]
print(f"large single-sample spikes: {len(spikes)}")
if len(spikes): print("  at t:", np.round(spikes[:20]/sr,3).tolist())
