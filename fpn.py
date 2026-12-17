import cv2, numpy as np

def fpn_test(path, win=(179, 227), crop=None):
    cap = cv2.VideoCapture(path)
    frames = []
    i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        if win[0] <= i < win[1]:
            frames.append(f)
        i += 1
        if i >= win[1]: break
    cap.release()
    if crop:
        frames = [f[crop[1]:crop[3], crop[0]:crop[2]] for f in frames]
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
    ref = grays[len(grays)//2]
    aligned = []
    for g in grays:
        try:
            (_, w) = cv2.findTransformECC(ref, g, np.eye(2,3,dtype=np.float32),
                                          cv2.MOTION_EUCLIDEAN, (cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 80, 1e-6),
                                          None, 5)
        except cv2.error:
            w = np.eye(2,3,dtype=np.float32)
        aligned.append(cv2.warpAffine(g, w, (g.shape[1], g.shape[0]), borderMode=cv2.BORDER_REPLICATE))
    stack = np.stack(aligned)
    mean_img = stack.mean(axis=0)
    resid = stack - mean_img
    # per-pixel noise temporal autocorrelation at lags 1..8
    m0 = resid.std()
    print(f"residual noise std: {m0:.2f}")
    print("noise temporal autocorr by lag:")
    for L in range(1, 9):
        a = resid[:-L].ravel(); b = resid[L:].ravel()
        c = np.corrcoef(a, b)[0,1]
        print(f"  lag {L}: {c:+.3f}")
    # per-pixel mean pattern (FPN) significance: variance of per-pixel means vs noise
    pm = resid.mean(axis=0)
    print(f"per-pixel temporal-mean (FPN map) std: {pm.std():.3f}  (expect ~noise/sqrt(N)={m0/np.sqrt(len(stack)):.3f} if no FPN)")
    return m0

print("=== video under test (still window 7.5-9.5s) ===")
fpn_test("hd.mp4")
