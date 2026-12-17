import cv2, numpy as np, struct, sys

def sharp_trace(path):
    cap = cv2.VideoCapture(path)
    sh = []
    while True:
        ok, f = cap.read()
        if not ok: break
        h, w = f.shape[:2]
        c = f[int(h*0.1):int(h*0.86), int(w*0.2):int(w*0.78)]
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
        sh.append(cv2.Laplacian(g, cv2.CV_64F).var())
    cap.release()
    return np.array(sh)

def vel_trace(path):
    cap = cv2.VideoCapture(path)
    smalls = []
    while True:
        ok, f = cap.read()
        if not ok: break
        smalls.append(cv2.cvtColor(cv2.resize(f,(256,144)), cv2.COLOR_BGR2GRAY).astype(np.float32))
    cap.release()
    n = len(smalls)
    v_pc = np.zeros(n-1)
    for j in range(1, n):
        (dx,dy),_ = cv2.phaseCorrelate(smalls[j-1], smalls[j])
        v_pc[j-1] = np.hypot(dx,dy)*(1280/256)
    # ORB-based velocity (quality-independent)
    orb = cv2.ORB_create(nfeatures=800, scaleFactor=1.2, nlevels=6)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    full = []
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(cv2.resize(f,(640,360)))
    cap.release()
    n = len(frames)
    v_orb = np.zeros(n-1)
    kps_des = []
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        kp, de = orb.detectAndCompute(g, None)
        kps_des.append((kp, de))
    for j in range(1, n):
        kp1, de1 = kps_des[j-1]; kp2, de2 = kps_des[j]
        if de1 is None or de2 is None or len(kp1)<20 or len(kp2)<20:
            v_orb[j-1] = np.nan; continue
        matches = bf.match(de1, de2)
        if len(matches) < 12:
            v_orb[j-1] = np.nan; continue
        dxs = [kp2[m.trainIdx].pt[0]-kp1[m.queryIdx].pt[0] for m in matches]
        dys = [kp2[m.trainIdx].pt[1]-kp1[m.queryIdx].pt[1] for m in matches]
        mdx = np.median(dxs); mdy = np.median(dys)
        v_orb[j-1] = np.hypot(mdx,mdy)*2   # scale 640->1280
    return v_pc, v_orb

def container(path):
    data = open(path,"rb").read()
    out = {}
    j = data.find(b'stts')
    if j>0:
        b=j+4; cnt=struct.unpack('>I',data[b+4:b+8])[0]
        ent=[struct.unpack('>II',data[b+8+e*8:b+16+e*8]) for e in range(min(cnt,10))]
        out['stts']=ent
    j = data.find(b'ctts')
    if j>0:
        b=j+4; cnt=struct.unpack('>I',data[b+4:b+8])[0]
        ent=[struct.unpack('>iI',data[b+8+e*8:b+16+e*8]) for e in range(min(cnt,60))]
        offs=[]
        for c,o in ent: offs.extend([o//512 if False else o]*c)
        out['ctts_first']=offs[:40]
        # detect strict cycle length up to 8
        seq = [o for c,o in ent]
        cyc = None
        for L in range(1,9):
            if len(seq)>=3*L and all(seq[i]==seq[i%L] for i in range(len(seq))):
                cyc = L; break
        out['ctts_cycle']=cyc
    j = data.find(b'stss')
    if j>0:
        b=j+4; cnt=struct.unpack('>I',data[b+4:b+8])[0]
        sync=[struct.unpack('>I',data[b+8+e*4:b+12+e*4])[0] for e in range(min(cnt,40))]
        out['gop']=[b2-a2 for a2,b2 in zip(sync,sync[1:])][:15]
    return out

def report(name, path):
    print(f"\n================ {name} ================")
    sh = sharp_trace(path)
    n = len(sh)
    k=24
    trend = np.convolve(sh, np.ones(k)/k, mode='same')
    d = sh - trend
    rng = np.random.RandomState(0)
    ph = np.arange(n)%4
    means=[d[ph==q].mean() for q in range(4)]
    boot=np.array([[ (d[rng.randint(0,n,n)][ph[rng.randint(0,n,n)]==q]).mean() for q in range(4)] for _ in range(1)])  # placeholder
    boot=[]
    for _ in range(1000):
        idx=rng.randint(0,n,n)
        boot.append([d[idx][ph[idx]==q].mean() for q in range(4)])
    boot=np.array(boot); ci=np.percentile(boot,[2.5,97.5],axis=0)
    rel=[means[q]/sh.mean()*100 for q in range(4)]
    print(f"sharpness mean={sh.mean():.1f}")
    for q in range(4):
        print(f"  phase{q}: {means[q]:+.2f} ({rel[q]:+.1f}% of mean) CI[{ci[0,q]:+.2f},{ci[1,q]:+.2f}]")
    spread = (max(means)-min(means))/sh.mean()*100
    print(f"  phase spread: {spread:.1f}% of mean")
    v_pc, v_orb = vel_trace(path)
    mv = (v_pc>3) & ~np.isnan(v_orb)
    mv2 = mv & (v_orb>1.0)
    r_orb = v_orb[1:]/(v_orb[:-1]+0.1)
    sel = mv2[1:] & mv2[:-1]
    rv = r_orb[sel]
    if len(rv)>20:
        rvz = rv-rv.mean()
        ac=[float(np.mean(rvz[k:]*rvz[:-k])/(rvz.var()+1e-9)) for k in range(1,5)]
        print(f"ORB velocity ratio autocorr lag1-4: {[round(a,2) for a in ac]} (n={len(rv)})")
        for m in [2,4]:
            for q in range(m):
                s = v_orb[(np.arange(len(v_orb))%m)==q]
                s = s[~np.isnan(s)]; s = s[s>1.0]
                if len(s)>10: print(f"  ORB vel mod{m} phase{q}: mean={s.mean():.2f} n={len(s)}")
    else:
        print("ORB: insufficient matches (static scene)")
    print("container:", container(path))

report("SUBJECT hd.mp4", "hd.mp4")
report("SUBJECT sd (user file)", "ssstwitter.com_1797523362935.mp4")
report("CONTROL turkey (real, x264 veryfast)", "ctrl_turkey.mp4")
report("CONTROL pigs (real, x264 veryfast)", "ctrl_pigs.mp4")
