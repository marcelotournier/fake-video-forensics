import cv2, os
cap = cv2.VideoCapture("ssstwitter.com_1797523362935.mp4")
os.makedirs("faces", exist_ok=True)
targets = [0, 45, 90, 135, 225, 270, 315, 360, 405, 450, 495, 540, 585, 630, 675, 719]
frames = {}
i = 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    if i in targets:
        frames[i] = f
    i += 1
cap.release()

h, w = 360, 640
# Face in these shots sits roughly x 150-420, y 10-180; crop generously and upscale
for idx in targets:
    f = frames[idx]
    crop = f[0:220, 120:460]
    crop = cv2.resize(crop, ((460-120)*3, 220*3), interpolation=cv2.INTER_LANCZOS4)
    cv2.imwrite(f"faces/face_{idx:04d}.jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
print("done")
