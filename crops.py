import cv2, numpy as np, os
cap = cv2.VideoCapture("hd.mp4")
frames = []
while True:
    ok, f = cap.read()
    if not ok: break
    frames.append(f)
cap.release()
os.makedirs("cars", exist_ok=True)
os.makedirs("bgperson", exist_ok=True)
# Car region right side (from shimmer2_base: cars ~ x 950-1280, y 120-260)
# Second person in red: earlier seen around x 560-700, y 200-330 (mid frames)
times = [0, 60, 120, 179, 200, 240, 300, 360, 420, 480, 540, 600, 660, 719]
for t in times:
    f = frames[t]
    cars = f[100:280, 900:1280]
    cv2.imwrite(f"cars/cars_{t:04d}.jpg", cv2.resize(cars, (760, 360), interpolation=cv2.INTER_LANCZOS4), [cv2.IMWRITE_JPEG_QUALITY, 95])
    per = f[180:360, 500:760]
    cv2.imwrite(f"bgperson/person_{t:04d}.jpg", cv2.resize(per, (520, 360), interpolation=cv2.INTER_LANCZOS4), [cv2.IMWRITE_JPEG_QUALITY, 95])
print("saved", len(times), "crops each")
