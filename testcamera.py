import cv2
import time

for index in [0, 1]:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    print(f"Camera {index}: warming up...")
    time.sleep(2)  # cho camera khoi dong
    for _ in range(30):  # doc nhieu frame hon
        ret, frame = cap.read()
    ret, frame = cap.read()
    cap.release()
    if ret and frame is not None:
        cv2.imwrite(f"warmup_{index}.jpg", frame)
        print(f"  -> luu warmup_{index}.jpg  gia tri pixel trung binh: {frame.mean():.1f}")
    else:
        print(f"  -> that bai")