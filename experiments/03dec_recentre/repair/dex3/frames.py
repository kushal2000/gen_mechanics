"""Contact sheet of N evenly spaced frames from a video.   python frames.py in.mp4 out.jpg [N]"""
import sys, cv2, numpy as np
cap = cv2.VideoCapture(sys.argv[1]); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); N = int(sys.argv[3]) if len(sys.argv) > 3 else 12
fr = []
for i in np.linspace(0, n - 1, N).astype(int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, f = cap.read()
    if ok: f = cv2.resize(f, (f.shape[1] * 360 // f.shape[0], 360)); cv2.putText(f, f"t={i}", (8, 24), 0, 0.7, (255, 255, 255), 2); fr.append(f)
while len(fr) % 4: fr.append(np.zeros_like(fr[0]))
cv2.imwrite(sys.argv[2], np.vstack([np.hstack(fr[k:k + 4]) for k in range(0, len(fr), 4)])); print("->", sys.argv[2], n, "frames")
