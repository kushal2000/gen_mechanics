"""XHand repair: 6 evenly spaced frames of a clip tiled 3 x 2.   .venv_isaacsim/bin/python frames.py <clip.mp4> <out.jpg>"""
import sys
import cv2, numpy as np
cap = cv2.VideoCapture(sys.argv[1]); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); F = []
for i in np.linspace(0, n - 1, 8)[1:7].astype(int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, f = cap.read()
    if ok: F.append(f)
cv2.imwrite(sys.argv[2], np.vstack([np.hstack(F[:3]), np.hstack(F[3:6])])); print("->", sys.argv[2])
