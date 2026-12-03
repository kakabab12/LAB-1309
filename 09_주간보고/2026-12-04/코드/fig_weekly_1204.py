"""주간보고 12/4 그림: 인쇄한 책상 종이(마커 4개) + 카메라 화면에서 마커로 종이를 자동으로 찾은 모습 (가짜 카메라, 사람 없음).
webcam_piper(piper_pair) 폴더에서: .venv/bin/python 코드/fig_weekly_1204.py OUT.png"""
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, ".")
import markers
from paper import find_paper
from test_markers import render

big = cv2.imread("aruco_a4.png", 0)
sheet = cv2.resize(big, (big.shape[1] // 4, big.shape[0] // 4), interpolation=cv2.INTER_AREA)
pos = (0.52, 0.28, 0.53)                                   # 12/3 연구실 카메라 0 자리
frame, _, (R, t, K) = render(sheet, pos, desk=190)
r = find_paper(frame, None, (K, np.zeros(5)))
cal = r[1]
f = frame.copy()
fd = markers.detect(frame)
for i, c in fd.items():
    cv2.polylines(f, [np.round(c).astype(np.int32)], True, (0, 200, 0), 5)
cv2.polylines(f, [np.round(r[0]).astype(np.int32)], True, (0, 140, 255), 4)
cv2.drawMarker(f, tuple(cal.project([[0, 0, 0]])[0].astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 60, 6)
x0, y0 = r[0].min(0) - 120; x1, y1 = r[0].max(0) + 120              # 종이 둘레만 크게
x0, y0 = int(max(0, x0)), int(max(0, y0))
x1, y1 = int(min(f.shape[1], x1)), int(min(f.shape[0], y1))
f = f[y0:y1, x0:x1]

fig, ax = plt.subplots(1, 2, figsize=(16, 5.6), gridspec_kw={"width_ratios": [7016 / 4961, 1.6]})
ax[0].imshow(big, cmap="gray", vmin=0, vmax=255)
ax[0].set_title("Printed desk paper (A4): 4 ArUco markers, + = robot base", fontsize=15)
ax[1].imshow(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
ax[1].set_title("Camera view (simulated): paper found from the markers", fontsize=15)
for a in ax:
    a.set_xticks([]); a.set_yticks([])
ax[1].text(10, f.shape[0] - 14, "green: markers found   orange: paper   red +: robot base",
           color="white", fontsize=12, bbox=dict(facecolor="black", alpha=0.6, pad=4))
ax[1].set_aspect("auto")
plt.tight_layout()
plt.savefig(sys.argv[1], dpi=150)
print("saved", sys.argv[1], "markers", sorted(fd), "cam pos err cm", round(float(np.linalg.norm(cal.cam_pos - np.array(pos))) * 100, 2))
