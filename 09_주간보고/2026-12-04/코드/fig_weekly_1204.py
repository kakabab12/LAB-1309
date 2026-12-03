"""주간보고 12/4 그림 세 칸 (사람 없음):
  1) Point Policy (11/27): pp_sim_4k.gif 의 한 장면 (가짜 손 시범으로 배운 정책이 처음 보는 자리에서 정육면체를 집음)
  2) 로봇팔 2대 (12/1): 시뮬_팔2대_4k.gif 의 한 장면 (두 팔이 막대를 같이 듦)
  3) QR 코드 같은 마커 (12/3): 가짜 카메라 화면에서 마커로 종이를 찾은 모습
GIF 위쪽의 한글 제목 줄과 손목 카메라 작은 화면은 잘라 낸다.
webcam_piper(piper_pair) 폴더에서: .venv/bin/python 코드/fig_weekly_1204.py LAB-1309경로 OUT.png"""
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, ".")
import markers
from paper import find_paper
from test_markers import render

LAB, OUT = sys.argv[1], sys.argv[2]


def gif_frame(path, k, box):
    im = Image.open(path)
    im.seek(k)
    w, h = im.size
    x0, y0, x1, y1 = box
    return np.asarray(im.convert("RGB").crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))))


pp = gif_frame(f"{LAB}/11_실물_PiPER/point_policy/img/pp_sim_4k.gif", 24, (0.22, 0.10, 0.78, 0.84))
pair = gif_frame(f"{LAB}/13_PiPER_팔2대_조종/img/시뮬_팔2대_4k.gif", 62, (0.20, 0.10, 0.80, 0.75))

big = cv2.imread("aruco_a4.png", 0)
sheet = cv2.resize(big, (big.shape[1] // 4, big.shape[0] // 4), interpolation=cv2.INTER_AREA)
frame, _, (R, t, K) = render(sheet, (0.52, 0.28, 0.53), desk=190)
r = find_paper(frame, None, (K, np.zeros(5)))
f = frame.copy()
for c in markers.detect(frame).values():
    cv2.polylines(f, [np.round(c).astype(np.int32)], True, (0, 200, 0), 5)
cv2.polylines(f, [np.round(r[0]).astype(np.int32)], True, (0, 140, 255), 4)
cv2.drawMarker(f, tuple(r[1].project([[0, 0, 0]])[0].astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 60, 6)
x0, y0 = r[0].min(0) - 110
x1, y1 = r[0].max(0) + 110
mk = cv2.cvtColor(f[int(max(0, y0)):int(y1), int(max(0, x0)):int(x1)], cv2.COLOR_BGR2RGB)

panels = [(pp, "Point Policy (simulation)\n47 of 50 at new positions"),
          (pair, "Two arms (simulation)\nleft hand → left arm, right hand → right arm"),
          (mk, "QR-code-like markers (ArUco)\npaper found automatically")]
fig, ax = plt.subplots(1, 3, figsize=(18, 5.4), gridspec_kw={"width_ratios": [p.shape[1] / p.shape[0] for p, _ in panels]})
for a, (img, title) in zip(ax, panels):
    a.imshow(img)
    a.set_title(title, fontsize=17)
    a.set_xticks([]); a.set_yticks([])
plt.tight_layout()
plt.savefig(OUT, dpi=130, bbox_inches="tight", pad_inches=0.05)
print("saved", OUT)
