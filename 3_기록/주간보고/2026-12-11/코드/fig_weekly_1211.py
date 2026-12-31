"""주간보고 12/11 그림 (사람 없음). 12/10 사용자: "gif 로 보여주고, 3D 프린트 출력 중인 건 내가 보낸 사진으로".
한 줄에 세 칸, 움직이는 GIF 한 장 + 마지막 장면 PNG 한 장:
  1) 웹캠 두 대가 찾은 두 손 21점 (12/9 기록을 다시 그린 GIF 의 아래 칸, 점과 선만. 웹캠 사진은 저장하지 않음)
  2) 사람 두 손으로 시뮬 PiPER 두 대를 조종해 큐브 두 개를 판 위에 옮기는 장면 (같은 GIF, 2배 빠르게)
  3) 3D 프린터 화면 사진 두 장 (12/10 사용자가 찍어 보낸 것, 화면만 잘라 둠: 사진_출력중_받침.jpg, 사진_출력중_기둥.jpg)
GIF 의 한글 제목 줄과 작은 칸 이름표는 잘라 낸다.
  python fig_weekly_1211.py LAB-1309경로 그림_이번주   → 그림_이번주.gif, 그림_이번주.png  (pillow, numpy, matplotlib 글꼴)"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LAB, OUT = sys.argv[1], sys.argv[2]
HERE = Path(__file__).resolve().parent.parent
GIF = f"{LAB}/2_PiPER_로봇팔/2_팔2대_조종/img/팔2대_두손조종_1209_4k.gif"
FONT = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), 34)
H, TITLE, GAP, WIDTH = 600, 92, 18, 1600


def crop(im, box):
    w, h = im.size
    x0, y0, x1, y1 = box
    return im.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))


def fit(im, h):
    return im.resize((round(im.width * h / im.height), h), Image.LANCZOS)


def stack(ims, axis, gap=10):
    if axis == 0:
        out = Image.new("RGB", (ims[0].width, sum(i.height for i in ims) + gap * (len(ims) - 1)), "white")
        y = 0
        for i in ims:
            out.paste(i, (0, y)); y += i.height + gap
    else:
        out = Image.new("RGB", (sum(i.width for i in ims) + gap * (len(ims) - 1), ims[0].height), "white")
        x = 0
        for i in ims:
            out.paste(i, (x, 0)); x += i.width + gap
    return out


photos = fit(stack([fit(Image.open(HERE / n).convert("RGB"), 1000) for n in ("사진_출력중_받침.jpg", "사진_출력중_기둥.jpg")], 1, 20), H)
titles = ["Hands found\nby two webcams", "Two arms moved two cubes\nin simulation", "80 cm camera stand\n3D-printing now"]


def compose(fr):
    hands = fit(stack([crop(fr, (0.0135, 0.787, 0.180, 0.977)), crop(fr, (0.1955, 0.787, 0.362, 0.977))], 0, 16), H)
    scene = fit(crop(fr, (0.15, 0.10, 0.85, 0.72)), H)
    panels = [hands, scene, photos]
    W = sum(p.width for p in panels) + GAP * 2
    out = Image.new("RGB", (W, H + TITLE), "white")
    d = ImageDraw.Draw(out)
    x = 0
    for p, t in zip(panels, titles):
        out.paste(p, (x, TITLE))
        d.multiline_text((x + p.width / 2, TITLE / 2 - 2), t, font=FONT, fill=(31, 35, 40), anchor="mm", align="center", spacing=4)
        x += p.width + GAP
    return out.resize((WIDTH, round(out.height * WIDTH / out.width)), Image.LANCZOS)


src = Image.open(GIF)
frames, durs = [], []
for k in range(src.n_frames):
    src.seek(k)
    frames.append(compose(src.convert("RGB")))
    durs.append(src.info.get("duration", 200))
# one palette for every frame (no colour flicker), made from a mosaic of frames spread over the clip
mosaic = stack([frames[k] for k in np.linspace(0, len(frames) - 1, 6).astype(int)], 0, 0)
pal = mosaic.quantize(colors=256, method=Image.Quantize.FASTOCTREE)
q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
q[0].save(OUT + ".gif", save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=False, disposal=1)
frames[-1].save(OUT + ".png")
print("saved", OUT + ".gif", len(q), "frames", frames[0].size, "and", OUT + ".png")
