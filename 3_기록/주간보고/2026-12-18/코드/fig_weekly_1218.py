"""주간보고 12/18 그림 두 장. 12/16 사용자: "관절 수 줄인거랑 사진 이거 써서 주간보고 만들자",
"손 사진은 지금 스탠드 걸려있는거 이걸로 확인해보자".
  1) 그림_손점.png: 스탠드에 단 웹캠(카메라 0) 한 장에서 MediaPipe 가 찾은 두 손의 9점 (손목·엄지·검지).
     12/16 15초 확인 (초당 28장, 418장 모두 두 손 잡힘) 중 0.5초마다 남긴 27장의 24번. 손 둘레만 잘라 얼굴은 없고,
     휴대폰 화면은 흐리게 한 뒤 9점을 다시 그렸다 (사진_스탠드웹캠_손9점.jpg). 원본 장면은 올리지 않는다.
  2) 그림_스탠드.png: 첫 80 cm 카메라 스탠드에 웹캠을 단 사진 (12/16 사용자가 찍어 보낸 것을 스탠드 쪽만 잘라 둔 사진_스탠드.jpg).
슬라이드 글처럼 괄호와 숫자는 넣지 않는다 (80 cm 는 지난주처럼 둠).
  python fig_weekly_1218.py LAB-1309경로   → 같은 날짜 폴더에 그림_손점.png, 그림_스탠드.png  (pillow, matplotlib 글꼴)"""
import sys
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont

LAB = Path(sys.argv[1])
HERE = Path(__file__).resolve().parent.parent
FONT = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), 46)
INK = (31, 35, 40)


def titled(panels, titles, band=120, gap=18):
    """Panels of the same height in one row, a centred one- or two-line title above each."""
    W = sum(p.width for p in panels) + gap * (len(panels) - 1)
    out = Image.new("RGB", (W, panels[0].height + band), "white")
    d = ImageDraw.Draw(out)
    x = 0
    for p, t in zip(panels, titles):
        out.paste(p, (x, band))
        d.multiline_text((x + p.width / 2, band / 2 - 2), t, font=FONT, fill=INK, anchor="mm", align="center", spacing=4)
        x += p.width + gap
    return out


# 1) the nine hand points seen by the stand webcam
hands = Image.open(HERE / "사진_스탠드웹캠_손9점.jpg").convert("RGB")
titled([hands], ["Seen by the stand webcam:\nwrist, thumb and index finger"], band=150).save(HERE / "그림_손점.png")

# 2) the first stand with a webcam on it
photo = Image.open(HERE / "사진_스탠드.jpg").convert("RGB")
titled([photo], ["First 80 cm stand\nwith a webcam"], band=150).save(HERE / "그림_스탠드.png")
print("saved", HERE / "그림_손점.png", HERE / "그림_스탠드.png")
