"""주간보고 12/31 그림 두 장. 12/30 사용자: "3d 프린트도 연구실에 설치했다고 하고 / next에 초록 블럭 노란판으로 실물 시험 해볼거다 해보자".
  1) 그림_프린터.png: 연구실에 설치한 3D 프린터가 초록 블록을 출력하는 사진 (사용자가 찍음).
     프린터 쪽만 자르고 새 그림으로 저장해서 찍은 위치 정보는 남지 않는다.
  2) 그림_다음시험.gif: 다음에 실물로 할 일을 시뮬레이션으로 그린 것. 가짜 손 시범으로 배운 Point Policy 가
     물체 자리의 참값을 받아 움직인다 (seed 1000, 12/27 정책). 색만 출력물과 같게 바꿨고 움직임은 그대로다.
  .venv/bin/python fig_weekly_1231.py 사진.jpg     (/home/user/smolVLA/.venv, MUJOCO_GL=egl)"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

OUT = Path(__file__).resolve().parent.parent
PP = Path("/home/user/smolVLA/point_policy")
TTF = str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf")
INK = (31, 35, 40)


def titled(im, title, size, band):
    out = Image.new("RGB", (im.width, im.height + band), "white")
    out.paste(im, (0, band))
    ImageDraw.Draw(out).multiline_text((im.width / 2, band / 2 - 2), title, font=ImageFont.truetype(TTF, size), fill=INK,
                                       anchor="mm", align="center", spacing=4)
    return out


# 1) the printer
im = ImageOps.exif_transpose(Image.open(sys.argv[1])).convert("RGB")
im = im.crop((0, 1080, 3650, 5000)).resize((1095, 1176), Image.LANCZOS)
titled(im, "New 3D printer in our lab", 66, 110).save(OUT / "그림_프린터.png")

# 2) the next task, drawn in simulation by the trained policy
sys.path.insert(0, str(PP))
import os
os.chdir(PP)
from sim_eval import Runner, run_episode
from sim_scene import PiperSim, sample_layout
CKPT = "runs/v1227/synth_video40_1227.v1m_s0/policy.pt"
run = Runner(CKPT, m=0.1, ta=0, noise_seed=0)
task = run.cfg["task"]
sim = PiperSim(task)
sim.model.geom("cube_geom").rgba[:] = [0.05, 0.42, 0.30, 1]
sim.model.geom("pad_geom").rgba[:] = [1.0, 0.78, 0.05, 1]
frames, move0 = [], sim.move


def move(q, closed, dur):  # one picture every half step (12 per second)
    a = sim.q_target.copy()
    move0(a + 0.5 * (np.asarray(q) - a), closed, dur / 2)
    frames.append(sim.render("close", 960, 640))
    move0(q, closed, dur / 2)
    frames.append(sim.render("close", 960, 640))


sim.move = move
rng = np.random.default_rng(1000)
for e in range(8):
    cube, pad = sample_layout(task, rng)
    frames.clear()
    r = run_episode(sim, run, task, cube, pad)
    print(e, r["success"], r["seconds"], np.round(cube, 2), np.round(pad, 2), len(frames), flush=True)
    if r["success"] and cube[1] * pad[1] < 0 and abs(cube[1] - pad[1]) > 0.12:   # block and pad on different sides, easy to see
        break
F = [titled(Image.fromarray(f).crop((160, 0, 800, 520)), "Next task, shown in simulation", 29, 49) for f in frames]
F += [F[-1]] * 12
P = [f.quantize(128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in F]
P[0].save(OUT / "그림_다음시험.gif", save_all=True, append_images=P[1:], duration=83, loop=0, optimize=True)
F[len(frames) // 2].save(OUT / "그림_다음시험_한장면.png")
print("saved", (OUT / "그림_다음시험.gif").stat().st_size // 1024, "KB")
