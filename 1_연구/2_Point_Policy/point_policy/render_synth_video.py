"""물체 점 따라가기(object_points.py) 시험용: 가짜 시범을 두 '진짜 카메라 자리'에서 본 영상으로 그린다 (2026-11-27).

시뮬에서 손 대신 PiPER 집게가 같은 길로 움직이고 정육면체가 따라 움직인다 (손은 MediaPipe 가 못 찾으니 물체 점 시험에만 씀).
카메라는 시범 meta.json 의 보정 두 개 그대로: 자리·초점거리·치우친 가운데·렌즈 휨 (sim_scene.LensView).
12/27 전에는 가운데와 휨을 빼고 그려서, 렌즈 보정이 들어간 시범(12/9 부터)에서는 영상과 참값이 최대 43 px 어긋났다.
기준 시범의 첫 장면 점은 참값 + 1.5 px 잡음을 '사람이 찍은 것'으로 넣는다 (annotations.json).
참값 화면 위치는 objects2d_true.npz 로 남겨, object_points.py 가 낸 objects2d.npz 와 비교한다 (check_tracking.py).
영상과 참값이 맞는지는 tests/test_render_calib.py 로 확인한다.

  ~/smolVLA/.venv/bin/python point_policy/render_synth_video.py point_policy/data/cube_to_pad/synth --n 6 --out point_policy/data/cube_to_pad/synth_video
"""
import argparse
import json
import multiprocessing as mp
import shutil
from pathlib import Path

import cv2
import mujoco
import numpy as np

from common import TABLE_Z, load_task
from episode_io import calibs, list_episodes, load_meta, save_meta
from piper_kin import DOWN, HOME_Q
from sim_scene import LensView, PiperSim

_SIM = {}                                           # 프로세스마다 하나: 보정이 같으면 시뮬 장면을 다시 쓴다


def scene(meta, task):
    key = json.dumps(meta["calib"], sort_keys=True)
    if _SIM.get("key") != key:
        if "sim" in _SIM:
            _SIM["sim"].close()
        cals = calibs(meta)
        views = [LensView(c, task) for c in cals]
        big = tuple(max(v.size[i] for v in views) for i in range(2))
        _SIM.update(key=key, cals=cals, views=views,
                    sim=PiperSim(task, cams={f"cam{c}": views[c].cam for c in range(2)}, offscreen=big))
    return _SIM["sim"], _SIM["cals"], _SIM["views"]


def pose(sim, task, row, q):
    """참값 한 줄(집기점 3·손가락 사이 1·정육면체 가운데 3)대로 집게와 정육면체를 놓는다. 돌려줌: 관절 (다음 장면의 시작값)."""
    d = sim.data
    q = sim.kin.ik(row[:3], DOWN, q, iters=40)
    d.qpos[sim.jq] = q
    wdt = float(np.clip(row[3] - 0.012, 0.0, 0.07)) / 2
    d.qpos[sim.fq] = [wdt, -wdt]
    a = sim.cube_qadr
    d.qpos[a:a + 3] = row[4:7]
    d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(sim.model, d)
    return q


def render_episode(job):
    ep, dst, task = job
    meta = load_meta(ep)
    sim, cals, views = scene(meta, task)
    gt = np.load(ep / "truth.npy")
    dst.mkdir()
    for f in ("hands2d.npz", "times.npy", "truth.npy"):
        shutil.copy(ep / f, dst / f)
    save_meta(dst, {**meta, "source": "synthetic_render"})
    sim.reset(meta["cube_xy"], meta["pad_xy"], settle=0.0)
    writers = [cv2.VideoWriter(str(dst / f"cam{c}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), meta["fps"], (cals[c].w, cals[c].h))
               for c in range(2)]
    origin, h = np.asarray(task["desk_origin_robot"]), task["cube_size"] / 2
    q = HOME_Q.copy()
    true2d = [[], []]
    for row in gt:
        q = pose(sim, task, row, q)
        O = np.array([row[4:7] + [0, 0, h], [meta["pad_xy"][0], meta["pad_xy"][1], TABLE_Z]])
        for c in range(2):
            writers[c].write(cv2.cvtColor(views[c].render(sim, f"cam{c}"), cv2.COLOR_RGB2BGR))
            true2d[c].append(cals[c].project(O - origin))
    for w_ in writers:
        w_.release()
    np.savez_compressed(dst / "objects2d_true.npz", cam0=np.array(true2d[0]), cam1=np.array(true2d[1]))
    print(dst.name, len(gt), "장", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--task", default=None)
    ap.add_argument("--click-px", type=float, default=1.5)
    ap.add_argument("--click-all", action="store_true", help="모든 시범 첫 장면을 '직접 찍은 것'으로 (참값 + 잡음)")
    ap.add_argument("--jobs", type=int, default=1, help="한꺼번에 그릴 시범 수 (하나마다 그래픽카드도 조금 씀, 4 까지)")
    a = ap.parse_args()
    task = load_task(a.task)
    eps = list_episodes(a.src)[:a.n]
    out = Path(a.out)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    rng = np.random.default_rng(5)
    jobs = [(ep, out / ep.name, task) for ep in eps]
    if a.jobs > 1:
        with mp.get_context("spawn").Pool(a.jobs) as pool:
            pool.map(render_episode, jobs, chunksize=1)
    else:
        for j in jobs:
            render_episode(j)
    ref = eps[0].name
    t0 = np.load(out / ref / "objects2d_true.npz")
    clicked = [e.name for e in eps] if a.click_all else [ref]
    ann = {"names": [op["name"] for op in task["object_points"]], "reference": ref, "episodes": {},
           "note": "가짜: 참값 + 잡음을 사람이 찍은 점으로"}
    for name in clicked:
        tt = np.load(out / name / "objects2d_true.npz")
        ann["episodes"][name] = {f"cam{c}": (tt[f"cam{c}"][0] + rng.normal(0, a.click_px, (2, 2))).tolist() for c in range(2)}
    (out / "annotations.json").write_text(json.dumps(ann, indent=1), encoding="utf-8")
    # 첫 장면에 참값 점을 그린 그림 (카메라 자리가 맞는지 눈으로)
    for c in range(2):
        cap = cv2.VideoCapture(str(out / ref / f"cam{c}.avi"))
        _, f = cap.read()
        cap.release()
        for p in t0[f"cam{c}"][0]:
            cv2.drawMarker(f, (int(p[0]), int(p[1])), (0, 255, 0), cv2.MARKER_CROSS, 30, 3)
        cv2.imwrite(str(out / f"check_cam{c}.jpg"), f)
    if "sim" in _SIM:
        _SIM["sim"].close()


if __name__ == "__main__":
    main()
