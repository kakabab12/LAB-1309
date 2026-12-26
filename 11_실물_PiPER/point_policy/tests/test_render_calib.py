"""render_synth_video.py 가 그린 그림에서 물체가 보정 투영(calib.project) 자리에 있나 (12/27).
시범 첫 장면을 그려, 색으로 찾은 정육면체·판의 가운데와 투영한 윤곽의 가운데를 견준다. 로봇은 숨기고 그린다 (가림·그림자가 색 가운데를 옮김).
LensView 를 빼고 cv_camera 로 바로 그리면 렌즈 보정이 있는 시범에서 10~70 px 어긋나 떨어진다 (--old 로 볼 수 있음).
  .venv/bin/python point_policy/tests/test_render_calib.py [시범 폴더 ...]"""
import sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common
from common import TABLE_Z, load_task
from episode_io import list_episodes, load_meta
from piper_kin import HOME_Q
from render_synth_video import pose, scene
from sim_scene import PiperSim, cv_camera

N, LIMIT = 10, 1.0                      # 폴더마다 시범 수, 허용 px (1280 화면)
OLD = "--old" in sys.argv
folders = [a for a in sys.argv[1:] if not a.startswith("--")] or [
    common.DATA / "cube_to_pad" / n for n in ("synth", "synth_curl", "synth_cam1218_n40")]    # 11/27 (가운데·휨 없음), 12/9, 12/18 보정


def mask(rgb, which):
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    return ((r > 25) & (r > 2 * g) & (r > 2 * b)) if which == "cube" else ((b > 60) & (b > 1.6 * r) & (b > 1.3 * g))


def centroid(poly):
    m = cv2.moments(poly.astype(np.float32)); return np.array([m["m10"], m["m01"]]) / m["m00"], m["m00"]


task = load_task(); h, ps, org = task["cube_size"] / 2, task["pad_size"] / 2, np.asarray(task["desk_origin_robot"])
sq = np.array([(-1, -1), (-1, 1), (1, 1), (1, -1)])
bad = False
for folder in folders:
    err = {}
    for ep in list_episodes(folder)[:N]:
        meta = load_meta(ep); sim, cals, views = scene(meta, task); gt = np.load(ep / "truth.npy")[0]
        if OLD and not hasattr(sim, "old"):
            sim.old = PiperSim(task, cams={f"cam{c}": cv_camera(cals[c], task) for c in range(2)}, offscreen=(max(1920, cals[0].w), max(1080, cals[0].h)))
        s = sim.old if OLD else sim
        s.reset(meta["cube_xy"], meta["pad_xy"], settle=0.0); pose(s, task, gt, HOME_Q.copy())
        cube = np.array([gt[4:7] + [a * h, b * h, z * h] for a, b in sq for z in (-1, 1)])
        pad = np.array([[meta["pad_xy"][0] + a * ps, meta["pad_xy"][1] + b * ps, TABLE_Z + 0.001] for a, b in sq])
        for c in range(2):
            W, H = cals[c].w, cals[c].h
            img = s.render(f"cam{c}", W, H, show=()) if OLD else views[c].render(s, f"cam{c}", show=())
            proj = {n: cals[c].project(P - org) for n, P in (("cube", cube), ("pad", pad))}
            hull = {n: cv2.convexHull(q.astype(np.float32)).reshape(-1, 2) for n, q in proj.items()}
            hidden = cv2.intersectConvexConvex(hull["cube"], hull["pad"])[0] > 0        # 정육면체가 판 모서리를 가린 장면
            for name, q in proj.items():
                poly = hull[name]
                m = mask(img, name); y, x = np.nonzero(m); want, area = centroid(poly)
                inside = (q > 2).all() and (q < [W - 3, H - 3]).all()
                if not inside or (hidden and name == "pad") or abs(m.sum() / area - 1) > 0.04:      # 다 보일 때만 가운데를 견줄 수 있음
                    continue
                err.setdefault((c, name), []).append((np.array([x.mean(), y.mean()]) - want) * 1280 / W)
    print(Path(folder).name)
    for k in ((0, "cube"), (0, "pad"), (1, "cube"), (1, "pad")):
        e = np.array(err.get(k, np.zeros((0, 2))))
        if len(e) < 3:
            print(f"  cam{k[0]} {k[1]:4s} 견줄 수 있는 시범이 {len(e)}개뿐"); bad = True; continue
        far = np.linalg.norm(e, axis=1).max(); bad |= far > LIMIT
        print(f"  cam{k[0]} {k[1]:4s} {len(e):2d}개: 픽셀 − 보정 투영 가운데값 ({np.median(e[:, 0]):+.2f}, {np.median(e[:, 1]):+.2f}) px, 가장 먼 것 {far:.2f} px")
for s in {id(x): x for x in (sim, getattr(sim, "old", sim))}.values():
    s.close()
if bad:
    raise SystemExit("떨어짐")
print("통과")
