"""가짜 영상에서 따라간 물체 점(objects2d.npz)이 참값과 얼마나 다른가 (12/27, README 의 '물체 점 따라가기' 숫자).

참값 3D 는 truth.npy (정육면체 윗면 가운데)와 meta.json 의 판 자리. 따라간 두 화면 점은 build_dataset 과 같은 식으로 삼각측량한다.
시범마다 모든 장면 오차의 가운데값을 내고, 그 가운데값들의 가운데를 대표 숫자로 쓴다.
영상이 보정과 어긋나도 이 숫자는 크게 나빠지지 않는다: 점이 물체의 다른 곳에 찍힐 뿐 물체를 따라가기 때문이다 (12/27: 옆면에 찍히자
집게에 덜 가려 오히려 작게 나옴). 그래서 숫자를 믿기 전에 tests/test_render_calib.py 로 영상과 보정이 맞는지 먼저 본다.

  .venv/bin/python point_policy/check_tracking.py point_policy/data/cube_to_pad/synth_video40 [더 많은 폴더]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from common import TABLE_Z, load_task
from episode_io import flat_px, list_episodes, load_meta, proj_matrices
from geometry import triangulate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--task", default=None)
    ap.add_argument("--out", default=None, help="시범마다 숫자를 남길 json")
    a = ap.parse_args()
    task = load_task(a.task)
    org, h = np.asarray(task["desk_origin_robot"]), task["cube_size"] / 2
    result = {}
    for folder in a.folders:
        rows = []
        for ep in list_episodes(folder):
            meta, gt = load_meta(ep), np.load(ep / "truth.npy")
            o = np.load(ep / "objects2d.npz")
            T = len(o["cam0"])
            A, B = flat_px(meta, [o["cam0"], o["cam1"]])
            X, _ = triangulate(proj_matrices(meta), [A.reshape(-1, 2), B.reshape(-1, 2)])
            true = np.stack([gt[:T, 4:7] + [0, 0, h], np.tile([*meta["pad_xy"], TABLE_Z], (T, 1))], 1)
            e = 1000 * np.linalg.norm(X.reshape(T, 2, 3) + org - true, axis=2)
            rows.append({"ep": ep.name, "median_mm": np.median(e, 0).round(2).tolist(), "p90_mm": np.percentile(e, 90, axis=0).round(1).tolist(),
                         "max_mm": e.max(0).round(1).tolist(), "first_mm": e[0].round(1).tolist()})
        med, mx, first = (np.array([r[k] for r in rows]) for k in ("median_mm", "max_mm", "first_mm"))
        s = {"n": len(rows), "median_mm": np.median(med, 0).round(1).tolist(), "first_mm": np.median(first, 0).round(1).tolist(),
             "over_5cm": (mx > 50).sum(0).tolist(), "over_5cm_any": int((mx > 50).any(1).sum())}
        result[Path(folder).name] = {"summary": s, "episodes": rows}
        print(f"{Path(folder).name}: 시범 {len(rows)}개")
        for k, name in enumerate(("정육면체", "판")):
            print(f"  {name}: 가운데값의 가운데 {s['median_mm'][k]} mm, 첫 장면 {s['first_mm'][k]} mm, 한때 5 cm 넘게 튄 시범 {s['over_5cm'][k]}개")
        print(f"  둘 중 하나라도 5 cm 넘게 튄 시범 {s['over_5cm_any']}개")
    if a.out:
        Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
