#!/bin/bash
# 12/27: 가짜 영상과 2D 참값의 카메라 식을 맞춘 뒤 (render_synth_video.py, sim_scene.LensView) 물체 점 따라가기와 학습을 다시 잰다.
# 시범 40개의 움직임은 셋 다 같다. synth_video40 = 11/27 보정 (가운데·휨 없음), _1227_old = 12/9 보정 + 옛 렌더러, _1227 = 12/9 보정 + 고친 렌더러.
# 영상은 먼저 그려 둔다: render_synth_video.py data/cube_to_pad/synth_curl --n 40 --click-all --jobs 3 --out data/cube_to_pad/synth_video40_1227
# (_1227_old 는 고치기 전 렌더러 runs/before_1227/render_synth_video.py 로 그렸다. 대조 synth_video20_1227_ctrl = 11/27 보정 + 고친 렌더러, 시범 20개)
cd /home/user/smolVLA
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
P=.venv/bin/python; D=point_policy/data/cube_to_pad; R=point_policy/runs/v1227
rm -f $R/done.txt
while systemctl --user is-active -q pp-render-old || systemctl --user is-active -q pp-render-new; do sleep 5; done
echo "$(date +%T) 렌더 끝" >> $R/done.txt
# 1) 따라가기: 폴더마다 반으로 나눠 (한 번에 3.6 GB 라 두 개까지) 돌린다
split() {  # 폴더 → shards/폴더_0, _1 (시범은 바로가기, annotations 는 그 시범 것만)
$P - "$1" <<'PY'
import json, shutil, sys
from pathlib import Path
src = Path("point_policy/data/cube_to_pad").resolve() / sys.argv[1]; ann = json.loads((src / "annotations.json").read_text())
eps = sorted(p.name for p in src.glob("ep_*"))
for i in range(2):
    d = Path("point_policy/runs/v1227/shards") / f"{sys.argv[1]}_{i}"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    mine = eps[i::2]; [(d / e).symlink_to(src / e) for e in mine]
    (d / "annotations.json").write_text(json.dumps({**ann, "reference": mine[0], "episodes": {e: ann["episodes"][e] for e in mine}}))
PY
}
trk() { $P point_policy/object_points.py $R/shards/$1 --redo > $R/track_$1.log 2>&1 || echo "따라가기 실패 $1" >> $R/done.txt; }
split synth_video40_1227; split synth_video40_1227_old
( trk synth_video40_1227_0; trk synth_video40_1227_old_0 ) & ( trk synth_video40_1227_1; trk synth_video40_1227_old_1 ) & wait
$P point_policy/check_tracking.py $D/synth_video40 $D/synth_video40_1227_old $D/synth_video40_1227 --out $R/tracking.json > $R/tracking.txt 2>&1
echo "$(date +%T) 따라가기 끝" >> $R/done.txt
# 2) 학습 자료: p5 = 11/27 방식 (손 21점, 점 5개 고정), v1m = 지금 기본
for f in synth_video40 synth_video40_1227_old synth_video40_1227; do
  $P point_policy/build_dataset.py $D/$f --points v1 --rot palm5 --out $R/$f.p5.npz > $R/$f.p5.log 2>&1 &
  $P point_policy/build_dataset.py $D/$f --out $R/$f.v1m.npz > $R/$f.v1m.log 2>&1 &
done; wait
echo "$(date +%T) 자료 끝" >> $R/done.txt
# 3) 학습 + 처음 보는 자리 50장면, 세 줄로
te() {  # 자료 이름 seed
  O=$R/$1_s$2; mkdir -p $O
  $P point_policy/train.py $R/$1.npz --out $O --seed $2 > $O/train.log 2>&1 && \
  $P point_policy/sim_eval.py $O/policy.pt --n 50 --out $O/eval.json > $O/eval.log 2>&1
  echo "$(date +%T) $1 s$2 $(tail -1 $O/eval.log)" >> $R/done.txt
}
( te synth_video40.p5 0; te synth_video40_1227.v1m 1; te synth_video40_1227_old.p5 0 ) &
( te synth_video40_1227.p5 0; te synth_video40_1227_old.v1m 0; te synth_video40_1227.p5 1 ) &
( te synth_video40_1227.v1m 0; te synth_video40_1227_old.v1m 1 ) &
wait; echo "$(date +%T) 모두 끝" >> $R/done.txt
