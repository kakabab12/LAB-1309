#!/bin/bash
# 12/11 넷째: 집게 8점이지만 손가락 끝이 안 움직임 (D)
cd /home/user/smolVLA
D=point_policy/data/cube_to_pad/synth_curl
R=point_policy/runs
.venv/bin/python point_policy/train.py $D/ds_g8f_paper9.npz --out $R/c1211_D_g8fixed_paper9 > $R/c1211_D_g8fixed_paper9.train.log 2>&1 && \
.venv/bin/python point_policy/sim_eval.py $R/c1211_D_g8fixed_paper9/policy.pt --n 50 --out $R/c1211_D_g8fixed_paper9/eval_seed1000.json > $R/c1211_D_g8fixed_paper9.eval.log 2>&1
echo "끝 D $(tail -1 $R/c1211_D_g8fixed_paper9.eval.log)" > $R/run_1211d.done
