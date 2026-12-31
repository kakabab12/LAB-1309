#!/bin/bash
# 12/11 셋째: 학습 seed 1 로 한 번 더 (A, C) — 운 차이 보기
cd /home/user/smolVLA
D=point_policy/data/cube_to_pad/synth_curl
R=point_policy/runs
te() { .venv/bin/python point_policy/train.py $D/$2.npz --out $R/$1 --seed 1 > $R/$1.train.log 2>&1 && \
       .venv/bin/python point_policy/sim_eval.py $R/$1/policy.pt --n 50 --out $R/$1/eval_seed1000.json > $R/$1.eval.log 2>&1
       echo "끝 $1 $(tail -1 $R/$1.eval.log)" >> $R/run_1211c.done; }
rm -f $R/run_1211c.done
te c1211_A_v1_palm5_s1 ds_v1_palm5 & te c1211_C_g8_paper9_s1 ds_paper9 &
wait; echo "모두 끝" >> $R/run_1211c.done
