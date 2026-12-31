#!/bin/bash
# 12/11 다섯째: E = 손 9점 + 11/27 의 5점 자리에 손가락 끝만 움직임 (seed 0, 1), B 를 seed 1 로 한 번 더
cd /home/user/smolVLA
D=point_policy/data/cube_to_pad/synth_curl
R=point_policy/runs
te() { .venv/bin/python point_policy/train.py $D/$2.npz --out $R/$1 --seed $3 > $R/$1.train.log 2>&1 && \
       .venv/bin/python point_policy/sim_eval.py $R/$1/policy.pt --n 50 --out $R/$1/eval_seed1000.json > $R/$1.eval.log 2>&1
       echo "끝 $1 $(tail -1 $R/$1.eval.log)" >> $R/run_1211e.done; }
rm -f $R/run_1211e.done
te c1211_E_v1m_paper9 ds_v1m_paper9 0 & te c1211_E_v1m_paper9_s1 ds_v1m_paper9 1 & te c1211_B_v1_paper9_s1 ds_v1_paper9 1 &
wait; echo "모두 끝" >> $R/run_1211e.done
