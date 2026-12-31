#!/bin/bash
# 12/11 둘째: 같은 정책, 점 → 위치를 집게 끝 가운데 점에서 (--pos-from center)
cd /home/user/smolVLA
R=point_policy/runs
ev() { .venv/bin/python point_policy/sim_eval.py $R/$1/policy.pt --n 50 --pos-from center --out $R/$1/eval_seed1000_center.json > $R/$1.eval_center.log 2>&1; echo "끝 $1 $(tail -1 $R/$1.eval_center.log)" >> $R/run_1211b.done; }
rm -f $R/run_1211b.done
ev c1211_A_v1_palm5 & ev c1211_B_v1_paper9 & ev c1211_C_g8_paper9 &
wait; echo "모두 끝" >> $R/run_1211b.done
