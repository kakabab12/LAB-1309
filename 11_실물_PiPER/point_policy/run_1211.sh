#!/bin/bash
# 12/11 비교: A = 11/27 방식 (v1 점·palm5), B = 손 9점 (v1·paper9), C = 손 9점 + 집게 8점 (gripper8·paper9)
cd /home/user/smolVLA
D=point_policy/data/cube_to_pad/synth_curl
R=point_policy/runs
train_eval() {  # 이름 자료
  .venv/bin/python point_policy/train.py $D/$2.npz --out $R/$1 > $R/$1.train.log 2>&1 && \
  .venv/bin/python point_policy/sim_eval.py $R/$1/policy.pt --n 50 --out $R/$1/eval_seed1000.json > $R/$1.eval.log 2>&1
  echo "끝 $1 $(tail -1 $R/$1.eval.log)" >> $R/run_1211.done
}
rm -f $R/run_1211.done
train_eval c1211_A_v1_palm5 ds_v1_palm5 &
train_eval c1211_B_v1_paper9 ds_v1_paper9 &
train_eval c1211_C_g8_paper9 ds_paper9 &
wait
echo "모두 끝" >> $R/run_1211.done
