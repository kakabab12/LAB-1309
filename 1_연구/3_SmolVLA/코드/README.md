<!-- readme-header:start (assets/readme/build.py 가 만듦) -->

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../../../assets/readme/libero_code_m_dark.svg">
  <source media="(max-width: 600px)" srcset="../../../assets/readme/libero_code_m_light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../../../assets/readme/libero_code_dark.svg">
  <img src="../../../assets/readme/libero_code_light.svg" width="100%" alt="SmolVLA 실험 코드. 연구실 PC 의 코드를 그대로 옮긴 것이라, 학습한 모델이 있어야 돌아갑니다">
</picture></p>

<p align="center"><sub><a href="../../../README.md">KMU CVPR LAB-1309</a> / <a href="../../README.md">연구</a> / <a href="../README.md">SmolVLA</a> / <b>SmolVLA 실험 코드</b><br>
이전: <a href="../LIBERO_실험/README.md">LIBERO 전환 실험</a></sub></p>

<!-- readme-header:end -->

여기 있는 파일은 **연구실 PC `~/smolVLA/` 에 있는 실제 실험 코드의 사본**입니다.

> [!IMPORTANT]
> 내려받기만 해서는 돌아가지 않습니다. 학습한 모델, 시범 데이터, PiPER 로봇 모델 파일(`robot_full.xml` 과 메시)이 이 저장소에 없습니다. LeRobot 과 LIBERO 도 따로 설치해야 합니다.
> 12월에 만든 작업 스택 코드도 아직 올리지 않았습니다. 여기 있는 것은 12/23 까지의 사본입니다.

실물 팔에 잇는 코드는 [real_piper](real_piper/README.md) 에 있습니다. 다른 PC 에서 이어서 하려면 이 폴더를 통째로 복사합니다.

```bash
git clone https://github.com/kakabab12/KMU-CVPR-LAB-1309.git
cp -r LAB-1309/1_연구/3_SmolVLA/코드/* ~/smolVLA/
chmod +x ~/smolVLA/*.sh
```

환경 설치와 사용법은 **[이어받기.md](../문서/이어받기.md)** 를 보세요.

주의: 사본이라 연구실 PC 쪽이 더 최신일 수 있습니다. 실험을 돌리기 전에
`~/smolVLA/` 쪽과 날짜를 비교해 보세요.

## 무엇을 돌릴 때 무엇을 쓰나

### 전환 실험 (본체)

| 파일 | 내용 |
|---|---|
| **`switch_experiment.py`** | 모든 전환 전략이 들어 있는 본체. 대부분의 실험이 이걸 부릅니다 |

```bash
.venv/bin/python switch_experiment.py --task-a 8 --task-b 7 \
  --switch-at grasp:3 --strategy flush --episodes 10 --out outputs/switch
```

주요 옵션

| 옵션 | 뜻 |
|---|---|
| `--task-a` / `--task-b` | 원래 하던 일 / 새로 시킨 일 (태스크 번호는 [이어받기.md](../문서/이어받기.md) 7-3) |
| `--switch-at grasp:3` | 물체를 쥐고 3스텝 뒤에 지시를 바꿈 |
| `--strategy flush` | 남은 동작을 버리고 즉시 새 지시로 (기준선) |
| `--cfg-w 1.5` | **지시문 증폭.** 1.0 이면 원본과 완전히 같음 |
| `--instr-repeat 3` | **지시문을 3번 반복해 넣음** (대안 증폭) |
| `--episodes 10` | 반복 횟수 |

주의: `--strategy retreat` / `ret_pos` / `ret_rot` 는 **초기 자세로 되돌리므로 제약 위반**입니다.
상한을 재는 용도로만 쓰세요.

### 조종 가능성(CMI) 측정

| 파일 | 내용 |
|---|---|
| `steerability.py` | CMI 측정 — **같은 상태에서 지시문만 바꿔** 동작이 얼마나 달라지는지 |
| `analyze_steer.py` | 결과 표·그래프 |
| `compare_steer.py` | 여러 조건(증폭 켬/끔)의 CMI 비교 |
| `cmi_curve.py` | CMI 시간 곡선 — 귀가 언제 닫히고 열리는가 |
| `pair_steer.py` | 쌍별 조종 가능성이 성공률을 예측하는가 |

```bash
.venv/bin/python steerability.py --tasks 8 4 1 2 --episodes 5 --k 8 --out outputs/steerability
.venv/bin/python analyze_steer.py
```

### 지시문 증폭 (새 방법)

| 파일 | 내용 |
|---|---|
| `instr_cfg.py` | 구현 — 이전 지시를 **음의 조건**으로 써서 새 지시를 키움 |
| `test_cfg_identity.py` | **항등 검사** — w=1 에서 원본과 비트 단위로 같은지 |
| `analyze_cfg.py` | 평가 — 성공률 **+ jerk(자연스러움)** 를 항상 같이 |

> `test_cfg_identity.py` 는 **새 방법을 만들 때의 본보기**입니다.
> 파라미터를 중립값으로 두면 원본과 같아야 합니다. 안 그러면 나중에 나오는 차이가
> 효과인지 버그인지 알 수 없습니다. 실제로 첫 구현에 상쇄 오차가 있었습니다.

### 자세·회전 분석

| 파일 | 내용 |
|---|---|
| `pose_sensitivity.py` | 팔을 옮기거나 손목을 돌려 놓고 시작했을 때의 성공률 |
| `analyze_boundary.py` | 교란 경계 곡선 |
| `rotation_at_resume.py` | A 재개 시점의 손목 회전 (84도가 여기서 나왔습니다) |
| `rotation_vs_travel.py` | 손목 회전이 시간에 따라 어떻게 변하는가 |

### 전문가 시범 · LoRA 5차 (2026-09-28~)

1~4차 LoRA 는 **정책 자신의 성공을 따라하게** 해서 실패했습니다 (self-imitation).
5차부터는 시뮬레이터가 아는 물체 위치로 움직이는 **스크립트 전문가**가 시범을 보입니다.

| 파일 | 내용 |
|---|---|
| **`scripted_expert.py`** | 전문가 동작 모음. `put_down`(바로 세워 내려놓기) · `approach`(B 작업 대상 근처로) · `demo_approach`(녹화 궤적의 첫 접촉점 근처로, 물체 기준) · `replay`(정책의 성공 궤적 재생) · `redirect`(쥔 채 새 목적지로) · `min_home_dist`(제약 점검) |
| `record_demos.py` | 정책이 **교란 없이 성공한** 궤적 녹화 → `outputs/expert/demos.pkl` (재생 전문가의 재료) |
| `test_putdown.py` | 내려놓기(+`--approach`) 뒤 **원래 정책**이 B 를 하는가 |
| `test_replay.py` | 재생 전문가가 B 를 끝까지 하는가 |
| `test_redirect.py` / `test_expert.py` | 방향 틀기 / 정상·교란 조건 전문가 성능 |
| **`collect_expert.py`** | 시범 수집. `--mode hybrid`(내려놓기+접근은 전문가, 그 뒤는 정책) · `replay` · `redirect` · `normal`(리허설) |
| `train_lora.py` | LoRA 학습. `--balance --rehearsal-frac 0.5` = 지시문마다 정상 리허설이 절반 (4차 망각 방지) |
| **`run_lora_v5.sh`** | 5차 전체: 수집(두 줄 병렬) → 학습 → 원래 정책과 같은 에피소드 20~29 에서 평가 |
| `analyze_v5.py` | 5차 판정 — ① 망각 → ② 실패하던 전환 → ③ 잘 되던 전환, 짝 비교 |
| `make_gif_0928.py` | 같은 장면에서 원래 정책 vs 전문가 도움 GIF |

**제약 점검**: 전문가 궤적이 초기 자세 **10cm 안**의 점을 목표로 삼지 않게 했고(`MIN_HOME`),
수집할 때 전환 뒤 손이 초기 자세 **7cm 안**으로 들어간 시범은 버립니다(`--min-home`).
와인병(T9)은 초기 자세 가까이에 있어서, 이 검사가 없으면 초기 자세 4~7cm 까지 가는 궤적을 골랐습니다.

```bash
.venv/bin/python record_demos.py                       # 약 30분
.venv/bin/python test_putdown.py --pairs 8:7,8:3 --approach
nohup ./run_lora_v5.sh > outputs/lora_v5.log 2>&1 &    # 밤새
.venv/bin/python analyze_v5.py
```

### 닫힌 길 (기록용, 다시 열지 마세요)

| 파일 | 왜 닫혔나 |
|---|---|
| `oracle_bon.py` | 후보를 여러 개 뽑아 고르는 상한. 판정기로는 못 고른다는 결론 |
| `cem_noise.py` | 노이즈 평균이동 최적화. 검증 50회에서 −10%p (p=0.885) |
| `analyze_lora_versions.py` | LoRA 1·2·3차 비교. 32/31/30% 로 원본과 같음 |

### 큐 스크립트

GPU 가 1개라 **순서대로 이어 달리게** 만든 것들입니다.
첫 인자로 PID 를 주면 그 프로세스가 끝날 때까지 기다립니다.

```bash
PID=$(ps -eo pid,args | awk '$2=="bash" && /run_repeat\.sh/{print $1; exit}')
nohup ./run_내실험.sh "$PID" > outputs/내로그.log 2>&1 &
```

| 파일 | 내용 |
|---|---|
| `run_cfg.sh` | 지시문 증폭 w 스윕 |
| `run_cfg_cmi.sh` | 증폭이 CMI 를 올리는지 |
| `run_cmi_curve.sh` | CMI 시간 곡선 |
| `run_manypairs.sh` | 쌍을 4개 → 20개로 |
| `run_repeat.sh` | 지시문 토큰 반복 |

**주의: 돌아가는 중인 `.sh` 파일을 편집하지 마세요.** bash 는 스크립트를 조금씩 읽어서,
실행 중에 바꾸면 엉뚱한 곳부터 이어 읽습니다. 실제로 한 번 깨졌습니다.
