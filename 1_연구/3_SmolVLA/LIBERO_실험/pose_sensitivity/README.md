<!-- readme-header:start (assets/readme/build.py 가 만듦) -->

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../../../../assets/readme/libero_pose_sensitivity_m_dark.svg">
  <source media="(max-width: 600px)" srcset="../../../../assets/readme/libero_pose_sensitivity_m_light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../../../../assets/readme/libero_pose_sensitivity_dark.svg">
  <img src="../../../../assets/readme/libero_pose_sensitivity_light.svg" width="100%" alt="시작 자세를 얼마나 틀면 무너지나. 팔 10 cm 에 87% → 43%, 손목 30도에 87% → 17% (2026-09-16)">
</picture></p>

<p align="center"><sub><a href="../../../../README.md">KMU CVPR LAB-1309</a> / <a href="../../../README.md">연구</a> / <a href="../../README.md">SmolVLA</a> / <a href="../README.md">LIBERO 전환 실험</a> / <b>시작 자세를 얼마나 틀면 무너지나</b><br>
이전: <a href="../switch_experiment/README.md">첫 태스크 전환 실험</a> &nbsp;·&nbsp; 다음: <a href="../retreat_ablation/README.md">처음 자세 복귀, 무엇이 효과를 냈나</a></sub></p>

> [!NOTE]
> LIBERO(Franka Panda) 시기에 쓴 기록입니다. 그 뒤로는 PiPER 로 옮겨 연구 장면과 기준이 바뀌었습니다. 지금 결과는 [저장소 첫 화면](../../../README.md)에 있습니다.

<!-- readme-header:end -->

## 쉬운 말 요약

**왜 했나?** [9/14 전환 실험](../switch_experiment/README.md)에서 "전환이 실패하는 건 전환 방식 때문이 아니라 **그 순간의 로봇 자세** 때문"이라는 결론이 나왔습니다. 근거가 "5스텝에 바꾸면 되고 15스텝에 바꾸면 안 된다" 수준이라 약해서, **전환을 아예 빼고** 자세만 틀어서 직접 쟀습니다.

**결과 한 줄**: 팔 위치를 **10cm** 옮기면 성공률 87% → 43%, 손목을 **30도** 돌리면 87% → 17%. 특히 손목 회전에 훨씬 약합니다 (2개 태스크는 30도에서 **0%**).

## 방법

에피소드 1회

1. 환경 리셋 (LIBERO 고정 초기상태)
2. 스크립트 P 제어로 끝단을 **초기 자세 + 위치 오프셋** 또는 **손목 회전**시킨 자세로 이동
3. 그 자세에서 정책에 지시를 주고 성공 여부 측정

- 위치 오프셋 방향은 에피소드마다 무작위(고정 시드), 아래로 파고들지 않게 z 성분만 제한
- 손목 회전은 월드 z축 기준
- 태스크 3개 × (오프셋 6단계 + 회전 3단계) × 10 에피소드 = **270 에피소드**
- 통제변수: `n_action_steps=10`, 고정 초기상태, 최대 300스텝

```bash
python pose_sensitivity.py --task 7 --offset-cm 6 --episodes 10
python pose_sensitivity.py --task 7 --yaw-deg 20 --episodes 10
./run_pose_sweep.sh && python analyze_pose.py
```

## 결과

### 위치를 옮기면

![위치 오프셋](results/pose_offset.png)

| 태스크 | 0cm | 2cm | 4cm | 6cm | 8cm | 10cm |
|---|---|---|---|---|---|---|
| 7 turn on the stove | 100% | 100% | 100% | 90% | 90% | 70% |
| 1 put the bowl on the stove | 100% | 100% | 90% | 70% | 60% | 40% |
| 5 push the plate to the front of the stove | 60% | 60% | 60% | 30% | 20% | 20% |
| **합계** | **87%** | **87%** | **83%** | **63%** | **57%** | **43%** |

4cm까지는 거의 그대로입니다. 6cm부터 꺾이고, 10cm면 절반 이하로 떨어집니다.

### 손목을 돌리면

![손목 회전](results/pose_yaw.png)

| 태스크 | 0° | 10° | 20° | 30° |
|---|---|---|---|---|
| 7 turn on the stove | 100% | 90% | 60% | **0%** |
| 1 put the bowl on the stove | 100% | 80% | 30% | **0%** |
| 5 push the plate to the front of the stove | 60% | 40% | 40% | 50% |
| **합계** | **87%** | **70%** | **43%** | **17%** |

물체를 집어야 하는 두 태스크(7, 1)는 **30도에서 완전히 실패**합니다. 접시를 미는 태스크(5)만 영향이 적은데, 손목 방향이 크게 중요하지 않은 동작이라 그런 것으로 보입니다.

## 해석

- **위치 6cm보다 손목 20도가 더 치명적입니다.** 전환 실험에서 `retreat`(위치 + 회전 모두 복구)만 성공률이 높았던 이유를 설명합니다. `flush` 영상에서 로봇이 "손목이 틀어진 채 손잡이를 헛집던" 장면과 일치합니다
- LIBERO-Goal 학습 데모는 전부 같은 초기 자세에서 출발합니다. 정책이 그 자세에서의 궤적을 **거의 외운 상태**에 가깝다는 뜻입니다
- [LIBERO-Plus](../../../../4_공부/논문노트/LIBERO-Plus.md)가 관절 각도를 흔들어 95% → 30% 미만을 보고한 것과 같은 현상이며, 이 실험은 그걸 **거리·각도 단위로 세분화**한 것입니다

## 한계

- **태스크 5의 기준점이 낮습니다** (0cm에서 60%). 9/14에 다른 스크립트로 잰 기준 점수는 100%였습니다. 같은 태스크를 이번 스크립트로 자세 조작 없이 돌리면 70%가 나와, **구현·난수 차이에 따른 편차**로 보입니다. 태스크 5 곡선은 바닥 근처라 해석에 주의가 필요합니다
- 오프셋 방향이 무작위라 방향별 차이는 아직 모릅니다 (앞뒤·좌우·상하 중 어디에 약한지)
- 회전은 z축(yaw)만 봤습니다
- 태스크 3개, 조건당 10 에피소드

## 다음

- [ ] retreat을 쪼개서 ablation: 그리퍼만 열기 / 위치만 복귀 / **회전만 복귀** / 전부 → 이 결과대로면 회전 복귀가 핵심일 것
- [ ] 오프셋 방향별로 나눠 보기
- [ ] 태스크 수 늘리기, 조건당 20~30 에피소드

## 파일

| 파일 | 내용 |
|---|---|
| `pose_sensitivity.py` | 자세를 틀어놓고 태스크를 수행시키는 실험 |
| `run_pose_sweep.sh` | 270 에피소드 스윕 (3프로세스 병렬, 약 1.5시간) |
| `analyze_pose.py` | 표와 그래프 생성 |
| `results/` | 표, 에피소드별 CSV, 그래프 2장 |
