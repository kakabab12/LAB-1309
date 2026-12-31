<!-- readme-header:start (assets/readme/build.py 가 만듦) -->

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../../assets/readme/11_point_m_dark.webp">
  <source media="(max-width: 600px)" srcset="../../assets/readme/11_point_m_light.webp">
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/readme/11_point_dark.webp">
  <img src="../../assets/readme/11_point_light.webp" width="100%" alt="사람 손 영상으로 로봇 가르치기. 논문 Point Policy 방식을 PiPER 에 맞춰 시뮬레이션으로 확인했습니다">
</picture></p>

<p align="center"><sub><a href="../../README.md">KMU CVPR LAB-1309</a> / <a href="../README.md">연구</a> / <b>Point Policy</b><br>
이전: <a href="../1_Point_Policy_카메라1대/README.md">Point Policy (카메라 1대)</a> &nbsp;·&nbsp; 다음: <a href="../3_SmolVLA/README.md">SmolVLA</a></sub></p>

<!-- readme-header:end -->

논문 [Point Policy](https://arxiv.org/abs/2502.20391) (Haldar, Pinto, CoRL 2025)의 방식을 연구실 로봇팔 PiPER 에 맞춰 직접 만들어 본 것입니다. 사람이 맨손으로 물건을 옮기는 영상만으로 로봇을 가르칩니다.

## 어디에 무엇이 있나

| 찾는 것 | 있는 곳 |
|---|---|
| 코드, 날짜별 실험 기록과 숫자 | [point_policy](point_policy/README.md) |
| 논문을 읽고 발표한 슬라이드와 대본 | [논문 리뷰](../../3_기록/논문리뷰/README.md#2026-12-31-point-policy) |
| 논문과 같은 것, 다른 것 | [표로 정리](point_policy/README.md#논문과-같은-것-다른-것) |
| 이 방식을 이어받은 지금 연구 | [Point Policy (카메라 1대)](../1_Point_Policy_카메라1대/README.md) |
| 같은 손 점으로 팔을 바로 움직이는 프로그램 | [팔 2대 조종](../../2_PiPER_로봇팔/2_팔2대_조종/README.md) |

## 어떻게 하나

```mermaid
flowchart LR
    V["사람이 맨손으로<br>물건을 옮기는 영상<br>(카메라 2대)"] --> P["손 점 9개와<br>물체 점의 3차원 자리"]
    P --> R["손 점을<br>로봇 집게 점으로"]
    R --> T["점만 보고 다음 움직임을<br>맞히는 policy 학습"]
    T --> S["시뮬레이션 PiPER 로<br>처음 보는 자리에서 시험"]
```

이렇게 찍은 영상 하나를 '시범'이라고 부릅니다. 아직은 진짜 사람 대신 각본으로 만든 가짜 손 시범을 씁니다.

## 지금까지의 결과 (모두 시뮬레이션)

처음 보는 자리에 놓인 정육면체를 집어 판 위에 놓은 횟수입니다. 학습을 두 번씩 했고, 한 번마다 50장면입니다.

| 날짜 | 무엇을 바꿨나 | 성공 |
|---|---|---|
| 12/11 | 손 점을 21개에서 9개로 줄임 (지금 기본) | 93/100 |
| 12/22 | 움직임을 만드는 방식만 바꿈: [바로 예측, 확산](point_policy/README.md#1222-동작을-만드는-방식-두-가지-견주기-바로-예측-확산) | 93/100, 100/100 |
| 12/27 | 물체 점을 영상에서 따라간 값으로 배움 | 91/100 |

## 아직 측정해 보지 않은 것

- 진짜 사람 손 영상으로 가르치기
- 실물 PiPER 에서 돌리기
- 실행할 때 물체 자리도 카메라로 재기 (지금은 시뮬레이터가 알려 주는 값을 씁니다)
