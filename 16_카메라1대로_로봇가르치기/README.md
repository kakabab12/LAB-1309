<!-- readme-header:start (assets/readme/build.py 가 만듦) -->

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/readme/16_m_dark.svg">
  <source media="(max-width: 600px)" srcset="../assets/readme/16_m_light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/readme/16_dark.svg">
  <img src="../assets/readme/16_light.svg" width="100%" alt="카메라 한 대로 로봇 가르치기. 사람이 맨손으로 일하는 영상을 카메라 한 대로 찍어 로봇을 가르칩니다">
</picture></p>

<p align="center"><sub><a href="../README.md">LAB-1309</a> / <b>카메라 한 대로 로봇 가르치기</b><br>
이전: <a href="../15_SmolVLA/README.md">SmolVLA</a></sub></p>

<!-- readme-header:end -->

사람이 맨손으로 물건을 옮기는 영상을 찍어 로봇팔을 가르치는 연구입니다. 책상 앞에 고정한 카메라 한 대로 어디까지 되는지 알아봅니다. 2026-12-31 에 시작했습니다.

> [!NOTE]
> 시뮬레이션 비교를 하는 중입니다. 결과와 코드는 실물에서 확인한 뒤에 올립니다.

## 왜 하나

[Point Policy 논문](../14_논문리뷰/README.md#2026-12-31-point-policy)은 손과 물체의 3차원 자리를 카메라 두 대로 계산합니다. 카메라가 한 대면 준비가 훨씬 쉬워지지만, 손이 카메라에서 얼마나 떨어져 있는지 정확히 알기 어렵습니다. 그 차이가 로봇의 성공률에 얼마나 영향을 주는지 재 봅니다.

## 어떻게 하나

1. 사람이 블록을 집어 판에 놓는 모습을 여러 번 찍습니다. 이 영상 하나를 '시범'이라고 부릅니다.
2. 영상에서 손과 물체가 어디 있는지 잽니다.
3. 그 움직임으로 로봇을 가르치고, 로봇이 같은 일을 몇 번 성공하는지 셉니다.

2번에서 **카메라로 자리를 재는 방법만 바꾸고**, 영상과 로봇을 가르치는 방법(policy), 평가 장면은 똑같이 둡니다.

| 순서 | 할 일 | 상태 |
|---|---|---|
| 1 | 시뮬레이션에서 방법끼리 견주기 | 하는 중 |
| 2 | 연구실에서 로봇팔을 기준으로 손 자리의 오차를 mm 로 재기 | 아직 |
| 3 | 진짜 손 영상으로 가르쳐 실물 PiPER 의 성공률 재기 | 아직 |

## 바탕이 된 것

| 무엇 | 어디 |
|---|---|
| 사람 손 영상으로 시뮬레이션의 PiPER 를 가르친 기록 | [11_실물_PiPER/point_policy](../11_실물_PiPER/point_policy/README.md) |
| 웹캠 두 대로 손을 재서 팔을 움직이는 프로그램 | [13_PiPER_팔2대_조종](../13_PiPER_팔2대_조종/README.md) |
| 카메라를 세우는 80 cm 기둥 | [stand_high](../11_실물_PiPER/webcam_piper/stand_high/README.md) |
