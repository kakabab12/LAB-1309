<!-- readme-header:start (assets/readme/build.py 가 만듦) -->

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/readme/g1_m_dark.svg">
  <source media="(max-width: 600px)" srcset="../assets/readme/g1_m_light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/readme/g1_dark.svg">
  <img src="../assets/readme/g1_light.svg" width="100%" alt="연구. 지금 하는 연구부터 차례로, 주제마다 코드와 결과를 모았습니다">
</picture></p>

<p align="center"><sub><a href="../README.md">KMU CVPR LAB-1309</a> / <b>연구</b><br>
다음: <a href="../2_PiPER_로봇팔/README.md">PiPER 로봇팔</a></sub></p>

<!-- readme-header:end -->

주제마다 폴더 하나에 코드, 결과, 설명을 모았습니다. 위에 있을수록 최근 것입니다.

| 주제 | 무엇을 하나 | 지금 상태 |
|---|---|---|
| [1. Point Policy (카메라 1대)](1_Point_Policy_카메라1대/README.md) | 사람이 맨손으로 일하는 영상을 고정 카메라 한 대로 찍어 로봇을 가르칩니다 | **지금 하는 연구.** 시뮬레이션 비교를 마치고 실물 시험을 준비합니다 |
| [2. Point Policy](2_Point_Policy/README.md) | 같은 일을 카메라 두 대로 합니다. 손과 물체의 점만 보고 배우는 논문 방식입니다 | 시뮬레이션에서 확인했습니다. 진짜 손 영상으로는 아직입니다 |
| [3. SmolVLA](3_SmolVLA/README.md) | 말로 시키는 로봇팔이 일하는 도중 새 명령을 받아도 이어서 해내게 합니다 | 시뮬레이션 실험을 12/30 에 일단락했습니다 |
| [4. ACT 적재 논문](4_ACT_적재논문/README.md) | SO-101 팔이 통을 순서대로 쌓게 가르칩니다 | 대한전자공학회 2026 추계학술대회에서 발표했습니다 (11/28) |

1번과 2번은 이어지는 연구입니다. 2번에서 만든 프로그램을 바탕으로, 1번에서 카메라를 한 대로 줄이면 어디까지 되는지 알아봅니다.

## 지금까지의 흐름

| 9/14 \~ 10/3 | 10/4 \~ 10/24 | 10/24 \~ 11/4 | 11/15 \~ 지금 |
|:---:|:---:|:---:|:---:|
| <img src="3_SmolVLA/결과물/img/stage_libero_panda.png" width="190" alt="LIBERO 부엌 장면의 Panda 팔"> | <img src="3_SmolVLA/결과물/img/stage_piper_blocks.png" width="190" alt="PiPER 와 색 블록"> | <img src="3_SmolVLA/결과물/img/stage_piper_world.png" width="190" alt="PiPER 와 여러 모양 물체 13개"> | <img src="3_SmolVLA/결과물/img/stage_real_piper.png" width="190" alt="웹캠으로 잰 손 키포인트 (종이 위 손)"> |
| **LIBERO · Franka Panda** | **PiPER · 색 블록** | **PiPER · 여러 모양, N개** | **실물 PiPER** |
| 일을 바꾸면 왜 실패하는지 찾았습니다. 실패의 80% 는 좁은 곳에서 맴도는 것이었습니다 | 블록 4개, 판 4개, 28항목. VLA + 보조 평균 94.5%, 옮기는 도중 끼어들기 90.4% | 모양 5가지, 물체 최대 14개. 지시문을 읽지 않는 다듬기로 일 1개 81% | 웹캠 손 조종으로 실물 팔 움직이기, 두 손으로 팔 두 대 (시뮬), 손 9점, 80 cm 카메라 스탠드, 돌아온 실물 한 대로 다시 시험. 12/22 \~ 12/25 에는 끼어들기를 작업 스택으로 다시 만듦 |
| [LIBERO 실험](3_SmolVLA/LIBERO_실험/README.md) · [Panda 결과](3_SmolVLA/결과물/Panda/README.md) | [PiPER 결과 2절](3_SmolVLA/결과물/PiPER/README.md#2-색-블록-장면-104--1024) | [PiPER 결과 1절](3_SmolVLA/결과물/PiPER/README.md#1-여러-모양n개-장면-1024--114) | [PiPER 로봇팔](../2_PiPER_로봇팔/README.md) · [팔 2대 조종](../2_PiPER_로봇팔/2_팔2대_조종/README.md) |
