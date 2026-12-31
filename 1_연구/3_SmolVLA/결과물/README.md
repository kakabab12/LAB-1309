<!-- readme-header:start (assets/readme/build.py 가 만듦) -->

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../../../assets/readme/06_m_dark.webp">
  <source media="(max-width: 600px)" srcset="../../../assets/readme/06_m_light.webp">
  <source media="(prefers-color-scheme: dark)" srcset="../../../assets/readme/06_dark.webp">
  <img src="../../../assets/readme/06_light.webp" width="100%" alt="모델별 결과. 어떤 모델이 어떤 장면에서 얼마나 성공했는지, 표와 4K 시연 GIF 로 모았습니다">
</picture></p>

<p align="center"><sub><a href="../../../README.md">KMU CVPR LAB-1309</a> / <a href="../../README.md">연구</a> / <a href="../README.md">SmolVLA</a> / <b>결과물</b><br>
이전: <a href="../문서/README.md">SmolVLA 문서</a> &nbsp;·&nbsp; 다음: <a href="../LIBERO_실험/README.md">LIBERO 전환 실험</a></sub></p>

<!-- readme-header:end -->

모델과 성공률을 한곳에 모았다. 실험 과정은 [연구 일지](../../../3_기록/일지/README.md), 코드 사본은 [1_연구/3_SmolVLA/코드](../코드).

| 폴더 | 내용 | 상태 |
|---|---|---|
| [PiPER](PiPER/README.md) | 연구실 실물 팔(WeGo Robotics 공급 AgileX PiPER)의 디지털 트윈. 색 블록 장면 (10/4 \~ 10/24), 여러 모양·N개 장면 (10/24 \~) | 일 1개 81% (11/4), 끼어들기 90.4% (색 블록, 10/24). 여러 모양 장면의 끼어들기는 일 2개 50/50, 일 3개 48/50 (기본 설정, 12/24, [표](../README.md#끼어들기를-작업-스택으로-다시-만들기-12월)). 목표는 모든 설정에서 95% |
| [Panda](Panda/README.md) | LIBERO 시뮬레이터의 Franka Panda. 모델 v1~v6c3, 항목별 성공률, 시범 프로그램 100장면 | 기록용으로 끝 (최종 모델 v6c3, 10/3) |
| [ACT 적재 논문](../../4_ACT_적재논문/README.md) | SO-101 팔로 통을 순서대로 쌓는 ACT 논문 결과 | 끝 (연속 99.0%, 시뮬레이션 200회) |
| [팔 2대 조종](../../../2_PiPER_로봇팔/2_팔2대_조종/README.md) | 웹캠 두 대로 두 손을 재서 팔 두 대를 움직인 시험 | 시뮬 두 대, 실물 한 대까지 확인 (12/18) |

성공률은 모두 **학습에 안 쓴 새 배치**(장면 1000번대) 기준이 정식 값이다. 그 전 값(장면 20~49)은 학습 배치와 겹쳐 부풀려진 값이라 따로 표시했다.

[img/](img/) 에는 저장소 첫 화면(README)에 쓰는 그림을 둔다.
