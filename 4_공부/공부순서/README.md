<!-- readme-header:start (assets/readme/build.py 가 만듦) -->

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../../assets/readme/01_m_dark.svg">
  <source media="(max-width: 600px)" srcset="../../assets/readme/01_m_light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/readme/01_dark.svg">
  <img src="../../assets/readme/01_light.svg" width="100%" alt="공부 순서. 딥러닝 기초부터 VLA 논문, 시뮬레이션, 실험 방법까지 14주로 나눴습니다">
</picture></p>

<p align="center"><sub><a href="../../README.md">KMU CVPR LAB-1309</a> / <a href="../README.md">공부</a> / <b>공부 순서</b><br>
다음: <a href="../실습/README.md">실습</a></sub></p>

<!-- readme-header:end -->

VLA 와 로봇 학습을 처음부터 공부하는 순서입니다. 약 3~4개월, 14주 기준으로 짰습니다. 주차별 일정은 [ROADMAP.md](ROADMAP.md)에 있습니다.

모든 문서 맨 앞에 '쉬운 말 요약'이 있습니다. 어려우면 그것만 읽고 넘어가도 됩니다. 모르는 말은 [용어사전](../용어사전.md)에서 찾을 수 있습니다.

## 순서

| 단계 | 문서 | 내용 | 난이도 |
|---|---|---|---|
| 0-A | [00A_이것부터](00A_이것부터.md) | 용어를 하나도 모를 때 가장 먼저 읽는 글 | 아주 쉬움 |
| 0 | [00_환경설정](00_환경설정.md) | Ubuntu, CUDA, PyTorch 설치 | 보통 |
| 1 | [01_딥러닝기초](01_딥러닝기초.md) | PyTorch, Transformer, ViT, CLIP/SigLIP | 조금 어려움 |
| 2 | [02_로봇기초](02_로봇기초.md) | 자유도, 순기구학 · 역기구학, 회전 표현, 제어 주기 | 보통 |
| 3 | [03_모방학습](03_모방학습.md) | Behavior Cloning, Action Chunking, ACT, Diffusion Policy | 조금 어려움 |
| 4 | [04_VLA논문](04_VLA논문.md) | OpenVLA, SmolVLA, π0 와 작업 전환 관련 논문 | 어려움 |
| 5 | [05_시뮬레이션실습](05_시뮬레이션실습.md) | LIBERO 에서 SmolVLA 를 직접 돌리고 수치 내기 | – |
| 6 | [06_실험방법론](06_실험방법론.md) | 비교 실험 설계, 재현성, 기록 | 아주 쉬움 |
| 부록 | [07_텐서플로우](07_텐서플로우.md) | 텐서플로우 기초 | – |

## 같이 보면 좋은 것

| 문서 | 언제 |
|---|---|
| [08_수학기초](08_수학기초.md) | 지금부터 조금씩 |
| [09_연구기본기](09_연구기본기.md) | 1~2개월 뒤 |
| [10_주변분야](10_주변분야.md) | 3개월 뒤 |

손으로 직접 돌려 보는 실습 6개는 [실습](../실습/README.md), 읽은 논문 요약은 [논문 노트](../논문노트/README.md)에 있습니다.
