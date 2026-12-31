<!-- readme-header:start (assets/readme/build.py 가 만듦) -->

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/readme/g4_m_dark.svg">
  <source media="(max-width: 600px)" srcset="../assets/readme/g4_m_light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/readme/g4_dark.svg">
  <img src="../assets/readme/g4_light.svg" width="100%" alt="공부. 처음부터 따라 할 수 있는 순서, 실습, 논문 노트, 용어사전입니다">
</picture></p>

<p align="center"><sub><a href="../README.md">KMU CVPR LAB-1309</a> / <b>공부</b><br>
이전: <a href="../3_기록/README.md">기록</a></sub></p>

<!-- readme-header:end -->

로봇 학습과 VLA 를 처음부터 공부하면서 만든 자료입니다. 모든 문서 맨 앞에 '쉬운 말 요약'이 있습니다.

| 폴더 | 무엇 |
|---|---|
| [공부 순서](공부순서/README.md) | 딥러닝 기초부터 VLA 논문, 시뮬레이션, 실험 방법까지 14주로 나눈 순서. 용어를 하나도 모르면 [이것부터](공부순서/00A_이것부터.md) |
| [실습](실습/README.md) | 파이토치, Transformer, CNN 과 ViT 를 직접 돌려 보는 실습 6개 |
| [논문 노트](논문노트/README.md) | 읽은 논문 요약과 이 연구 어디에 썼는지. [VLA 모델 총정리](논문노트/VLA모델정리.md)도 여기 있습니다 |
| [용어사전](용어사전.md) | 일지와 README 에 나오는 말 풀이 |

## 여기서 공부하는 것

| 분야 | 구체적으로 |
|---|---|
| 딥러닝 | PyTorch, Transformer, ViT, CLIP/SigLIP, Diffusion · Flow Matching |
| 로봇 | 자유도(DOF), 순기구학 · 역기구학, 회전 표현, 제어 주기와 지연 |
| 모방학습 | Behavior Cloning, Action Chunking, ACT, Diffusion Policy |
| VLA 모델 | OpenVLA, SmolVLA, π0, Hi Robot, MemoryVLA 등 최신 논문 |
| 시뮬레이션 | LIBERO(MuJoCo) 환경에서 policy 평가 |
| 실물 로봇 | AgileX PiPER 6축 로봇팔 제어, 데이터 수집, policy 실행 |
| 실험 방법론 | 평가 지표 설계, 재현성, ablation, 실험 기록 |

## 공부 순서 (약 3~4개월)

| 단계 | 내용 | 문서 |
|---|---|---|
| 0-A | 진짜 처음이라면 이것부터 (용어를 하나도 모를 때) | [00A_이것부터](공부순서/00A_이것부터.md) |
| 0 | 개발 환경 (Ubuntu, CUDA, PyTorch) | [00_환경설정](공부순서/00_환경설정.md) |
| 1 | 딥러닝 기초 | [01_딥러닝기초](공부순서/01_딥러닝기초.md) |
| 2 | 로봇 기초 | [02_로봇기초](공부순서/02_로봇기초.md) |
| 3 | 모방학습과 Action Chunking | [03_모방학습](공부순서/03_모방학습.md) |
| 4 | VLA 논문 읽기 | [04_VLA논문](공부순서/04_VLA논문.md) |
| 5 | 시뮬레이션 실습 (LIBERO) | [05_시뮬레이션실습](공부순서/05_시뮬레이션실습.md) |
| 6 | 실험 방법론 | [06_실험방법론](공부순서/06_실험방법론.md) |
| 부록 | 텐서플로우 기초 | [07_텐서플로우](공부순서/07_텐서플로우.md) |

같이 보면 좋은 것: [08_수학기초](공부순서/08_수학기초.md) (지금부터), [09_연구기본기](공부순서/09_연구기본기.md) (1~2개월 뒤), [10_주변분야](공부순서/10_주변분야.md) (3개월 뒤). 전체 로드맵과 주차별 일정은 [ROADMAP](공부순서/ROADMAP.md), 실습 LAB 6개는 [실습](실습/README.md), VLA 모델 총정리는 [VLA모델정리](논문노트/VLA모델정리.md)에 있습니다.

## 문서 난이도

| 난이도 | 문서 |
|---|---|
| 아주 쉬움 | [00A_이것부터](공부순서/00A_이것부터.md), [용어사전](용어사전.md), [09_연구기본기](공부순서/09_연구기본기.md), [06_실험방법론](공부순서/06_실험방법론.md) |
| 보통 | [00_환경설정](공부순서/00_환경설정.md), [02_로봇기초](공부순서/02_로봇기초.md), [LAB 01](실습/LAB01_pytorch기초.md), [LAB 03](실습/LAB03_로봇수학.md), [LAB 04](실습/LAB04_action_chunking.md) |
| 조금 어려움 | [01_딥러닝기초](공부순서/01_딥러닝기초.md), [03_모방학습](공부순서/03_모방학습.md), [08_수학기초](공부순서/08_수학기초.md), [LAB 02](실습/LAB02_transformer.md), [LAB 05](실습/LAB05_libero_smolvla.md) |
| 어려움 | [04_VLA논문](공부순서/04_VLA논문.md), [VLA모델정리](논문노트/VLA모델정리.md) |

모든 문서 맨 앞에 '쉬운 말 요약'이 있습니다. 어려우면 그것만 읽고 넘어가도 됩니다.

## 공부 방식

논문이나 문서를 읽고 다섯 줄로 요약하고, 코드를 직접 돌려 수치를 기록하고, 남에게 설명해 봅니다. 논문 1편, 코드 1개, 일지 1쪽을 한 묶음으로 잡습니다.

## VLA 가 처음이라면

사진을 보고 글을 이해하는 AI 에 로봇을 움직이는 능력을 붙인 모델입니다. "빨간 블록을 컵에 넣어"라고 말하면 카메라 영상을 보고 로봇팔 관절을 어떻게 움직일지 직접 냅니다.
어려운 이유는 세 가지입니다. 글은 틀리면 다시 쓰면 되지만 로봇은 잘못 움직이면 물건을 떨어뜨리고, 모델이 무거우면 느려서 실시간 제어가 안 되고, 사람이 도중에 말을 바꾸면 어떻게 대응할지 정해진 답이 없습니다.
