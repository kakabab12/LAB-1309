<!-- readme-header:start (assets/readme/build.py 가 만듦) -->

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../../assets/readme/04_m_dark.svg">
  <source media="(max-width: 600px)" srcset="../../assets/readme/04_m_light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/readme/04_dark.svg">
  <img src="../../assets/readme/04_light.svg" width="100%" alt="실습. 파이토치, Transformer, CNN 과 ViT 를 직접 돌려 본 실습입니다">
</picture></p>

<p align="center"><sub><a href="../../README.md">KMU CVPR LAB-1309</a> / <a href="../README.md">공부</a> / <b>실습</b><br>
이전: <a href="../공부순서/README.md">공부 순서</a> &nbsp;·&nbsp; 다음: <a href="../논문노트/README.md">논문 노트</a></sub></p>

<!-- readme-header:end -->

이론만 읽으면 남지 않아서, 직접 돌리고 수치를 적은 폴더입니다. 9월에 한 본 실험은 [1_연구/3_SmolVLA/LIBERO_실험](../../1_연구/3_SmolVLA/LIBERO_실험/README.md)으로 옮겼고, 10월부터의 결과는 [1_연구/3_SmolVLA/결과물](../../1_연구/3_SmolVLA/결과물/README.md)에 있습니다.

> **LAB 01~04의 코드는 실제로 실행해서 동작을 확인했습니다** (Python 3.13 / PyTorch 2.11 CPU / numpy 2.4 / scipy 1.17).
> 각 LAB 문서에는 **복사해서 바로 실행할 수 있는 코드**가 들어 있습니다.

## LAB 목록

| LAB | 내용 | 연결 단계 | 소요 | 상태 |
|---|---|---|---|---|
| [LAB 01](LAB01_pytorch기초.md) | PyTorch 기초 — 텐서, autograd, MNIST, 속도 측정 | 1단계 | 3~5시간 | 안내서만 |
| ↳ [실습 기록 2026-09-15](01_pytorch/2026-09-15_실습과제.md) | 과제 4개 코드·결과 (Colab) | - | - | 3·4 재실행 필요 |
| ↳ **[실습 1-2 CNN·ViT 코랩 노트북](03_cnn_vit/README.md)** | CNN, skip connection, ViT 직접 구현, 사전학습 (코랩에서 바로 열기) | 1단계 | 25분 | 준비됨 |
| [LAB 02](LAB02_transformer.md) | Transformer 직접 만들기 — attention부터 미니 VLA까지 | 1단계 | 4~6시간 | 안내서만 |
| ↳ [실습 기록 2026-09-16](02_transformer/2026-09-16_실습과제.md) | 문자 단위 Transformer 직접 구현 (Colab) | - | - | 완료 |
| [LAB 03](LAB03_로봇수학.md) | 로봇 수학 — 회전, FK/IK, **저크 계산**, 궤적 블렌딩 | 2단계 | 3~4시간 | 안내서만 |
| [LAB 04](LAB04_action_chunking.md) | **Action Chunking과 전환** — 연구의 심장 | 3단계 | 4~6시간 | 안내서만 |
| [LAB 05](LAB05_libero_smolvla.md) | LIBERO + SmolVLA 실전 — 설치부터 첫 전환 실험까지 | 5단계 | 1~2주 | 완료 |
| ↳ [실행방법](../../1_연구/3_SmolVLA/LIBERO_실험/실행방법.md) | **실제로 돌아간 설치·실행 명령** (2026-09-16 검증) | - | 20분 | 완료 |
| ↳ **[방법 총정리](../../1_연구/3_SmolVLA/LIBERO_실험/방법_총정리.md)** | 전환 전략·수집 모드·학습 설정 + 참고 논문 | - | - | 완료 |
| ↳ [전환 실험](../../1_연구/3_SmolVLA/LIBERO_실험/switch_experiment/README.md) | 첫 전환 실험 결과 600 에피소드 | - | - | 완료 |
| ↳ [자세 민감도](../../1_연구/3_SmolVLA/LIBERO_실험/pose_sensitivity/README.md) | 시작 자세를 틀면 성공률이 어떻게 되나 | - | - | 완료 |
| ↳ [retreat ablation](../../1_연구/3_SmolVLA/LIBERO_실험/retreat_ablation/README.md) | 위치 vs 회전 복구 | - | - | 완료 |
| ↳ [추론 지연 실험](../../1_연구/3_SmolVLA/LIBERO_실험/latency/README.md) | 0.5초 지연에 무너짐, RTC 는 지연 대응용 | - | - | 완료 |
| ↳ [학습 없는 전략 rtc·bon](../../1_연구/3_SmolVLA/LIBERO_실험/training_free/) | 둘 다 flush 를 못 넘음 | - | - | 완료 |
| ↳ [가설 검증](../../1_연구/3_SmolVLA/LIBERO_실험/hypothesis_check/README.md) | 팔 위치가 전환 성공을 가르나 → 아니었음 | - | - | 완료 |
| ↳ [자연스러움 지표](../../1_연구/3_SmolVLA/LIBERO_실험/naturalness/README.md) | 우회 비율·멈춤 횟수 | - | - | 완료 |
| ↳ [LoRA 1차](../../1_연구/3_SmolVLA/LIBERO_실험/lora_v1/README.md) | self-imitation 학습 (실패 분석) | - | - | 완료 |
| ↳ [LoRA 2차](../../1_연구/3_SmolVLA/LIBERO_실험/lora_v2/README.md) | 균형 데이터 재학습 | - | - | 완료 |
| [LAB 06](LAB06_piper_실물.md) | PiPER 실물 로봇 — 안전, CAN, 데이터 수집, 정책 실행 | 6단계 | 2~4주 | 안내서만 |

## 폴더 정리 방법

```
4_공부/실습/
├─ LAB01_pytorch기초.md      # 가이드 문서
├─ 01_pytorch/               # 내가 짠 코드와 결과
│   ├─ ex01_tensor.py
│   ├─ ex04_mnist.py
│   └─ 결과.md
├─ 02_transformer/
├─ 03_로봇수학/
├─ 04_chunking/
└─ 06_piper/
```

## 실습마다 반드시 남길 것

1. **실행한 명령어** (그대로 복사)
2. **환경 정보** — GPU, PyTorch/LeRobot 버전
3. **결과 수치** — 성공률, 시간(ms), VRAM
4. **오류와 해결 방법** ← 가장 값어치 있는 기록
5. 그래프나 영상

## 연구로 바로 이어지는 코드 3개

이 셋은 **연구 코드에 그대로 들어갑니다.** 잘 만들어 두면 됩니다.

| 코드 | 위치 | 용도 |
|---|---|---|
| `jerk_score()` | LAB 03 | 동작이 얼마나 튀는지 측정 |
| `strategy_blend()` | LAB 04 | chunk 블렌딩 = 제안 방법 |
| `is_holding()` | LAB 04 | "잡은 상태" 판정 |
