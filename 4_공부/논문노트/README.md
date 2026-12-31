<!-- readme-header:start (assets/readme/build.py 가 만듦) -->

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../../assets/readme/02_m_dark.svg">
  <source media="(max-width: 600px)" srcset="../../assets/readme/02_m_light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/readme/02_dark.svg">
  <img src="../../assets/readme/02_light.svg" width="100%" alt="논문 노트. 읽은 논문을 요약하고, 이 연구 어디에 썼는지 적었습니다">
</picture></p>

<p align="center"><sub><a href="../../README.md">KMU CVPR LAB-1309</a> / <a href="../README.md">공부</a> / <b>논문 노트</b><br>
이전: <a href="../실습/README.md">실습</a></sub></p>

<!-- readme-header:end -->

먼저 볼 것은 두 가지입니다.

| 문서 | 내용 |
|---|---|
| [참고 논문 목록](참고논문_목록.md) | 어느 논문을 이 연구 어디에 썼는지 |
| [다른 논문들의 성공률 비교와 우리 목표](다른논문_성공률_비교.md) | 10/3 정리 |

체크된 것은 노트가 있고, 비어 있는 것은 읽을 목록입니다. 새 노트는 [TEMPLATE.md](TEMPLATE.md)를 복사해 `논문이름.md` 로 저장합니다.

## 읽을 목록

### 모방학습 · Action Chunking
- [ ] ACT (ALOHA)
- [ ] Diffusion Policy
- [x] **[Real-Time Chunking](Real-Time-Chunking.md)** `rtc` 전략으로 구현
- [x] **[지연과 정밀도 논문 조사](지연과_정밀도_논문조사.md)** (2026-10-02) Training-Time RTC, A2C2, VLASH 등 11편, 적용 순서
- [x] **[Training-Time RTC](Training-Time-RTC.md)** 학습 때 지연 흉내내기 — `ttrtc.py` 로 구현
- [x] **[A2C2](A2C2.md)** 매 스텝 보정 네트워크 — `a2c2.py` 로 구현
- [x] **[실물 실험 물체 조사](실물실험_물체_조사.md)** (2026-10-03) SwitchVLA, Causeway, PiPER 논문들이 쓴 물체

### VLA 기본
- [ ] RT-1
- [ ] RT-2
- [ ] Octo
- [ ] **OpenVLA**
- [x] **[SmolVLA](SmolVLA.md)** 사용 모델
- [ ] π0 / π0.5

### 전환 · 개입 · 기억
- [x] **[Causeway](Causeway.md)** (2026-09-25) 가장 가까운 경쟁 논문. LIBERO-Goal 전환, 재개는 없음
- [x] **[SwitchVLA](SwitchVLA.md)** 연구 주제와 거의 동일 (LIBERO-Goal, 전환 시점 3단계)
- [x] **[LIBERO-Plus](LIBERO-Plus.md)** 로봇 초기 상태 교란에 VLA가 취약함을 보임
- [x] **[LIBERO-PRO](LIBERO-PRO.md)** 지시문을 뜻 없는 글자로 바꿔도 VLA 가 거의 같은 동작을 한다는 것을 보임
- [x] **[BayesVLA](BayesVLA.md)** VLA 가 지시문을 무시하는 까닭을 데이터 불균형으로 봄
- [x] **[ReSteer](ReSteer.md)** 로봇 정책이 말을 듣는 정도를 재는 방법. [조종 가능성 측정](../../1_연구/3_SmolVLA/LIBERO_실험/steerability/README.md)에 씀
- [x] **[PIP, Policy Idling](PIP-Policy-Idling.md)** 제자리에서 맴도는 실패. [실패 분석](../../1_연구/3_SmolVLA/LIBERO_실험/failure_mode/README.md)에서 찾은 것과 같은 현상
- [x] **[기억과 재개 조사](기억과_재개_조사.md)** 중단한 일을 다시 하는 연구가 있는지 찾아본 기록 (2026-09-18)
- [x] **Point Policy** (교수님이 알려 주신 논문, 11월) [발표한 리뷰](../../3_기록/논문리뷰/README.md#2026-12-31-point-policy)와 [직접 만들어 본 기록](../../1_연구/2_Point_Policy/point_policy/README.md)이 있음
- [ ] **Hi Robot**
- [ ] RT-H
- [ ] MemoryVLA

### 경량화
- [ ] TurboVLA
- [ ] VLA-Adapter
- [ ] FLOWER
- [ ] TinyVLA / EdgeVLA
- [ ] Efficient VLA 서베이

### 인식 (나중에)
- [ ] Depth Anything V2

### 학습 방법 (2026-09-17 추가)
- [x] **[DART](DART.md)** — 노이즈로 벗어난 상태를 만들어 교정 데이터 수집
- [x] **[Reverse Curriculum](Reverse-Curriculum.md)** — 시작 조건을 단계적으로 어렵게
- [x] **[HER](HER.md)** — 실패 궤적에 달성한 목표로 이름표 바꾸기
- [x] **[LoRA / LoRA 망각](LoRA-망각.md)** — 경량 파인튜닝과 망각
- [x] **[Q-Planning](Q-Planning.md)** — 성공만 재학습은 정체, 정책을 얼리고 후보 중 고르기

### 후보 뽑고 고르기 · 노이즈 조종 (2026-09-17 추가)
- [x] **[V-GPS](V-GPS.md)** — 가치 함수로 정책 후보 재순위 (CoRL 2024)
- [x] **[RoboMonkey](RoboMonkey.md)** — 테스트 타임 샘플링 + 검증, OOD +25%p (CoRL 2025)
- [x] **[DSRL](DSRL.md)** — 얼린 flow 정책의 노이즈만 강화학습으로 조종 (CoRL 2025), 다음 단계 후보
