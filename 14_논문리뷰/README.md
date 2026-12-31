<!-- readme-header:start (assets/readme/build.py 가 만듦) -->

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/readme/14_m_dark.svg">
  <source media="(max-width: 600px)" srcset="../assets/readme/14_m_light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/readme/14_dark.svg">
  <img src="../assets/readme/14_light.svg" width="100%" alt="논문 리뷰. 세미나에서 발표한 논문 리뷰의 슬라이드와 대본입니다">
</picture></p>

<p align="center"><sub><a href="../README.md">LAB-1309</a> / <b>논문 리뷰</b><br>
이전: <a href="../13_PiPER_팔2대_조종/README.md">PiPER 팔 2대 조종</a> &nbsp;·&nbsp; 다음: <a href="../15_SmolVLA/README.md">SmolVLA</a></sub></p>

<!-- readme-header:end -->

연구실 세미나에서 발표한 논문 리뷰의 슬라이드와 대본을 모은 폴더입니다. 짧은 읽기 노트는 [02_논문노트](../02_논문노트/README.md)에 있습니다.

## 목록

| 날짜 | 논문 | 슬라이드 | 대본 |
|---|---|---|---|
| [2026-12-31](#2026-12-31-point-policy) | Point Policy (Haldar, Pinto, CoRL 2025). 사람 손 영상만으로 로봇을 가르치는 방법. Diffusion Policy 와 무엇이 다른지도 정리 | [pptx](2026-12-31_Point_Policy/Point_Policy_발표.pptx) · [PDF](2026-12-31_Point_Policy/Point_Policy_발표_미리보기.pdf) | [약 8분 + 예상 질문 3개](2026-12-31_Point_Policy/Point_Policy_대본.md) |

PDF 는 휴대폰에서 바로 보기 위한 것이라 글꼴이 pptx 와 조금 다르게 보일 수 있습니다.

## 2026-12-31 Point Policy

<img src="2026-12-31_Point_Policy/슬라이드_07_구조.png" width="70%" alt="Point Policy 의 세 단계: 영상을 점으로 바꾸기, policy 학습, 로봇에서 실행">

- **무엇을 하나**: 사람이 맨손으로 일하는 모습을 카메라 두 대로 찍고, 손과 물체를 3차원 점으로 바꿔 로봇을 가르칩니다. 로봇 시범은 쓰지 않습니다.
- **어떻게**: 지난 점 10걸음을 보고 앞으로 20걸음(약 3초) 동안 로봇 점이 갈 길을 예측합니다. 이미지는 넣지 않습니다.
- **결과**: 실제 로봇의 8가지 일에서 120번 중 106번(88%) 성공했습니다. 견준 방법 가운데 가장 높은 것은 13% 였습니다.
- **가장 중요하게 본 실험**: 깊이 카메라로 잰 점을 쓰면 0/60, 카메라 두 대로 계산한 점을 쓰면 44/60(점을 예측하지 않는 P3-PO), 54/60(Point Policy)이었습니다. 3차원 점이 정확한지가 성공을 크게 갈랐습니다.
- **한계**: 손이나 물체가 가려지면 실패하기 쉽고, 점으로 찍지 않은 장애물은 알 수 없습니다. 보정한 카메라 두 대가 필요합니다.
- **Diffusion Policy 와의 관계**: 하나는 로봇이 무엇을 볼지, 다른 하나는 동작을 어떻게 만들지를 다룹니다. 푸는 문제가 달라서 어느 쪽이 더 낫다고 견준 것이 아니라 차이를 정리한 것입니다.

<img src="2026-12-31_Point_Policy/슬라이드_16_핵심실험.png" width="70%" alt="깊이 카메라를 쓰면 0/60, 카메라 두 대로 계산하면 44/60 과 54/60">

이 방식을 PiPER 시뮬레이션에 맞춰 직접 만들어 본 기록은 [11_실물_PiPER/point_policy](../11_실물_PiPER/point_policy/README.md)에 있습니다.

## 출처

- Siddhant Haldar, Lerrel Pinto, "Point Policy: Unifying Observations and Actions with Key Points for Robot Manipulation", CoRL 2025. [arXiv 2502.20391](https://arxiv.org/abs/2502.20391), [프로젝트 페이지](https://point-policy.github.io/). 슬라이드에 넣은 논문 그림은 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 이고, 일부는 잘라서 썼습니다.
- Cheng Chi 외, "Diffusion Policy", RSS 2023. 슬라이드의 개념 그림은 직접 그린 것입니다.
