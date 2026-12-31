<!-- readme-header:start (assets/readme/build.py 가 만듦) -->

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../../assets/readme/05_m_dark.svg">
  <source media="(max-width: 600px)" srcset="../../assets/readme/05_m_light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../../assets/readme/05_dark.svg">
  <img src="../../assets/readme/05_light.svg" width="100%" alt="로봇팔 제원. 시뮬레이션의 Franka Panda 와 연구실 AgileX PiPER 를 비교합니다">
</picture></p>

<p align="center"><sub><a href="../../README.md">KMU CVPR LAB-1309</a> / <a href="../README.md">PiPER 로봇팔</a> / <b>로봇팔 제원</b><br>
이전: <a href="../4_3D프린트_부품/README.md">3D 프린트 부품</a></sub></p>

<!-- readme-header:end -->

| 문서 | 내용 |
|---|---|
| [Panda.md](Panda.md) | 시뮬레이션(LIBERO)에서 지금까지 쓴 팔. 공식 데이터시트, 시뮬레이터 설정 |
| [PiPER.md](PiPER.md) | 연구실 실물 팔. 공식 사양, 공식 URDF 관절 범위·마디 길이, LIBERO 장면에서 손이 닿는지 |

## 한눈에 비교

| 항목 | Franka Panda | AgileX PiPER | 우리 연구에 뜻하는 것 |
|---|---|---|---|
| 자유도 | 7 | 6 | PiPER는 여유 관절이 없어 같은 손 위치에서 팔 모양을 바꿀 수 없다. 손목 방향 고르기가 더 중요 |
| 도달 거리 | 855 mm | 626 mm | LIBERO 캐비닛·선반에 PiPER 손이 닿지 않는다 → 장면 배치를 PiPER에 맞춰야 함 |
| 가반하중 | 3 kg | 1.5 kg | 그릇·병·상자는 충분 |
| 무게 | 약 17.8 kg | 4.2 kg | PiPER는 책상 위에 바로 올릴 수 있다 |
| 반복 정밀도 | ±0.1 mm | ±0.1 mm | 같다 |
| 그리퍼 폭 | 80 mm | 약 70 mm | 잡는 부분이 7 cm보다 작아야 한다 |
| 손 회전 관절 범위 | A7 ±166° | J6 ±120° (공식 URDF) | 손을 돌릴 여유가 작다. 그리퍼 180° 대칭으로 덜 도는 쪽을 고르는 방식이 더 필요 |
| 제어 | 관절 토크 (1 kHz) | 위치 명령 (CAN), 손끝 위치 명령도 가능 | 시뮬레이터에서 손끝 위치 변화량으로 움직이는 방식은 둘 다 쓸 수 있다 |
| 가격대 | 연구용 고가 | 저가 | 저가 팔에서 되면 연구 의미가 크다 |

출처와 측정 방법은 각 문서에 적었다.
