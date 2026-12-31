<!-- readme-header:start (assets/readme/build.py 가 만듦) -->

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../../../../assets/readme/07_stl_m_dark.svg">
  <source media="(max-width: 600px)" srcset="../../../../assets/readme/07_stl_m_light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../../../../assets/readme/07_stl_dark.svg">
  <img src="../../../../assets/readme/07_stl_light.svg" width="100%" alt="색 블록 장면의 실물 부품. 시뮬레이터와 같은 크기의 STL 파일, 단위 mm">
</picture></p>

<p align="center"><sub><a href="../../../../README.md">KMU CVPR LAB-1309</a> / <a href="../../../README.md">연구</a> / <a href="../../README.md">SmolVLA</a> / <a href="../README.md">물체</a> / <b>색 블록 장면의 실물 부품</b></sub></p>

<!-- readme-header:end -->

시뮬레이터 블록 장면(`piper_sim/blocks.py`)과 같은 크기다. 다음 논문대회 실물 실험용.
STL 에는 색이 없으니 색 필라멘트로 뽑거나 뽑은 뒤 칠한다. 원점은 바닥 가운데(시뮬레이터와 같은 기준).

| 파일 | 크기 | 몇 개 | 색 | 시뮬레이터 무게 | 출력 제안 |
|---|---|---|---|---|---|
| `cube_45mm.stl` | 45 × 45 × 45 | 3 | 빨강, 초록, 파랑 | 약 36g | PLA, 벽 2줄, 채움 약 20\~25% → 35\~40g |
| `bar_90x40x40mm.stl` | 90 × 40 × 40 | 1 | 노랑 | 약 58g | PLA, 벽 2줄, 채움 약 25% → 55~60g |
| `pad_100x100x5mm.stl` | 100 × 100 × 5 | 4 | 보라, 회색, 주황, 흰색 | 무거워 움직이지 않음 | PLA 또는 색 아크릴·색 종이. 책상에 양면테이프로 고정 |

- 무게는 PLA 밀도 1.24g/cm³ 와 벽·위아래 두께 0.8mm 로 어림한 값이다. 뽑은 뒤 저울로 재서 기록해 둔다.
- 모서리는 시뮬레이터처럼 각지게 두었다. 출력 품질 때문에 모서리를 둥글게 하면 1mm 이하로.
- 표면이 너무 매끄러우면 그리퍼가 미끄러질 수 있다. 시뮬레이터 마찰 계수는 1.0.
