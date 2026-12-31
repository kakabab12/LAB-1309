<!-- readme-header:start (assets/readme/build.py 가 만듦) -->

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/readme/11_m_dark.webp">
  <source media="(max-width: 600px)" srcset="../assets/readme/11_m_light.webp">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/readme/11_dark.webp">
  <img src="../assets/readme/11_light.webp" width="100%" alt="PiPER 로봇팔. 설치하고, 손으로 조종하고, 부품을 출력하는 데 필요한 것을 모았습니다">
</picture></p>

<p align="center"><sub><a href="../README.md">KMU CVPR LAB-1309</a> / <b>PiPER 로봇팔</b><br>
이전: <a href="../1_연구/README.md">연구</a> &nbsp;·&nbsp; 다음: <a href="../3_기록/README.md">기록</a></sub></p>

<p align="center">
<a href="https://www.youtube.com/shorts/RBSCCwu8Yuc"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/readme/btn_11_0_dark.svg"><img src="../assets/readme/btn_11_0_light.svg" height="38" alt="실물 시연 영상"></picture></a>
<a href="1_설치와_조작법/README.md"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/readme/btn_11_1_dark.svg"><img src="../assets/readme/btn_11_1_light.svg" height="38" alt="설치와 조작법"></picture></a>
<a href="2_팔2대_조종/README.md"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/readme/btn_11_2_dark.svg"><img src="../assets/readme/btn_11_2_light.svg" height="38" alt="팔 두 대 조종 (지금 기준)"></picture></a>
</p>

<!-- readme-header:end -->

연구실 로봇팔 AgileX PiPER 를 설치하고, 사람 손으로 조종하고, 필요한 부품을 출력하는 방법을 모은 폴더입니다. 처음이라면 위에서부터 차례로 보면 됩니다.

| 폴더 | 무엇 | 언제 보나 |
|---|---|---|
| [1. 설치와 조작법](1_설치와_조작법/README.md) | CAN 도구와 `piper_sdk` 설치, 연결, 기본 조작, 예제 4개 | PiPER 를 처음 켤 때 |
| [2. 팔 2대 조종](2_팔2대_조종/README.md) | 웹캠 두 대로 두 손을 재서 PiPER 를 움직이고 기록합니다. 실물 한 대도 이 프로그램으로 움직입니다 | **지금 쓰는 프로그램.** [사용 설명서](2_팔2대_조종/사용설명서.md) |
| [3. 팔 1대 조종 (이전판)](3_팔1대_조종_이전판/README.md) | 11월에 만든 한 대짜리 프로그램 `webcam_piper`. 11/30 에 멈춘 사본입니다 | 예전 기록을 확인할 때 |
| [4. 3D 프린트 부품](4_3D프린트_부품/README.md) | 카메라 기둥 80 cm 와 60 cm, 손목 카메라 마운트의 STL | 부품을 출력할 때 |
| [5. 로봇팔 제원](5_로봇팔_제원/README.md) | PiPER 와 Franka Panda 의 크기, 관절, 카메라 자리 | 숫자를 찾을 때 |

손 영상으로 로봇을 **가르치는** 것은 [1_연구](../1_연구/README.md)에 있습니다. 시뮬레이션에서 학습한 SmolVLA 를 실물 팔에 잇는 코드는 [real_piper](../1_연구/3_SmolVLA/코드/real_piper/README.md)입니다.

<p align="center"><img src="../3_기록/주간보고/2026-11-20/그림_손_조종화면.png" width="60%" alt="연구실 카메라 두 대로 잰 손과 실물 팔 자세"><br>
<sub>11/20: 카메라 두 대로 잰 손과 실물 팔 자세 (손 점이 21개이던 때)</sub></p>

## 실물에서 확인한 것

| 날짜 | 시험 | 결과 |
|---|---|---|
| 11/12 | CAN 연결, 관절 6개 움직이기, 자세 8개에서 손 위치를 시뮬 모델과 비교 | 움직임 확인 |
| 11/16 | 손 따라가기 80초 | 집게 끝과 목표의 차이 중간값 0.7 cm |
| 11/20 | 처음 자세로 돌아가는 B 버튼 | 1.75초 만에 관절 차 0.2° 안으로 돌아옴 |
| 12/18 | 정해진 움직임 (목표 앞 25 cm, 책상 위 10 cm) | 25.2 cm, 10.4 cm 에 도착. B 버튼은 1.5초, 관절 차 0.32° 안 |
| 12/18 | 손 9점 조종 (실물 오른팔 + 가상 왼팔) | 물건을 종이 모서리의 원하는 자리에 놓음. 놓은 자리의 오차는 측정해 보지 않음 |
| 12/30 | 떨림 재기 | 서 있을 때는 없음, 손을 따라올 때 3 mm 안팎. 아직 고치지는 못함 |

11/30 부터 12/18 전까지는 실물 팔이 없어서 [시뮬 팔](3_팔1대_조종_이전판/README.md#실물-팔-없이-시뮬-팔-1130)로 확인했습니다.

## 시뮬레이션에서 확인한 것

| 날짜 | 시험 | 결과 |
|---|---|---|
| 12/1 | 각본으로 만든 가짜 두 손으로 물체 동시에 옮기기, 막대 같이 들기 | 4/4, 4/4 |
| 12/9 | 진짜 두 손으로 큐브 두 개를 판 위에 옮기기 | 해냄. 두 화면의 손 짝짓기를 고쳐 손이 잡힌 비율이 46 · 62% 에서 97 · 95% 로 오름 |
| 12/11 | 같은 녹화에서 손 점을 21개에서 9개로 줄이기 | 잡힌 비율 96 · 94%, 손 방향이 장면마다 바뀐 크기 13.9° → 8.3° |

## 아직 측정해 보지 않은 것

- 실물 PiPER 두 대를 같이 움직이는 시험
- 진짜 손으로 잰 위치 오차와 지연
- 웹캠 화질을 2048×1536 으로 올려서 더 정확해졌는지

## 장비와 소프트웨어

| 항목 | 내용 |
|---|---|
| 로봇팔 | AgileX PiPER 6축 + 그리퍼 (WeGo Robotics 공급) |
| 카메라 | 시뮬레이션: 위 1대 + 손목 1대 / 실물 조종: 웹캠 ABKO APC930 2대 (2048×1536, 3D 프린트 80 cm 스탠드) |
| GPU | 연구실 GTX 1080 Ti (11GB), 개인 RTX 4070 Ti (12GB) |
| 소프트웨어 | Ubuntu, Python, PyTorch, LeRobot, MuJoCo (LIBERO), OpenCV, MediaPipe, piper_sdk |

사양별 주의사항은 [하드웨어](../1_연구/3_SmolVLA/문서/하드웨어.md)에 있습니다.
