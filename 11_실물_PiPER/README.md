<!-- readme-header:start (assets/readme/build.py 가 만듦) -->

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="../assets/readme/11_m_dark.webp">
  <source media="(max-width: 600px)" srcset="../assets/readme/11_m_light.webp">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/readme/11_dark.webp">
  <img src="../assets/readme/11_light.webp" width="100%" alt="실물 PiPER. 웹캠 원격조종, 사람 손 영상으로 가르치기, 학습한 VLA 를 실물에 잇는 코드를 모았습니다">
</picture></p>

<p align="center"><sub><a href="../README.md">LAB-1309</a> / <b>실물 PiPER</b><br>
이전: <a href="../10_문서/README.md">문서</a> &nbsp;·&nbsp; 다음: <a href="../12_PiPER_조작법_및_설치법/README.md">PiPER 조작법과 설치법</a></sub></p>

<p align="center">
<a href="https://www.youtube.com/shorts/RBSCCwu8Yuc"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/readme/btn_11_0_dark.svg"><img src="../assets/readme/btn_11_0_light.svg" height="38" alt="실물 시연 영상"></picture></a>
<a href="../13_PiPER_팔2대_조종/README.md"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/readme/btn_11_1_dark.svg"><img src="../assets/readme/btn_11_1_light.svg" height="38" alt="팔 두 대 조종 (지금 기준)"></picture></a>
<a href="../12_PiPER_조작법_및_설치법/README.md"><picture><source media="(prefers-color-scheme: dark)" srcset="../assets/readme/btn_11_2_dark.svg"><img src="../assets/readme/btn_11_2_light.svg" height="38" alt="설치와 조작법"></picture></a>
</p>

<!-- readme-header:end -->

실물 PiPER 에 관한 코드와 부품을 모은 폴더입니다. 팔을 움직이는 프로그램은 12/1 부터 [13_PiPER_팔2대_조종](../13_PiPER_팔2대_조종/README.md) 이 기준이고, 실물 한 대도 그 프로그램으로 움직입니다.

| 폴더 | 무엇 | 지금 상태 |
|---|---|---|
| [webcam_piper](webcam_piper/README.md) | 웹캠으로 실물 PiPER 한 대를 조종하고 시범을 기록합니다. 카메라가 사람 손을 재고 연구실 PC 가 팔을 움직입니다. [사용 설명서](webcam_piper/사용설명서.md) · [노트북에서 실행하기](webcam_piper/노트북_실행.md) | 11/16 과 11/20 에 실물로 시험했습니다. 11/30 에 멈춘 사본이고, 그 뒤로 고친 것은 13번 폴더에 있습니다 |
| [point_policy](point_policy/README.md) | 사람 손 영상으로 PiPER 를 가르칩니다 (논문 Point Policy 방식). 손과 물체의 점만으로 정책을 배워 시뮬 PiPER 로 실행합니다 | 12/11 손 점 9개로 줄인 뒤 각본으로 만든 가짜 손 시범으로 93/100. 진짜 손 시범은 아직 측정해 보지 않았습니다 |
| [real_piper](real_piper/README.md) | 시뮬에서 학습한 VLA 를 실물 PiPER 에 잇는 코드입니다 | 시뮬 팔에 붙여 코드가 끝까지 도는 것만 확인했습니다 (11/4). 실물에서는 아직 돌려 보지 않았습니다 |
| [손목카메라_마운트_U20CAM](손목카메라_마운트_U20CAM/README.md) | 손목 카메라를 다는 3D 프린트 부품입니다. 나사형과 끼우는 형이 있습니다 | 출력했습니다 |
| [webcam_piper/stand](webcam_piper/stand/README.md) · [stand_high](webcam_piper/stand_high/README.md) | 카메라 기둥 3D 프린트 파일입니다 (60 cm, 80 cm) | 80 cm 기둥에 12/16 부터 웹캠을 달아 씁니다 |

## 실물 팔로 시험한 날

| 날짜 | 무엇을 | 결과 |
|---|---|---|
| 11/12 | CAN 연결, 관절 6개 움직이기, 자세 8개에서 손 위치를 시뮬 모델과 비교 | 움직임 확인 |
| 11/16 | 웹캠 손 따라가기 80초 | 집게 끝과 목표의 차이 중간값 0.7 cm |
| 11/20 | 처음 자세로 돌아가는 B 버튼 | 1.75초, 관절 차 0.2° 안 |
| 12/18 | 돌아온 한 대로 [손 9점 조종](../13_PiPER_팔2대_조종/README.md#실물-한-대로-1218) | 앞 25 cm · 위 10 cm 목표에 25.2 / 10.4 cm, 물건을 원하는 자리에 놓음 |

11/30 부터 12/18 전까지는 실물 팔이 없어서 [시뮬 팔](webcam_piper/README.md#실물-팔-없이-시뮬-팔-1130)로 확인했습니다.

## 실물 PiPER 에서 VLA 돌리기 (real_piper)

순서, 안전, 한계는 모두 [real_piper/README.md](real_piper/README.md) 로 옮겼습니다.
