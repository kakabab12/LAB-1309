<!-- readme-header:start (assets/readme/build.py 가 만듦) -->

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/readme/home_m_dark.webp">
  <source media="(max-width: 600px)" srcset="assets/readme/home_m_light.webp">
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/home_dark.webp">
  <img src="assets/readme/home_light.webp" width="100%" alt="일하는 도중 새 명령도 해내는 로봇팔. A를 옮기다가 B를 시켜도 처음으로 돌아가지 않고 이어서 끝내는 로봇팔 AI를 연구합니다">
</picture></p>

<p align="center">
<a href="https://www.youtube.com/shorts/RBSCCwu8Yuc"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/btn_home_0_dark.svg"><img src="assets/readme/btn_home_0_light.svg" height="38" alt="실물 시연 영상"></picture></a>
<a href="06_결과물/README.md"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/btn_home_1_dark.svg"><img src="assets/readme/btn_home_1_light.svg" height="38" alt="모델별 결과"></picture></a>
<a href="08_개인논문_ACT적재/논문/제출_1014/미리보기/1_프로시딩게재용_교수님1014반영.pdf"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/btn_home_2_dark.svg"><img src="assets/readme/btn_home_2_light.svg" height="38" alt="논문 PDF"></picture></a>
<a href="08_개인논문_ACT적재/논문/포스터/포스터_ACT적재_90x120cm.pdf"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/btn_home_3_dark.svg"><img src="assets/readme/btn_home_3_light.svg" height="38" alt="포스터 PDF"></picture></a>
<a href="03_일지/README.md"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/btn_home_4_dark.svg"><img src="assets/readme/btn_home_4_light.svg" height="38" alt="연구 일지"></picture></a>
<a href="https://github.com/kakabab12/My_portfolio"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/readme/btn_home_5_dark.svg"><img src="assets/readme/btn_home_5_light.svg" height="38" alt="포트폴리오"></picture></a>
</p>

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="assets/readme/stats_home_m_dark.svg">
  <source media="(max-width: 600px)" srcset="assets/readme/stats_home_m_light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/stats_home_dark.svg">
  <img src="assets/readme/stats_home_light.svg" width="100%" alt="시뮬레이션 일 1개 성공률 81% (VLA + 다듬기, 150장면, 11/3), 옮기는 도중 끼어들기 90.4% (VLA + 보조, 색 블록 240장면, 10/24), 실물 팔이 목표를 따라간 오차 0.7 cm (중간값, 80초 시험, 11/16), 통 순차 적재 (논문) 99.0% (시뮬레이션 기본 장면, 200회)">
</picture></p>

<!-- readme-header:end -->

<div align="center">

[최근 소식](#최근-소식) · [한눈에 보기](#한눈에-보기) · [연구 소개](#연구-소개) · [지금 어디까지 왔나](#지금-어디까지-왔나) · [실물 PiPER](#실물-piper-웹캠-원격조종) · [지금까지의 흐름](#지금까지의-흐름) · [저장소 안내](#저장소-안내) · [연락처](#연락처)

<a href="용어사전.md#python"><img alt="Python" src="https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white"></a>
<a href="용어사전.md#pytorch"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white"></a>
<a href="용어사전.md#smolvla"><img alt="SmolVLA" src="https://img.shields.io/badge/LeRobot-SmolVLA-FFD21E?style=flat-square&logo=huggingface&logoColor=black"></a>
<a href="용어사전.md#mujoco"><img alt="MuJoCo" src="https://img.shields.io/badge/MuJoCo-Simulation-4B5563?style=flat-square"></a>
<a href="용어사전.md#piper"><img alt="AgileX PiPER" src="https://img.shields.io/badge/AgileX-PiPER-2A6F97?style=flat-square"></a>
<a href="용어사전.md#opencv"><img alt="OpenCV MediaPipe" src="https://img.shields.io/badge/OpenCV-MediaPipe-5C3EE8?style=flat-square&logo=opencv&logoColor=white"></a>
<a href="https://github.com/kakabab12/LAB-1309/commits/main"><img alt="last update" src="https://img.shields.io/github/last-commit/kakabab12/LAB-1309?style=flat-square&label=last%20update&color=555"></a><br>
<sub>기술 이름을 누르면 무엇이고 이 연구 어디에 썼는지 볼 수 있습니다. <a href="용어사전.md#readme-배지에-나온-기술">용어사전</a></sub>

</div>

카메라 화면과 말로 된 명령을 보고 로봇팔을 움직이는 AI(VLA)를 연구합니다. 일하는 도중에 새 명령을 받아도 처음으로 돌아가지 않고 이어서 해내게 만드는 것이 목표입니다. 시뮬레이션에서 시작해 연구실 실물 로봇팔 PiPER 로 옮기는 중입니다.

<table>
<tr>
<td width="50%" align="center"><a href="06_결과물/PiPER/README.md"><img src="06_결과물/img/readme_demo_w6r_s1020.gif" width="100%" alt="PiPER 디지털 트윈에서 VLA 가 파란 삼각기둥을 남색 판에 옮기는 장면"></a><br><b>말로 시킨 물건 옮기기</b><br><sub>시뮬레이션. SmolVLA 가 "파란 삼각기둥을 남색 판에 놓아줘"를 해냅니다</sub></td>
<td width="50%" align="center"><a href="13_PiPER_팔2대_조종/README.md"><img src="06_결과물/img/readme_two_arms.gif" width="100%" alt="시뮬 PiPER 두 대가 물체를 각자 옮기고 긴 막대를 같이 드는 장면"></a><br><b>두 손으로 로봇팔 두 대 조종</b><br><sub>시뮬레이션. 사람 손 대신 각본으로 만든 가짜 두 손을 넣었습니다</sub></td>
</tr>
<tr>
<td width="50%" align="center"><a href="13_PiPER_팔2대_조종/README.md#손-9점-1211"><img src="06_결과물/img/readme_two_hands.gif" width="100%" alt="두 웹캠이 찾은 두 손의 손목, 엄지, 검지 점과 선"></a><br><b>웹캠 두 대로 두 손 재기</b><br><sub>진짜 손. 손마다 점 9개를 찾습니다 (12/16)</sub></td>
<td width="50%" align="center"><a href="08_개인논문_ACT적재/README.md"><img src="06_결과물/img/readme_act_sim.gif" width="100%" alt="SO-101 로봇팔이 시뮬레이션에서 통을 순서대로 쌓는 장면"></a><br><b>통 순서대로 쌓기</b><br><sub>시뮬레이션. 학술대회 논문에 쓴 ACT 모델입니다</sub></td>
</tr>
</table>

## 최근 소식

| 날짜 | 소식 |
|---|---|
| 2026.12.23 | 옮기는 도중 끼어들기를 ['작업 스택'으로 다시 만드는 중](#12월-끼어들기를-작업-스택으로-다시-만드는-중)입니다. 11월에 잘못 잰 숫자도 바로잡았습니다 |
| 2026.12.22 | 로봇 동작을 만드는 두 방식(바로 예측, 확산)을 같은 조건에서 [견주어 봤습니다](11_실물_PiPER/point_policy/README.md#1222-동작을-만드는-방식-두-가지-견주기-바로-예측-확산) |
| 2026.12.22 | 논문의 바탕이 된 실물 적재 장치의 [사진과 영상, 그때의 ACT 성공률 표](08_개인논문_ACT적재/실제시스템_사진영상/README.md)를 찾아서 올렸습니다 |
| 2026.12.18 | 돌아온 실물 PiPER 한 대를 [손 9점 조종 프로그램으로 처음 움직였습니다](13_PiPER_팔2대_조종/README.md#실물-한-대로-1218). 깃허브에서 받아 `setup.sh` 로 설치할 수 있게 했습니다 |
| 2026.12.16 | 직접 3D 프린트한 80 cm 스탠드에 웹캠을 달았고, [손목을 돌리면 집게도 돌게](13_PiPER_팔2대_조종/README.md#손목-돌림-1216) 했습니다 |
| 2026.12.11 | 손 점을 논문 Point Policy 처럼 [21개에서 9개로](13_PiPER_팔2대_조종/README.md#손-9점-1211) 줄였습니다 |
| 2026.12.09 | 진짜 두 손으로 시뮬 로봇팔 두 대를 조종해 [큐브 두 개를 옮겼습니다](13_PiPER_팔2대_조종/README.md#진짜-두-손-129) |
| 2026.11.28 | 대한전자공학회 2026 추계학술대회에서 [포스터를 발표](08_개인논문_ACT적재/논문/포스터/README.md)했습니다 |

더 앞의 기록은 [연구 일지](03_일지/README.md)와 [주간보고](09_주간보고/README.md)에 날짜별로 있습니다.

## 한눈에 보기

- **무엇을 하나**: 로봇이 A 를 옮기는 도중 "B 해 줘"라는 새 명령을 받으면, A 를 가까운 빈 자리에 내려놓고 B 를 한 뒤 다시 A 를 마무리하게 만듭니다.
- **어떻게**: SmolVLA(0.45B)를 실물 PiPER 와 똑같이 만든 시뮬레이션(디지털 트윈)에서 학습시키고, 마지막 몇 cm 를 맞추는 '다듬기'를 붙였습니다.
- **지금**: 하던 일을 쌓아 두었다가 다시 꺼내는 ['작업 스택'](#12월-끼어들기를-작업-스택으로-다시-만드는-중)을 붙여 끼어들기를 다시 시험하고 있습니다.
- **실물**: 시범 데이터를 모으려고 웹캠 두 대로 사람 손을 재서 실물 PiPER 를 움직이는 원격조종 도구를 만들었습니다. 12월부터는 두 손으로 팔 두 대를 움직입니다. 두 대는 시뮬레이션에서, 한 대는 12/18 에 실물에서 확인했습니다.
- **논문**: 대한전자공학회 2026 추계학술대회 학부생 논문경진대회에 ACT 순차 적재 논문을 냈습니다 (포스터 발표 11/28). [논문 PDF](08_개인논문_ACT적재/논문/제출_1014/미리보기/1_프로시딩게재용_교수님1014반영.pdf) · [포스터 PDF](08_개인논문_ACT적재/논문/포스터/포스터_ACT적재_90x120cm.pdf) · [아래 포스터 그림](#따로-한-것-act-순차-적재-논문-대한전자공학회-2026-추계학술대회)

> [!NOTE]
> 성공률은 모두 시뮬레이션에서 잰 것입니다. 실물 로봇팔에서 VLA 를 돌린 결과는 아직 없습니다.

## 연구 소개

VLA(Vision-Language-Action)는 카메라 화면과 글로 된 명령을 받아 로봇 동작을 내는 모델입니다. 이 연구는 VLA 가 일하는 도중에 새 명령을 받았을 때를 다룹니다.

```mermaid
flowchart LR
    A["A 를 옮기는 중"] -->|"새 명령: B 해 줘"| P["A 를 가까운<br>빈 자리에 내려놓기"]
    P --> B["B 하기"]
    B --> R["A 를 다시 집어<br>마무리"]
```

- **로봇**: AgileX PiPER 6축 팔 + 그리퍼 (WeGo Robotics 공급). 실물을 그대로 옮긴 시뮬레이션에서 실험하고 실물로 옮깁니다.
- **모델**: SmolVLA (0.45B). 위 카메라와 손목 카메라 화면, 로봇 상태, 지시문을 보고 팔 동작을 냅니다.
- **조건**: 모델이 계산하는 동안(연구실 GTX 1080 Ti 에서 약 0.45초)에도 팔이 멈추지 않는, 실제 로봇과 같은 조건으로 평가합니다.
- **원칙**: 일을 바꿀 때 처음 자세로 돌아가지 않습니다. 시뮬레이터만 아는 정답 좌표는 학습용 시범을 만들 때만 쓰고, 평가 때는 카메라로 찾은 위치만 씁니다.

## 지금 어디까지 왔나

먼저 11/4 까지의 시뮬레이션 결과입니다. 11/15 부터 12월 중순까지는 실물 PiPER 에 가르칠 시범을 모으는 도구([아래](#실물-piper-웹캠-원격조종))를 만들었고, 12/22 부터 끼어들기를 다시 하고 있습니다 ([아래](#12월-끼어들기를-작업-스택으로-다시-만드는-중)). 장면은 모양 5가지, 물체 최대 14개가 로봇 둘레에 놓이고, 기본 · 흔든 환경(조명 · 책상 색 · 카메라 자리를 바꿈) · 물체 많음 세 가지 설정이 있습니다. 10/30 부터는 판 개수(2~5개), 지연, 팔 속도, 지시문 꼴도 장면마다 바뀝니다. 일 1개는 세 설정 × 50장면 = 150개 일이고, 학습에 쓰지 않은 장면에서 물체를 판 가운데 3 cm 안에 놓아야 성공입니다.

| 언제 | 모델 | VLA 혼자 | VLA + 다듬기 |
|---|---|---|---|
| 10/29 | w8 | 34/150 (23%) | 85/150 (57%) |
| 11/2 | w11m | 46/150 (31%) | **122/150 (81%)** |
| 11/3 | w12m | 49/150 (33%) | 121/150 (81%) |

- VLA 는 대부분 맞는 물체를 쥐고 맞는 판까지 가지만, 마지막 몇 cm 가 빗나갑니다. 그래서 지시문을 읽지 않는 '다듬기'를 붙였습니다. 어떤 물체를 어느 판에 놓을지는 VLA 가 정하고, 다듬기는 손이 아주 가까이 왔을 때 물체나 판 가운데로 맞춥니다.
- 10/30 에 평가를 위처럼 더 어렵게 바꾸고 10/31 에 다듬기를 고쳤습니다. 그래서 10/29 줄과 11/2 줄은 그대로 견줄 수 없습니다.
- 목표는 물체 N개를 모두 끼어들기로 옮기는 것까지, 모든 설정에서 95% 입니다.

### 12월: 끼어들기를 '작업 스택'으로 다시 만드는 중

11월에 적어 둔 끼어들기 숫자(일 2개 2/60, 일 3개 0/60)는 **잘못 잰 값**이었습니다. 다듬기가 첫 물체를 한 번 붙잡으면 일이 바뀐 뒤에도 놓지 않는 오류가 있었습니다. 일이 하나일 때는 생기지 않는 오류라 위 표의 일 1개 결과는 그대로 둡니다.

- **작업 스택**: 새 명령이 오면 하던 일을 쌓아 두고, 손에 든 물체를 카메라로 찾은 빈 자리에 내려놓은 뒤 새 일을 합니다. 끝나면 쌓아 둔 일을 꺼내 처음 자세로 돌아가지 않고 이어 갑니다. 일이 몇 개든 같은 규칙입니다.
- **끝났는지 보기**: 시뮬레이터가 알려 주는 정답을 쓰지 않고, 물체를 놓은 뒤 위 카메라로 봐서 정합니다.

| 12/22 중간 결과 (w13a, 일 2개 끼어들기) | 둘 다 성공 |
|---|:-:|
| 기본 설정 | 17/20 |
| 흔든 환경 (조명, 책상 색, 카메라 자리) | 10/20 |

> [!NOTE]
> 방법을 고치면서 계속 본 장면 20개(1000~1019)로 잰 중간 값이라 최종 성능이 아닙니다. 한 번도 쓰지 않은 장면으로 재는 본 평가가 남아 있습니다. 시뮬레이터의 접촉 계산도 12/22 에 고쳐서(쌓인 원기둥이 저절로 튕기던 문제) 위 표의 11월 숫자와 바로 견줄 수 없습니다.

실패 13번 가운데 7번은, 놓은 물체가 자리에서 벗어났는데 카메라 판정이 '모르겠다'고 나온 것을 끝난 것으로 넘긴 경우였습니다. 지금 이 판정을 고치고 있습니다.

모델별 표, 그래프, 4K 시연 GIF 는 [06_결과물/PiPER](06_결과물/PiPER/README.md)에, 공개 벤치마크와 견준 표는 [10_문서/기준과_벤치마크_비교](10_문서/기준과_벤치마크_비교.md)에 있습니다.

## 실물 PiPER 웹캠 원격조종

실물 PiPER 에 가르칠 시범을 모으려고 11/15 부터 만들고 있는 도구입니다. 웹캠 두 대로 사람 손의 점(MediaPipe)을 재서, 사람 쪽 종이 위에서 손이 움직인 만큼 로봇 집게 끝도 로봇 쪽 종이 위에서 똑같이 움직입니다. 지금은 두 손으로 팔 두 대를 움직이는 [13_PiPER_팔2대_조종](13_PiPER_팔2대_조종/README.md)이 기준입니다.

<p align="center"><img src="09_주간보고/2026-11-20/그림_손_조종화면.png" width="60%" alt="연구실 카메라 두 대로 잰 손과 실물 팔 자세"><br>
<sub>11/20: 카메라 두 대로 잰 손과 실물 팔 자세 (손 점이 21개이던 때)</sub></p>

### 실물에서 확인한 것

| 날짜 | 시험 | 결과 |
|---|---|---|
| 11/16 | 손 따라가기 80초 | 집게 끝과 목표의 차이 중간값 0.7 cm |
| 11/20 | 처음 자세로 돌아가는 B 버튼 | 1.75초 만에 관절 차 0.2° 안으로 돌아옴 |
| 12/18 | 정해진 움직임 (목표 앞 25 cm, 책상 위 10 cm) | 25.2 cm, 10.4 cm 에 도착. B 버튼은 1.5초, 관절 차 0.32° 안 |
| 12/18 | 손 9점 조종 (실물 오른팔 + 가상 왼팔) | 물건을 종이 모서리의 원하는 자리에 놓음. 놓은 자리의 오차는 측정해 보지 않음 |

### 시뮬레이션에서 확인한 것

| 날짜 | 시험 | 결과 |
|---|---|---|
| 12/1 | 각본으로 만든 가짜 두 손으로 물체 동시에 옮기기, 막대 같이 들기 | 4/4, 4/4 |
| 12/9 | 진짜 두 손으로 큐브 두 개를 판 위에 옮기기 | 해냄. 두 화면의 손 짝짓기를 고쳐 손이 잡힌 비율이 46 · 62% 에서 97 · 95% 로 오름 |
| 12/11 | 같은 녹화에서 손 점을 21개에서 9개로 줄이기 | 잡힌 비율 96 · 94%, 손 방향이 장면마다 바뀐 크기 13.9° → 8.3° |
| 12/22 | 동작을 만드는 두 방식 견주기 ([바로 예측, 확산](11_실물_PiPER/point_policy/README.md#1222-동작을-만드는-방식-두-가지-견주기-바로-예측-확산)), 가짜 손 시범 | 판 하나: 93/100, 100/100. 똑같은 판 둘(8걸음씩 실행, 양쪽을 다 보여 준 시범): 85/100, 89/100 |
| 12/11 | 사람 손 영상으로 가르치기 ([Point Policy 방식](11_실물_PiPER/point_policy/README.md)) | 각본으로 만든 가짜 손 시범으로 학습 두 번에 93/100 |

### 아직 측정해 보지 않은 것

- 실물 PiPER 두 대를 같이 움직이는 시험
- 진짜 손으로 잰 위치 오차와 지연
- 웹캠 화질을 2048×1536 으로 올려서 더 정확해졌는지
- 진짜 손 시범으로 가르친 Point Policy

### 코드와 설명서

| 무엇 | 어디 |
|---|---|
| 팔 두 대 (지금 기준) | [13_PiPER_팔2대_조종](13_PiPER_팔2대_조종/README.md) · [사용 설명서](13_PiPER_팔2대_조종/사용설명서.md) |
| 팔 한 대 (11/30 까지) | [webcam_piper](11_실물_PiPER/webcam_piper/README.md) · [사용 설명서](11_실물_PiPER/webcam_piper/사용설명서.md) · [노트북에서 실행하기](11_실물_PiPER/webcam_piper/노트북_실행.md) |
| 카메라 기둥 (3D 프린트) | [80 cm 높은 기둥](11_실물_PiPER/webcam_piper/stand_high/README.md). 12/16 에 첫 번째를 세웠고, 그날 두 번째를 출력하고 있었습니다 |

## 지금까지의 흐름

| 9/14 \~ 10/3 | 10/4 \~ 10/24 | 10/24 \~ 11/4 | 11/15 \~ 지금 |
|:---:|:---:|:---:|:---:|
| <img src="06_결과물/img/stage_libero_panda.png" width="190" alt="LIBERO 부엌 장면의 Panda 팔"> | <img src="06_결과물/img/stage_piper_blocks.png" width="190" alt="PiPER 와 색 블록"> | <img src="06_결과물/img/stage_piper_world.png" width="190" alt="PiPER 와 여러 모양 물체 13개"> | <img src="06_결과물/img/stage_real_piper.png" width="190" alt="웹캠으로 잰 손 키포인트 (종이 위 손)"> |
| **LIBERO · Franka Panda** | **PiPER · 색 블록** | **PiPER · 여러 모양, N개** | **실물 PiPER** |
| 일을 바꾸면 왜 실패하는지 찾았습니다. 실패의 80% 는 좁은 곳에서 맴도는 것이었습니다 | 블록 4개, 판 4개, 28항목. VLA + 보조 평균 94.5%, 옮기는 도중 끼어들기 90.4% | 모양 5가지, 물체 최대 14개. 지시문을 읽지 않는 다듬기로 일 1개 81% | 웹캠 손 조종으로 실물 팔 움직이기, 두 손으로 팔 두 대 (시뮬), 손 9점, 80 cm 카메라 스탠드, 돌아온 실물 한 대로 다시 시험 |
| [LIBERO 실험](04_실습/05_libero/README.md) · [Panda 결과](06_결과물/Panda/README.md) | [PiPER 결과 2절](06_결과물/PiPER/README.md#2-색-블록-장면-104--1024) | [PiPER 결과 1절](06_결과물/PiPER/README.md#1-여러-모양n개-장면-1024--114) | [11_실물_PiPER](11_실물_PiPER/README.md) · [13_팔2대_조종](13_PiPER_팔2대_조종/README.md) |

### 따로 한 것: ACT 순차 적재 논문 (대한전자공학회 2026 추계학술대회)

<p align="center"><img src="08_개인논문_ACT적재/논문/포스터/포스터_미리보기.png" width="60%" alt="학회 포스터: ACT 모방학습 기반 스마트 팩토리 순차 적재에서 시연 일관성의 영향 분석. 시뮬레이션 재현, 시연 설계 규칙 3가지, 학습 전 시연 일관성 점검, 연속 성공률 28%에서 99.0%"></p>

캡스톤(스마트팩토리 비전 검사)의 적재 시스템을 MuJoCo 로 다시 만들고, SO-101 팔이 통을 1층, 옆, 2층 순서로 쌓는 세 단계를 ACT 로 학습시켰습니다. 세 단계를 이어서 모두 성공한 비율은 기본 장면 99.0%, 여러 환경에서 88~100% 입니다 (시뮬레이션). 대한전자공학회 2026 추계학술대회 학부생 논문경진대회에 냈습니다 (포스터 세션 11/28).

| 파일 | 내용 |
|---|---|
| [논문 PDF](08_개인논문_ACT적재/논문/제출_1014/미리보기/1_프로시딩게재용_교수님1014반영.pdf) | 프로시딩 게재본 3쪽 (학회 프로시딩에 실린 것과 글이 같음) |
| [포스터 PDF](08_개인논문_ACT적재/논문/포스터/포스터_ACT적재_90x120cm.pdf) · [발표 대본](08_개인논문_ACT적재/논문/포스터/발표대본.md) | 90 × 120 cm 포스터, 2분 대본과 예상 질문 |
| [full paper 초안](08_개인논문_ACT적재/논문/제출_1014/미리보기/3_full_paper_초안.pdf) | 그림·표를 넣은 긴 판 (논문지용 초안) |
| [실제 시스템 사진과 영상](08_개인논문_ACT적재/실제시스템_사진영상/README.md) | 2026년 5월 실물 적재 장치, 그때의 ACT 성공률 (1층 58/93, 옆 11/50) |
| [08_개인논문_ACT적재](08_개인논문_ACT적재/README.md) | 코드, 결과, 일지 전체 |

## 저장소 안내

### 처음 왔다면

| 궁금한 것 | 여기부터 |
|---|---|
| 무엇을 했고 결과가 어떤지 | [06_결과물](06_결과물/README.md) → [03_일지](03_일지/README.md) (날짜별, 한 줄 요약 있음) |
| 실물 PiPER 를 직접 움직여 보고 싶다 | [12_PiPER_조작법_및_설치법](12_PiPER_조작법_및_설치법/README.md) → [팔 2대 사용설명서](13_PiPER_팔2대_조종/사용설명서.md) (한 대는 [웹캠 조종 사용 설명서](11_실물_PiPER/webcam_piper/사용설명서.md)) |
| 매주 무엇을 했는지 | [09_주간보고](09_주간보고/README.md) (슬라이드 + 영어 대본) |
| VLA 와 로봇 학습을 처음 공부한다 | [01_공부순서](01_공부순서/README.md) → [용어사전](용어사전.md) |

### 폴더

| 분류 | 폴더 | 내용 |
|---|---|---|
| 결과와 기록 | [03_일지](03_일지/README.md) | 날짜별 연구 일지 |
| | [06_결과물](06_결과물/README.md) | 모델별 성공률, 그림, 4K GIF |
| | [09_주간보고](09_주간보고/README.md) | 랩미팅 주간보고 슬라이드와 영어 대본 |
| 실물 로봇 | [11_실물_PiPER](11_실물_PiPER/README.md) | 웹캠 원격조종, 시뮬에서 학습한 VLA 를 실물에 잇는 코드, 손목 카메라 마운트 STL |
| | [13_PiPER_팔2대_조종](13_PiPER_팔2대_조종/README.md) | 두 손으로 PiPER 두 대를 조종하고 한 파일로 기록 (시뮬 두 대, 실물 한 대로 확인. 부딪힘 막기) |
| | [12_PiPER_조작법_및_설치법](12_PiPER_조작법_및_설치법/README.md) | 설치 (CAN 도구, piper_sdk, WeGo 플러그인), CAN 연결, 조작법, 예제 4개 |
| | [05_로봇팔_제원](05_로봇팔_제원/README.md) | Panda 와 PiPER 제원 비교 |
| | [07_물체](07_물체/README.md) | 색 블록 장면의 물체: 사진, 크기, 3D 프린터용 STL |
| 공부 | [01_공부순서](01_공부순서/README.md) | 딥러닝, 로봇, 모방학습, VLA 논문, 시뮬레이션, 실험 방법 공부 순서 |
| | [02_논문노트](02_논문노트/README.md) | 읽은 논문 요약과 이 연구 어디에 썼는지 |
| | [04_실습](04_실습/README.md) | 직접 돌려 본 실습. `05_libero` 는 LIBERO 시기 본 실험과 코드 사본 |
| 그 밖 | [08_개인논문_ACT적재](08_개인논문_ACT적재/README.md) | ACT 순차 적재 논문 (본 연구와 별개) |
| | [10_문서](10_문서/README.md) | 연구 주제 · 논문 방향 초안 (10/3 기준), 이어받기 안내, 장비와 서버 설치 |
| | [용어사전.md](용어사전.md) | README 배지에 나온 기술과 일지에 나오는 말 풀이 |

<details>
<summary><b>최근 일지와 주간보고</b></summary>

<br>

| 일지 | 내용 |
|---|---|
| [12/18](03_일지/2026-12-18.md) | 돌아온 실물 PiPER 한 대를 팔 2대 프로그램(손 9점, 손목 돌림)으로 조종. 정해진 움직임 25.2 / 10.4 cm 도착, 처음 자세로 관절 차 0.32° 안. 바탕화면 아이콘 하나로, 깃허브에서 받아 쓰기 (`setup.sh`) |
| [12/16](03_일지/2026-12-16.md) | 첫 80 cm 스탠드에 웹캠, 두 웹캠 같이 녹화 15초 두 손 찾음 99·100% (손 9점 움짤), 웹캠 화질 1280×960 → 2048×1536 (손 갱신 초당 49 → 28번, 정확해졌는지는 아직). 오후 손목을 돌리면 집게도 돌게 (시뮬 각본 손 막대 4/4, 진짜 손은 아직) |
| [12/11](03_일지/2026-12-11.md) | 손 점 21개 → 9개 (논문 Point Policy 코드처럼), 손 점·로봇 점을 선으로 이은 그림. point_policy 학습 두 번 93/100, 두 팔 조종도 9점이 기본 (녹화 다시 넣기: 잡힘 96·94%, 방향 흔들림 13.9° → 8.3°) |
| [12/9](03_일지/2026-12-09.md) | 두 손이 잘 안 잡히던 까닭: 손 찾기는 97~99% 였고 짝짓기가 진짜 손을 버림 (카메라 간격 25 cm 라 손바닥 길이가 흔들림). 고친 뒤 같은 녹화 잡힘 46·62% → 97·95%, 진짜 두 손으로 시뮬 큐브 두 개 옮김 |
| [12/3](03_일지/2026-12-03.md) | 손이 A4 밖에서도 잡히게: 원인은 카메라 겨냥(두 손 자리 39~42% 만 같이 보임). 마커 종이(ArUco), 손에 드는 렌즈 보정 종이(초점 1113 / 1038 px), 밝기 자동, 들뜬 마커 빼기 |
| [12/1](03_일지/2026-12-01.md) | 로봇팔 두 대를 두 손으로: 시뮬 PiPER 두 대 조종 프로그램, 두 팔 부딪힘 막기, 물체 동시에 옮기기 4/4, 막대 같이 들기 4/4 |
| [11/30](03_일지/2026-11-30.md) | 실물 팔 없이 시뮬 PiPER 로 웹캠 조종 확인: 연구실 PC 프로그램에 시뮬 팔, 가짜 손으로 정육면체 옮기기 2/2, 바탕화면 아이콘 |
| [11/27](03_일지/2026-11-27.md) | Point Policy 방식으로 다시 만들기: 사람 손 영상 → 시뮬 PiPER (가짜 손 시범 40개로 새 자리 47/50), placo 역기구학, 80 cm 카메라 기둥 |
| [11/26](03_일지/2026-11-26.md) | 석사형 VR 조종 방식에 맞춤: 200 Hz follower, MIT 모드, 3차 중간 점 (켜는 옵션, 가상 팔로만), 시범 기록을 석사형 tinybc 형식(zarr)으로 바꾸는 변환기 |
| [11/23](03_일지/2026-11-23.md) | 웹캠 PiPER 조종: SPACE 를 눌러도 팔이 그대로, B 로 돌아가면 그리퍼도 닫힘, 집게가 손바닥이 향하는 쪽을 따라 돎. B 가 책상에 닿은 일과 고친 것 |
| [11/20](03_일지/2026-11-20.md) | 처음 자세로 돌아가는 B 버튼 (실물 1.75초, 관절 차 0.2° 안), 떨림 거르기 (가상 손 3.4 → 1.3 mm), 바탕화면 아이콘 |
| [11/15](03_일지/2026-11-15.md) | 웹캠으로 PiPER 원격조종: 노트북 카메라가 손을 재고 연구실 PC 가 팔을 움직임 |
| [11/4](03_일지/2026-11-04.md) | 95% 넘었던 블록 장면을 지금 기준 · 공개 벤치마크와 견줌, 실물 PiPER 연결 코드 |

| 주간보고 | 내용 |
|---|---|
| [12/18](09_주간보고/2026-12-18/) | 손 점을 Point Policy 처럼 줄임, 첫 80 cm 스탠드에 웹캠, 두 번째 스탠드 출력 시작. 다음은 두 번째 스탠드 설치, 줄인 손 점으로 두 팔 조종 |
| [12/11](09_주간보고/2026-12-11/) | 웹캠이 손을 자주 놓치던 문제 고침, 두 손으로 시뮬 로봇팔 두 대를 움직여 큐브 두 개 옮김, 80 cm 카메라 스탠드 출력 시작. 다음은 스탠드에 달고 다시 시험, MediaPipe 손 점 줄이기 |
| [12/4](09_주간보고/2026-12-04/) | Point Policy 시뮬로 해 봄, 웹캠 조종을 로봇팔 두 대로 (시뮬), 책상 종이에 QR 코드 같은 마커(ArUco). 다음은 왼손이 안 잡히는 문제 고치고 두 손 시험 |
| [11/27](09_주간보고/2026-11-27/) | 추계학술대회 포스터 출력, 원유로 필터로 손 떨림 줄이기, 로봇 팔 처음 자세 버튼. 다음은 카메라 기둥 3D 프린트 |
| [11/20](09_주간보고/2026-11-20/) | 포스터 완성, 웹캠 두 대 손 키포인트로 실물 PiPER 조종 첫 시험 |

전체 목록: [03_일지](03_일지/README.md) · [09_주간보고](09_주간보고/README.md)

</details>

<details>
<summary><b>장비와 소프트웨어</b></summary>

<br>

| 항목 | 내용 |
|---|---|
| 로봇팔 | AgileX PiPER 6축 + 그리퍼 (WeGo Robotics 공급) |
| 카메라 | 시뮬레이션: 위 1대 + 손목 1대 / 실물 조종: 웹캠 ABKO APC930 2대 (2048×1536, 3D 프린트 80 cm 스탠드) |
| GPU | 연구실 GTX 1080 Ti (11GB), 개인 RTX 4070 Ti (12GB) |
| 소프트웨어 | Ubuntu, Python, PyTorch, LeRobot, MuJoCo (LIBERO), OpenCV, MediaPipe, piper_sdk |

사양별 주의사항: [10_문서/하드웨어.md](10_문서/하드웨어.md)

</details>

<details>
<summary><b>처음 공부한다면: 공부 순서와 문서 난이도</b></summary>

### 여기서 공부하는 것

| 분야 | 구체적으로 |
|---|---|
| 딥러닝 | PyTorch, Transformer, ViT, CLIP/SigLIP, Diffusion · Flow Matching |
| 로봇 | 자유도(DOF), 순기구학 · 역기구학, 회전 표현, 제어 주기와 지연 |
| 모방학습 | Behavior Cloning, Action Chunking, ACT, Diffusion Policy |
| VLA 모델 | OpenVLA, SmolVLA, π0, Hi Robot, MemoryVLA 등 최신 논문 |
| 시뮬레이션 | LIBERO(MuJoCo) 환경에서 정책 평가 |
| 실물 로봇 | AgileX PiPER 6축 로봇팔 제어, 데이터 수집, 정책 실행 |
| 실험 방법론 | 평가 지표 설계, 재현성, ablation, 실험 기록 |

### 공부 순서 (약 3~4개월)

| 단계 | 내용 | 문서 |
|---|---|---|
| 0-A | 진짜 처음이라면 이것부터 (용어를 하나도 모를 때) | [00A_이것부터](01_공부순서/00A_이것부터.md) |
| 0 | 개발 환경 (Ubuntu, CUDA, PyTorch) | [00_환경설정](01_공부순서/00_환경설정.md) |
| 1 | 딥러닝 기초 | [01_딥러닝기초](01_공부순서/01_딥러닝기초.md) |
| 2 | 로봇 기초 | [02_로봇기초](01_공부순서/02_로봇기초.md) |
| 3 | 모방학습과 Action Chunking | [03_모방학습](01_공부순서/03_모방학습.md) |
| 4 | VLA 논문 읽기 | [04_VLA논문](01_공부순서/04_VLA논문.md) |
| 5 | 시뮬레이션 실습 (LIBERO) | [05_시뮬레이션실습](01_공부순서/05_시뮬레이션실습.md) |
| 6 | 실험 방법론 | [06_실험방법론](01_공부순서/06_실험방법론.md) |
| 부록 | 텐서플로우 기초 | [07_텐서플로우](01_공부순서/07_텐서플로우.md) |

같이 보면 좋은 것: [08_수학기초](01_공부순서/08_수학기초.md) (지금부터), [09_연구기본기](01_공부순서/09_연구기본기.md) (1~2개월 뒤), [10_주변분야](01_공부순서/10_주변분야.md) (3개월 뒤). 전체 로드맵과 주차별 일정은 [ROADMAP](01_공부순서/ROADMAP.md), 실습 LAB 6개는 [04_실습](04_실습/README.md), VLA 모델 총정리는 [VLA모델정리](10_문서/VLA모델정리.md)에 있습니다.

### 문서 난이도

| 난이도 | 문서 |
|---|---|
| 아주 쉬움 | [00A_이것부터](01_공부순서/00A_이것부터.md), [용어사전](용어사전.md), [09_연구기본기](01_공부순서/09_연구기본기.md), [06_실험방법론](01_공부순서/06_실험방법론.md) |
| 보통 | [00_환경설정](01_공부순서/00_환경설정.md), [02_로봇기초](01_공부순서/02_로봇기초.md), [LAB 01](04_실습/LAB01_pytorch기초.md), [LAB 03](04_실습/LAB03_로봇수학.md), [LAB 04](04_실습/LAB04_action_chunking.md) |
| 조금 어려움 | [01_딥러닝기초](01_공부순서/01_딥러닝기초.md), [03_모방학습](01_공부순서/03_모방학습.md), [08_수학기초](01_공부순서/08_수학기초.md), [LAB 02](04_실습/LAB02_transformer.md), [LAB 05](04_실습/LAB05_libero_smolvla.md) |
| 어려움 | [04_VLA논문](01_공부순서/04_VLA논문.md), [VLA모델정리](10_문서/VLA모델정리.md) |

모든 문서 맨 앞에 '쉬운 말 요약'이 있습니다. 어려우면 그것만 읽고 넘어가도 됩니다.

### 공부 방식

논문이나 문서를 읽고 다섯 줄로 요약하고, 코드를 직접 돌려 수치를 기록하고, 남에게 설명해 봅니다. 논문 1편, 코드 1개, 일지 1쪽을 한 묶음으로 잡습니다.

### VLA 가 처음이라면

사진을 보고 글을 이해하는 AI 에 로봇을 움직이는 능력을 붙인 모델입니다. "빨간 블록을 컵에 넣어"라고 말하면 카메라 영상을 보고 로봇팔 관절을 어떻게 움직일지 직접 냅니다.
어려운 이유는 세 가지입니다. 글은 틀리면 다시 쓰면 되지만 로봇은 잘못 움직이면 물건을 떨어뜨리고, 모델이 무거우면 느려서 실시간 제어가 안 되고, 사람이 도중에 말을 바꾸면 어떻게 대응할지 정해진 답이 없습니다.

</details>

<details>
<summary><b>내려받기와 이어서 하기</b></summary>

<br>

```bash
git clone --depth 1 https://github.com/kakabab12/LAB-1309.git
```

GIF 와 영상 때문에 전체 기록을 받으면 1.6GB 쯤 됩니다. `--depth 1` 로 마지막 판만 받으면 훨씬 가볍습니다.
시뮬레이션 실험 코드는 연구실 PC 의 `~/smolVLA/` 에 있고, 사본이 [04_실습/05_libero/코드](04_실습/05_libero/코드/)에 있습니다. 처음부터 따라 하는 안내는 [10_문서/이어받기.md](10_문서/이어받기.md), Claude Code 로 이어서 할 때의 맥락은 [CLAUDE.md](CLAUDE.md)에 있습니다.

</details>

## 연락처

<table>
<tr><td><b>이름</b></td><td>이지용 (Jiyong Lee) · 계명대학교 컴퓨터공학전공 · LAB-1309 학부연구생</td></tr>
<tr><td><b>이메일</b></td><td><a href="mailto:yeez0612@naver.com">yeez0612@naver.com</a></td></tr>
<tr><td><b>전화</b></td><td>010-4803-0454</td></tr>
<tr><td><b>GitHub</b></td><td><a href="https://github.com/kakabab12">@kakabab12</a> · 포트폴리오 <a href="https://github.com/kakabab12/My_portfolio">My_portfolio</a></td></tr>
</table>

<sub>이 저장소는 개인 연구 · 공부 기록이며 연구실 공식 문서가 아닙니다.</sub>
