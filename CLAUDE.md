# 이 저장소에서 작업할 때 (Claude용 컨텍스트)

> 다른 PC에서 새 세션을 시작했을 때, 이 파일을 읽으면 그동안의 맥락을 이어갈 수 있습니다.

## 최신 상태 (2026-12-31) — 이것부터

- **12/31 밤: 폴더 16개를 네 묶음으로 다시 나눔.** [1_연구](1_연구/README.md) (1 Point Policy 카메라 1대, 2 Point Policy, 3 SmolVLA, 4 ACT 적재 논문), [2_PiPER_로봇팔](2_PiPER_로봇팔/README.md) (1 설치와 조작법, 2 팔 2대 조종, 3 팔 1대 이전판 = `webcam_piper`, 4 3D 프린트 부품, 5 제원), [3_기록](3_기록/README.md) (일지, 주간보고, 논문리뷰), [4_공부](4_공부/README.md) (공부순서, 실습, 논문노트, 용어사전). 예전 이름과 지금 자리는 첫 화면 README 맨 아래 표에 있음
  - 새 일지는 `3_기록/일지/YYYY-MM-DD.md` → `python 3_기록/일지/make_index.py`. 주간보고는 `3_기록/주간보고/YYYY-MM-DD/`. 배너와 이동 줄은 `assets/readme/pages.py` 를 고치고 `build.py`
  - `1_연구/2_Point_Policy/point_policy` 는 `2_PiPER_로봇팔/2_팔2대_조종/piper_pair` 의 카메라 코드를 같이 씀 (두 폴더를 함께 받아야 함). `autoupdate.py` 는 폴더 이름으로 자기 자리를 찾음
- 12/31: [논문리뷰](3_기록/논문리뷰/README.md) (Point Policy 발표 슬라이드·대본), [Point Policy (카메라 1대)](1_연구/1_Point_Policy_카메라1대/README.md) (지금 하는 연구. 고치는 방법·숫자·코드는 실물 확인 전이라 올리지 않음)를 새로 만듦. SmolVLA 시뮬레이션 실험은 12/30 에 일단락
- 12/22: 캡스톤 실물 사진·영상과 ACT 성공률 요약 표를 찾아 [08/실제시스템_사진영상](1_연구/4_ACT_적재논문/실제시스템_사진영상/README.md) 에 정리 (1층 58/93 = 62.4%, 옆 11/50 = 22.0%, 2층 기록 없음). 전시회 포스터의 186회와 횟수가 다름. 논문·포스터 파일은 그대로. 주간 발표 PDF 10개는 My_portfolio 2026/03 `주간발표/`
- 12/18: 실물 PiPER 한 대 돌아옴 (USB-CAN 하나 `can0`, 펌웨어 S-V1.9-0, 처음 교시 모드 → 전원 껐다 켬). real_home_test 도착 25.2/10.4 cm·B 관절 차 0.32° 안 (가상 팔로 먼저). **팔 2대 프로그램을 실물 한 대로**: pair_server `--can-left none` = 그쪽 가상 팔(robots.Preview), `teleop_pair.py --robot agxbus --can-left none --can-right can0` (오른손 → 실물 오른팔, 카메라 창 2 = 오른팔만). teleop_pair.wait_arms_ready: 실물이면 팔 쪽 안전 Enter 를 받아 답할 때까지 카메라 창을 안 띄움 (먼저 뜨면 키보드가 창으로 가서 Enter 가 안 먹었음). 사용자가 물건을 종이 모서리 원하는 자리에 놓음 ("딱"), 기록 안 해서 오차는 측정 안 함, 오른손 잡힘 73%. 연구실 PC 바탕화면 아이콘 하나 'PiPER 조종' = `piper_pair/start_piper_pair.sh` (CAN 수로 실물 2/실물 1 + 가상 1/물어봄/시뮬, CAN 켜기·교시 확인), 옛 아이콘은 webcam_piper/옛_아이콘. 깃허브에서 받아 쓰기: `setup.sh` (.venv + requirements 에 agx_bus·mujoco + 손 모델), 새 폴더에서 시험 138개 통과 (test_pair 는 로봇 모델 없으면 두 팔 거리 7개 건너뜀), 시뮬은 robot_full.xml 이 없어 안 됨. make_gif_real_log.py (실물 관절 기록 → 시뮬 모델 4K GIF). 일지 [3_기록/일지/2026-12-18.md](3_기록/일지/2026-12-18.md)
- 12/16: 첫 80 cm 스탠드에 카메라 0 (종이 기준 [25, 34, 79] cm), 카메라 2 는 모니터 위 [50, 1, 50] cm, 같이 보이는 곳 63/76%. 두 번째 스탠드 출력 중. 웹캠 기본 해상도 2048×1536 (ABKO APC930, QHD 없음, 1280·2048·2592 보이는 넓이 같음): geometry REF_W=1280·px_scale, StereoHand err 는 1280 기준 px, intrinsics._same_view 로 렌즈 K 늘려 씀, test_res.py 6개. 두 카메라 손 갱신 48.9 → 27.7/s, 정확도 차이는 측정 안 함. 두 웹캠 같이 녹화 15초 두 손 찾음 99/100% → `2_PiPER_로봇팔/2_팔2대_조종/img/손9점_웹캠2대_1216.gif`·mp4 (rec_two_webcams.py, make_gif_hands9.py, 얼굴 쪽 위를 잘라 냄; 원본은 올리지 않음). calib.json(12/9, 1280) 은 옛 자리라 1280 으로 돌리면 손 0% → cam_check 로 다시 저장 필요. 주간보고 12/18 (`3_기록/주간보고/2026-12-18`). 오후 **손목 돌림** (사용자 "가로로 된 물체가 안 잡혀"): teleop_pair `--orient twist` 기본 (O 키, `palm` = 11/23 손바닥 방향), geometry.twist_about (흔들기·돌기 나누기), hand_pair 9점일 때 r["twist"] (기준 손 → 지금 손 회전의 손목→검지 뿌리 축 둘레), Smoother 1€+멈춤 구역+앞 3장면 가운데 값 (12/9 녹화 튐 6·7 → 1·1번), 보내는 값 om·tw, Mapper.twist_goal = grip_orientation(yaw0 − d) 똑바로 아래 (기운 채 돌리면 72가지 중 20~48 못 냄), yaw 이어 따라가 6번 관절 끝에서 멈춤. test_twist.py 9개, fake_pair `--twist` 막대 4/4 (안 돌리면 0/4). 원격 접속(RustDesk) 뒤 test_pair_e2e 를 창 띄워 돌리면 '0.5초 신호 없음' 으로 두 팔 멈춤 (바꾸기 전 코드도, 창 없이는 통과) — 원인 짐작만. 진짜 손 손목 돌림은 아직. 일지 [3_기록/일지/2026-12-16.md](3_기록/일지/2026-12-16.md)
- 12/11: 손 점 21개 → 9개 (Point Policy 공식 코드 points_class.py: 손목 0, 엄지 1\~4, 검지 5\~8), 점을 선으로 이은 그림. **point_policy** (`1_연구/2_Point_Policy/point_policy`): points.py HAND_IDS·HAND_EDGES, 회전 점 `--rot paper9|base4|palm5` (기본 paper9), 로봇 점 `--points v1m|v1|gripper8|gripper8_fixed` (기본 v1m: 5점 중 손가락 끝 두 점이 열림 ±3.5·닫힘 ±1.2 cm), synth_demos `--curl` (마디도 굽힘, truth 7열 = yaw), draw_points.py (figure·demo·eval, sim_scene hand=True 살색 캡슐 손, PiperSim.project). 가짜 시범 40개 처음 보는 자리 50 × seed 둘: A 11/27 91, B 9점 91, E 기본 93, C 집게 8점 81, D 40/50. 손 회전 오차 palm5 6.7° → paper9 3.1°. 시뮬 카메라 ↔ calib 16·38 px 어긋남 (11/27 물체 점 숫자 다시 재야 함 → 12/27 정정: 11/27 숫자는 어긋남 없이 잰 맞는 값이었다. 어긋남은 12/9 보정부터 있었고 렌더러를 고쳐 0.6 px 이하, `1_연구/2_Point_Policy/point_policy/README.md` 12/27 절). **두 팔 조종** (`2_PiPER_로봇팔/2_팔2대_조종/piper_pair`): teleop_pair `--points paper9` 기본 (`all21` 예전), `--rot base4` 기본 (9점 중 0·1·2·5 로 Kabsch, `paper9` = 9점 모두), TAB = 9점 → 손 전체 → 엄지·검지. geometry PAPER9·palm_normal9 (고정 기울기 PALM9_SIDE −0.642, UP 0.767, 녹화 셋 9,052장면)·hand_summary9, hand_pair chirality9·palm_length (PALM9_SCALE 1/1.025)·기준 손 10장면. 화면: 9점 선, 엄지 끝 주황·검지 끝 노랑, 집게 점 5개 하늘색, 0.15초 안 손 그림 (깜빡임 고침). bench_points.py (12/9 녹화: 잡힘 97·95 → 96·94%, 방향 바뀜 13.9 → 8.3°). test_pair 37, test_geometry 64, test_pair_e2e 9점·21점·rot paper9 통과. 진짜 손 9점 조종은 아직. 일지 [3_기록/일지/2026-12-11.md](3_기록/일지/2026-12-11.md)
- 12/1: 팔 2대 조종 [팔 2대 조종](2_PiPER_로봇팔/2_팔2대_조종/README.md) (사용자 "2대 기준으로", 따로 이름을 만들어 올림). `piper_pair/` = 연구실 PC `~/smolVLA/webcam_piper` 의 팔 2대 파일 + 한 대 부품 사본. teleop_pair.py (두 손 → 두 팔), hand_pair.py (짝짓기·왼오른·손 크기 거르기), pair_server.py (저절로 켜짐, robot_server.main 을 ctx 로 스레드 둘, UDP 5006·5007 은 이 컴퓨터 안만, 기록 한 파일 l_/r_), pair_guard.py + kin/pair_capsules.json (2 cm 멈춤, 8 cm 느려짐), sim_pair.py (밑동 사이 0.5 m, cubes·bar), fake_pair.py, test_pair 27개, test_pair_e2e (그린 손 영상, MediaPipe 가 실제로 찾음). 시뮬 각본 손 물체 4/4·막대 4/4, 엇갈리기 닿음 0. 카메라는 종이 앞 60·좌우 30·높이 80 cm 로 옮겨야 두 손이 다 보임(계산). 진짜 두 손·실물 두 대는 아직. 11_ 의 한 대 사본은 그대로 둠. 일지 [3_기록/일지/2026-12-01.md](3_기록/일지/2026-12-01.md)
- 11/30: 실물 PiPER 를 석사형이 가져가서 웹캠 조종을 시뮬로 — 최종은 **프로그램 하나** `teleop.py --robot sim` (`--sim-args "..."` 로 robot_server 옵션, `--no-sim-viewer`): robot_server.main(argv, srv=net.LocalServer()) 을 teleop 안 스레드로, `net.LocalLink` 로 메모리 주고받기. webcam_piper/.venv 에 mujoco 3.8.1 (11/30 설치). `sim_arm.py` (point_policy PiperSim + 실시간 물리 스레드 + 손목 robot0_eye_in_hand·앞 카메라 + MuJoCo 창 N = 새 자리 + 목표 속도 앞먹임), 기록에 sim_cube·sim_lifted·sim_on_pad. 따로 켜는 `robot_server.py --robot sim` 도 남음. `fake_hand.py` (기본 같은 프로그램 안, `--script cube` / `--replay`, `--target` 이면 UDP). 바탕화면 'PiPER 시뮬 조종' `start_piper_sim.sh` (창 하나, 실물 아이콘과 같은 속도 제한). 각본 손 모두 판 위 (집게 끝 가운데값 1.1 mm), 11/16 실제 손 80초 재생 blocked 0. MuJoCo 창 코어 덤프라 시뮬은 저장 뒤 os._exit. 진짜 손으로 시뮬 조종은 아직. 일지 [3_기록/일지/2026-11-30.md](3_기록/일지/2026-11-30.md)
- 11/27: 논문 Point Policy 방식을 따로 만듦 [1_연구/2_Point_Policy/point_policy](1_연구/2_Point_Policy/point_policy/README.md) — 사람이 진짜 물체를 옮기는 영상(카메라 두 대) → 손 21점(MediaPipe)·물체 점(첫 장면에 찍고 CoTracker3) → 삼각측량 → 엄지·검지 가운데 = 집게 끝, 7 cm 기준 → 로봇 점 5개 → 점 토큰 트랜스포머(지난 10, 앞 20걸음, 6 Hz) → 시뮬 PiPER. 가짜 손 시범 40개로 처음 보는 자리 47/50. placo 역기구학 `--ik placo` (point_policy/.venv, 방향 무게 0.001: 1 cm 넘게 틀린 곳 0/240, 1.1 ms). 찬혁님 URDF 와 시뮬 모델은 집게 끝 가운데값 7 mm 다름. 진짜 손 시범은 아직. 일지 [3_기록/일지/2026-11-27.md](3_기록/일지/2026-11-27.md)
- 11/26: 웹캠 PiPER 를 석사형(찬혁님) VR 조종 tinybc (github chanhyuk-jung/tinybc, faster) 에 맞춤 — `robot_server --follower-hz 200 --mode mit --kp 5 --kd 0.8 --profile cubic` (stream.py, 켜는 옵션, 가상 팔만), 기록에 qvel·grip_force, `to_tinybc.py` 로 ep_XXX.npz → tinybc zarr (석사형 data.py 로 열어 구조·설정·값 같음 확인, 로봇 카메라 2대 필요 `--wrist-cam --top-cam`). test_geometry 64, test_tinybc 10. 실물 MIT 는 아직. 일지 [3_기록/일지/2026-11-26.md](3_기록/일지/2026-11-26.md)
- 11/23: 웹캠 PiPER — B 로 처음 자세에 가면 그리퍼 닫힘 (`--home-grip close` 기본, `keep` 이면 예전), 집게가 손바닥 방향을 따라 돎 (geometry.palm_normal, mapping.approach_from_palm, `--down-only` 로 끔). 가상 팔: 옆 54\~56°, 위로 뒤집으면 +5 cm 63°·+20 cm 91°. PiPER J5 ±69° 라 집게 끝 16 cm 아래에서는 70\~120° 가 한계, 똑바로 위는 35 cm 넘게. 먼저 들고 나서 돌기, 팔 마디가 책상 1 cm 안이면 멈춤. 오후: 처음 자세 다시 저장(사용자가 고친 자세, 11/20 은 home_pose_1120.json), SPACE 때 자세 그대로 (`--start keep` 기본: SPACE 뒤 첫 손 = 지금 집게 자세, 이후 손이 움직인·돈 만큼, 그리퍼는 손가락 1 cm 넘게 움직여야, `--start paper` = 예전). 같은 오후 실물 B 가 책상에 박고 대기 모드로 힘 빠짐 (저장 자세 모델 −0.8 cm, 책상은 모델보다 \~1 cm 높음) → B 목표를 모델 책상 위 3 cm 까지 들어 올림 (`home.safe_target`, `--home-clear`), 길은 1 cm 아래 금지. test_geometry 53개. 고친 뒤 실물은 아직. 일지 [3_기록/일지/2026-11-23.md](3_기록/일지/2026-11-23.md)
- 11/20: 웹캠 PiPER 실물 조종 — 처음 자세 버튼 B (`save_home.py` 로 저장, 실물 1.75초·관절 차 0.2° 안), 떨림 거르기 (멈춘 손 가상 3.4 → 1.3 mm, 진짜 손은 아직), 종이 + = 처음 자세 집게 끝 (SPACE 때 15 cm 앞으로 가던 것), 바탕화면 아이콘 `start_piper.sh`. 카메라 두 대 삼각측량 `--cam2`. 남은 것: 손을 들어도 팔이 안 올라감(원인 미확인), 진짜 손 떨림 측정. 일지 [3_기록/일지/2026-11-20.md](3_기록/일지/2026-11-20.md)
- 11/15: 웹캠 PiPER 원격조종 [2_PiPER_로봇팔/3_팔1대_조종_이전판](2_PiPER_로봇팔/3_팔1대_조종_이전판/사용설명서.md) — My_portfolio 2026/05 웹캠 조종(SO-ARM101)을 PiPER 용으로. 11/16 부터 손 전체로 쥠: 엄지 끝 ↔ 네 손가락 끝 가운데의 가운데(집기점) 위치 → 집게 끝 1:1, 엄지·손가락 줄 = 집게가 닫히는 줄 (6번 관절 끝에서 멈춤, 반 바퀴 안 돎). 보정은 A4 모서리 + 손을 종이 위에 펴서 올려놓기. 노트북 `teleop.py --send` → 연구실 PC `robot_server.py` (UDP, 0.5초 끊기면 멈춤). 운동학은 numpy 만 (mujoco 와 1e-15 차). 그린 손·가상 팔로만 시험, 실제 카메라 오차와 실물은 아직. 11/16 검토: 엉뚱한 첫 장면에 묶이던 버그와 손 3D 거울상(방향 30° 틀어짐)을 고침, MediaPipe 손 3D 가 점마다 3\~6 mm 틀리면 집기점 중간값 0.7\~1.5 cm. 11/16 오후: 노트북 Claude 용 순서 [노트북_실행.md](2_PiPER_로봇팔/3_팔1대_조종_이전판/노트북_실행.md), `check_setup.py` (점검·`--robot-pc`·`--report`), P 위치 확인 키, MediaPipe 'Left'/'Right' 표시를 보정 때 재서 씀 (새 판 MediaPipe 1.2.3·OpenCV 5.0 과 옛 판 둘 다 시험). 일지 [3_기록/일지/2026-11-15.md](3_기록/일지/2026-11-15.md)
- 11/4: 실물 PiPER 연결 코드 [PiPER 로봇팔](2_PiPER_로봇팔/README.md) (시뮬 팔로 코드 길만 확인, 실물은 아직), 95% 블록 장면·지금 기준·공개 벤치마크 비교 [1_연구/3_SmolVLA/문서/기준과_벤치마크_비교.md](1_연구/3_SmolVLA/문서/기준과_벤치마크_비교.md)
- 11/5: U20CAM 손목 카메라 마운트 STL [2_PiPER_로봇팔/4_3D프린트_부품/손목카메라_마운트_U20CAM](2_PiPER_로봇팔/4_3D프린트_부품/손목카메라_마운트_U20CAM/README.md) — 0–70·0–100 mm 그리퍼 두 형, 시뮬 eye_in_hand 자리 (link6 (-70,0,~24) mm), 그리퍼 탭 M3 2개. CAD·MuJoCo 검사만, 뽑아 끼워 보지 않음. U20CAM 세로 시야 약 60° 추정 → 시뮬 75° 정사각형과 다를 수 있음
  - 11/5 오후: 나사 없는 형 (`*_snap.stl`, `cad/u20cam_mount_snap.py`) — 핀 2개가 탭 구멍(2.5 mm, 관통)에, 50 mm 휘는 팔의 15° 턱이 탭 끝을 누름. 보드는 고정 턱 + 걸쇠 + 돌기 2개. 이것도 CAD·MuJoCo 검사만
- 11/4 오후: PiPER 조작법·설치법 [설치와 조작법](2_PiPER_로봇팔/1_설치와_조작법/README.md) (공식 piper_sdk·WeGo 자료 정리, 연구실 PC 에서 설치·명령 확인, 예제 4개는 가짜 SDK 로만 확인). 펌웨어 S-V1.8-8 이상이면 piper_sdk 0.7.0a1 + V3 (real_piper 설정 `sdk_interface`). 이번 주 주간보고 주제
- 지금 기준 최고: w11m·w12m + 다듬기 일 1개 81% (150장면), VLA 혼자 31\~33%, 끼어들기 깊이 2·3 은 0\~2/60. 세부 진행은 `~/smolVLA/HANDOFF.md` 맨 위 절

## 10/29 상태

- 무대: PiPER 디지털 트윈의 여러 모양·N개 장면. 설정 파일(`piper_sim/worlds/{default,random,many}.json`)로 만들고, 받침대 없음(`PIPER_NOPED=1`), 지연 9스텝(0.45초)
- 연구 장면 (10/22~): A 를 옮기는 도중 B 명령이 오면 A 를 가까운 빈 자리에 내려놓고 B 를 한 뒤 다시 A. 처음 자세로 돌아가지 않음
- 성적 (10/29, w8, 일 1개 = 세 설정 × 50장면): VLA 혼자 3cm 34/150 · 판 안 48, VLA + 다듬기 3cm 85/150 · 판 안 92 (다듬기가 바꾼 동작 18.5%). 일 2개 둘 다 성공 10/60 (기본 5/20)
- 목표 (10/29 사용자): 일 2개가 아니라 물체 N개를 끼어들기로 모두 옮기는 것까지 95%. 10/29 밤 piper-w9 (손목 카메라를 가린 로봇 가리개, w9, 일 3개 기준)
- 보고할 때는 'VLA 혼자'와 'VLA + 다듬기(보조)'를 따로, 3cm 와 판 안을 둘 다 적는다
- 한눈에: [README](README.md), 결과 [1_연구/3_SmolVLA/결과물/PiPER](1_연구/3_SmolVLA/결과물/PiPER/README.md), 일지 목록 [연구 일지](3_기록/일지/README.md), 주간보고 [주간보고](3_기록/주간보고/README.md)
- 연구실 PC 의 세부 진행: `~/smolVLA/HANDOFF.md` (맨 위 절이 최신)
- 10/29 에 맨 위에 있던 문서 9개를 [SmolVLA 문서](1_연구/3_SmolVLA/문서/README.md)로 옮겼다. 아래 절들은 10/3 이전 기록이다

## 10/3 기준 상태

- 목표: 28개 항목(단독 10, 전환 12, 재개 6) 각각 95% 이상, 실제 로봇 조건(1080 Ti 지연 0.56초), 평가는 학습에 안 쓴 새 배치(장면 1000번대) 100장면
- 방향 (사용자 승인): A) LIBERO-Goal(Panda) 본 결과는 끝까지 만들어 기록용·비교용으로 남김, B) 앞으로의 기준 로봇은 **PiPER (WeGo Robotics 공급)** — 시뮬레이터 디지털 트윈 → 실물
- 요약: [현재상태.md](1_연구/3_SmolVLA/문서/현재상태.md) 0절, [교수님_보고_요약.md](1_연구/3_SmolVLA/문서/교수님_보고_요약.md), 최근 일지 [10/3](3_기록/일지/2026-10-03.md), [10/2](3_기록/일지/2026-10-02.md), 로봇 제원 [로봇팔 제원](2_PiPER_로봇팔/5_로봇팔_제원/README.md)
- 연구실 PC 의 세부 진행: `~/smolVLA/HANDOFF.md`
- 아래 "현재 진행 상황"·"진행 중" 절은 9/18 기록이다

## 연구를 이어받는다면 먼저 읽을 것

| 문서 | 내용 |
|---|---|
| **[이어받기.md](1_연구/3_SmolVLA/문서/이어받기.md)** | **다른 PC에서 앞 맥락 없이 시작하는 전체 안내.** 설치 → 지금 돌고 있는 것 → 결과 읽는 법 → 하면 안 되는 것 |
| [현재상태.md](1_연구/3_SmolVLA/문서/현재상태.md) | 성적표·열린 길·닫힌 길 한 장 요약 |

⚠️ 실험 코드는 **이 저장소가 아니라 연구실 PC 의 `~/smolVLA/`** 에 있습니다.
사본이 [1_연구/3_SmolVLA/코드/](1_연구/3_SmolVLA/코드/) 에 있습니다.

## 사용자

- 계명대학교 **학부연구생** (LAB-1309), 이지용
- **당분간 공부 중심** — 연구는 목표로만 두고 기초부터 진행 중
- 이전 경험: 광명테크 인턴(배리어프리 키오스크) — 일반 웹캠으로 **MiDaS 단안 depth를 CPU에서 실시간 구동**,
  안구간거리·MediaPipe 월드 랜드마크 기반 **핀홀 모델 거리 추정**, 1€ 필터, 렌즈 초점거리 추정.
  포트폴리오: github.com/kakabab12/My_portfolio (2026/01. 광명테크 인턴 - 배리어프리 키오스크)
- 실측으로 설정을 정하고 개발 일지를 남기는 습관이 있음
- **한국어로 대화**

## 연구 목표 (공부하면서 준비 중)

**로봇이 태스크 도중 새 지시를 받았을 때 자연스럽게 다음 태스크로 전환하기.**
특히 **물체를 잡은 상태에서의 전환**에 집중. 자세한 내용은 [연구주제.md](1_연구/3_SmolVLA/문서/연구주제.md).
제안 방법 설계: [제안방법_초안.md](1_연구/3_SmolVLA/문서/제안방법_초안.md) · 실험 결과 한 장 요약: [1_연구/3_SmolVLA/LIBERO_실험](1_연구/3_SmolVLA/LIBERO_실험/README.md)

## 제약 (2026-09-16)

- **전환할 때 초기 자세로 복귀하면 안 됨** (캘리브레이션/리셋이 되어버림)
- **사람처럼 자연스럽게 이어져야 함** (stop-and-go 금지)
- 물체를 아무 데나 내려놓는 것은 허용
- → 스크립트 `retreat` 은 **진단·상한용**이지 최종 방법이 아님. 자세한 내용은 [연구주제.md](1_연구/3_SmolVLA/문서/연구주제.md)

## 확정된 사항

| 항목 | 결정 | 비고 |
|---|---|---|
| 모델 | **SmolVLA (0.45B)** | π0, TurboVLA, VLA-Adapter 검토 후 결정 |
| 프레임워크 | **LeRobot** | 모델 로딩용으로 사용, 실험 루프는 직접 작성 |
| 시뮬레이션 | **LIBERO-Goal** | 같은 장면·다른 지시라 전환 실험에 최적 |
| 실물 로봇 | **AgileX PiPER** (6축+그리퍼) | 연구실 보유. WeGo-Robotics/lerobot_robot_piper 플러그인 |
| 카메라 | 일반 **USB 카메라 2대** | RealSense 사용 안 함 |
| depth | Depth Anything V2 Small (단안) | **후순위** 비교 실험 |
| 동작 표현 | **끝단 좌표 + 그리퍼 = 7차원** | 로봇 종류와 무관하게 |
| 기준 모델 | ACT (80M) | 언어 없는 최소 기준 |

## 하드웨어

| 장비 | 사양 | 주의 |
|---|---|---|
| **지금 실험이 도는 PC** | GTX 1080 Ti (11GB, Pascal), Ubuntu 22.04.5 | ⚠️ cu128/CUDA 13 미지원 → **cu126 빌드**. bf16 불가(fp32). 실측: PyTorch **2.10.0+cu126**, 드라이버 580 정상 |
| **새 서버** (2026-09-23 예정) | **RTX 2080 Ti ×2** (11GB×2, Turing), SSH 전용 | bf16 **불가**, fp16 텐서코어는 있음(1080 Ti 보다 빠름). **GPU 2장이라 실험을 동시에 2개** 돌릴 수 있음 → [서버설치.md](1_연구/3_SmolVLA/문서/서버설치.md) |
| 실물 로봇 | AgileX PiPER (6축+그리퍼) | 연구실 보유 |
| OS | LIBERO와 PiPER 플러그인 모두 **Linux 필요** | |

⚠️ **추론 시간을 재는 실험만은 GPU 를 혼자 써야 합니다** — 나눠 쓰면 값이 부풀려집니다 (2026-09-18 실제로 겪음).

⚠️ **결과는 그 컴퓨터에만 있습니다.** 코드·문서는 GitHub 에 있지만 측정 결과(`outputs/`)는 없습니다.
핵심 JSON 만 모으면 **6MB** 이니 주기적으로 백업하세요 → [서버설치.md §7](1_연구/3_SmolVLA/문서/서버설치.md)

## 현재 진행 상황

- [x] 연구 방향·모델·환경 선택 완료
- [x] 공부 커리큘럼 문서화 (이 저장소)
- [ ] **LAB 01~04 실습** ← 지금 여기 (1-1 PyTorch 기본 ✅, **1-3 Transformer 직접 구현 ✅**, 1-2 CNN·ViT 남음 — [코랩 노트북 준비됨](4_공부/실습/03_cnn_vit/README.md))
- [x] Ubuntu 환경 구축 (연구실 PC, LeRobot 0.4.4 + hf-libero)
- [x] LIBERO-Goal 기준 점수 측정 → **74%** (10 태스크 × 10회, `n_action_steps=10`)
- [x] 첫 전환 실험 → [1_연구/3_SmolVLA/LIBERO_실험/switch_experiment](1_연구/3_SmolVLA/LIBERO_실험/switch_experiment/README.md), [일지](3_기록/일지/2026-09-14.md)
  - chunk 처리(flush/keep/blend)는 B 성공률 18~39%로 차이 없음
  - 내려놓고 초기 자세 복귀 후 전환(retreat)만 B 82\~92%, A 재개 50\~72%
  - ~~지배 변수는 전환 시점의 로봇 자세~~ → 9/17 가설 검증으로 수정: 실제 전환에서 자세 거리는 성공을 예측 못 함 (지시 이해는 됨)
- [x] 자세 민감도 측정 (2026-09-16) → 위치 10cm에서 43%, **손목 30도에서 17%** ([일지](3_기록/일지/2026-09-16.md))
- [x] retreat ablation (2026-09-17) → 초기 **위치로 되돌리는 동작**이 효과적 (ret_pos 64%, ret_rot 12%, retreat 89%). 단 "멀어서 실패" 인과는 미확인
- [x] LoRA 1차 (1080 Ti) → 실패, 데이터 편향 (32%→32%, 태스크 1 100%→60%)
- [x] 가설 검증 (2026-09-17): 실제 전환에서 **팔 위치 거리로는 성공이 안 갈림** (r=+0.14). 장면이 16~31%, 나머지는 시도마다의 무작위성 → 학습한 판정기(V-GPS/Q-Planning)·노이즈 조종(DSRL)이 유망
- [x] 학습 없는 전략 (2026-09-17): **rtc 18%** (A 방향으로 끌려감, 매끄럽지만 틀림), **bon 34%** (flush 32% 와 차이 없음)
- [x] 추론 지연 실험 (2026-09-18): **0.5초 지연에 90%→12%**, RTC 는 지연 있을 때만 이득(12→28%). **1080 Ti 단독 추론 560ms = 11.2스텝 → 실측 지연이 무너지는 구간과 일치.** 지금까지 수치는 낙관적, 저사양 대응 필수
- [x] LoRA 2차 (2026-09-18): **망각은 회복**(태스크 1 60→100%, 기본 90%)했지만 **전환은 32→31%** (p≈0.80) — self-imitation 한계
- [x] 판정기 V vs Q (2026-09-18): AUC 0.9318 vs 0.9321 → **동작을 알려줘도 예측이 안 나아짐.** bon 실패의 설명
- [x] ⚠️ 선행 연구 [SwitchVLA](4_공부/논문노트/SwitchVLA.md) **본문 정독 → 차별점 확정** ([연구주제.md](1_연구/3_SmolVLA/문서/연구주제.md))
  - advance 모드가 "기준 시작 자세로 선형 보간" = 우리 제약 위반 → 우리는 `rollback` 만 사용
  - 부록 C: 전환 시연 50~100개 추가해도 효과 미미 → **우리 LoRA 정체를 설명**
- [x] [ReSteer](4_공부/논문노트/ReSteer.md) (2026-03) 발견 — 조종 가능성을 **CMI** 로 재는 방법. LIBERO-Goal 기준선 π0.5 0.403 / OpenVLA-OFT 0.252 / MolmoACT 0.295, **SmolVLA 는 미측정** (우리가 채울 자리)
- [x] [기억·재개 조사](4_공부/논문노트/기억과_재개_조사.md): MEMOBench(2026-09) 등 최신 기억 벤치마크에도 **중단 후 재개가 없음** → 우리 자리 확인
- [x] **실패의 정체 규명 (2026-09-18)**: 물체는 100% 놓고, B 경로의 60~80%까지 가서 **좁은 영역에서 왕복(idling)**. 실패의 80%·성공의 22% → [보고서](1_연구/3_SmolVLA/LIBERO_실험/failure_mode/README.md)
  - 이 현상의 이름이 [policy idling](4_공부/논문노트/PIP-Policy-Idling.md) 이고, PIP 논문(84.9%)을 **새 설정에서 독립 재현**
  - **PIP 의 해결책이 초기 자세를 참조** → 우리 제약과 충돌 → **흔들기 4방향 ablation 이 우리 기여**
- [ ] 오라클 Best-of-N — 후보 선택의 상한 (실행 중)
- [ ] `rollback` 전략 — 최근 동작 역순으로 되돌려 놓기 (초기 자세 복귀 없음) (대기)
- [ ] 실측 지연 11스텝을 넣은 최종 평가 (대기)
- [ ] SmolVLA 조종 가능성(CMI) 측정 (대기)

## 진행 중 (자동 실행, 2026-09-18)

연구실 PC `~/smolVLA/HANDOFF.md` 에 세부 상태가 있습니다. GPU 1개라 **하나의 큐 스크립트**로 순차 실행합니다.

```
oracle_bon.py  →  run_queue.sh   (로그: outputs/queue.log)
```

| # | 내용 | 무엇을 정하나 |
|---|---|---|
| 1 | `rollback` 평가 | 어려운 쌍에서 retreat(75%)에 가까운가 + 제약 준수(`home_dist_after_cm`) |
| 2 | **흔들기 4방향** (lift/reverse/random/home) | **초기 자세 참조 없이 idling 을 깰 수 있는가** ← 우리 고유 기여 |
| 3 | 노이즈 시드 검증 | 좋은 시드가 미사용 에피소드에서도 좋은가 |
| 4 | 조종 가능성 CMI | 쥐면 지시가 안 들리는가 |
| 5 | 실측 지연 11스텝 | 공정한 최종 조건 |
| 6~8 | 영상 / 잦은 재추론 / A재개 통제 | 보조 |

⚠️ **돌아가는 동안 `switch_experiment.py` 를 수정하지 말 것** (2026-09-18 교훈)

## 문서 지도

| 필요할 때 | 문서 |
|---|---|
| 전체 계획 | [README.md](README.md), [4_공부/공부순서/ROADMAP.md](4_공부/공부순서/ROADMAP.md) |
| 단계별 공부 | `4_공부/공부순서/00~10` |
| 실행 가능한 실습 | `4_공부/실습/LAB01~LAB06` |
| 모델 비교 | [VLA모델정리.md](4_공부/논문노트/VLA모델정리.md) |
| 장비 주의사항 | [하드웨어.md](1_연구/3_SmolVLA/문서/하드웨어.md) |
| 용어 | [용어사전](4_공부/용어사전.md) |
| 진행 기록 | `3_기록/일지/` (연구), `3_기록/일지/공부/` (코랩 실습) |

## 작업할 때 참고

- 새 문서는 기존 형식(표 + 체크리스트 + 실행 가능한 코드)에 맞추기
- 코드를 문서에 넣기 전에 **실제로 실행해서 확인**할 것 (LAB 01~04는 검증 완료)
- 수치를 인용할 때는 **출처와 측정 환경**을 함께 적기
- 범위가 넓어지지 않게 — 핵심은 **태스크 전환**, 나머지는 후순위
