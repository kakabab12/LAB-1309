"""README 배너에 들어갈 글과 그림 목록. 고친 뒤 `python3 assets/readme/build.py` 를 돌린다.

kind: hero = 사진 배너, banner = 선 그림 배너, small = 하위 문서용 작은 배너
pics: (파일, 움직이는 그림이면 몇 번째 장면 0~1, 자를 자리 왼쪽·위·오른쪽·아래 비율)
"""
HOME = "KMU CVPR LAB-1309"
YT = "https://www.youtube.com/shorts/RBSCCwu8Yuc"
PF = "https://github.com/kakabab12/My_portfolio"
PAPER = "1_연구/4_ACT_적재논문/논문/제출_1014/미리보기/1_프로시딩게재용_교수님1014반영.pdf"
POSTER = "1_연구/4_ACT_적재논문/논문/포스터/포스터_ACT적재_90x120cm.pdf"
R = "1_연구/3_SmolVLA/결과물/img/"
T = "2_PiPER_로봇팔/2_팔2대_조종/img/"
two = (T + "시뮬_팔2대_4k.gif", .5, (.14, .13, .86, .73))
hands = (T + "손9점_웹캠2대_1216.gif", .5, (0, .14, .5, 1))
world = (R + "stage_piper_world.png", 0, None)
blocks = (R + "stage_piper_blocks.png", 0, None)
panda = (R + "stage_libero_panda.png", 0, None)
act = ("1_연구/4_ACT_적재논문/실제시스템_사진영상/1층_ACT.gif", .5, None)
sim_act = ("1_연구/4_ACT_적재논문/결과/그림/stack_final_front.png", 0, (0, .09, 1, 1))
pp = ("1_연구/2_Point_Policy/point_policy/img/pp_sim_4k.gif", .5, (.1, .12, .9, 1))

PAGES = {
    "README.md": dict(slug="home", kind="hero", eyebrow="KMU CVPR LAB-1309  ·  계명대학교 학부연구생 이지용의 연구 기록",
                      title="로봇팔에게\n일을 가르치는 연구", sub="말로 시키기, 사람 손 영상으로 가르치기,\n손으로 조종하기를 PiPER 로 해 보고 있습니다",
                      chips=["SmolVLA", "Point Policy", "PiPER", "MuJoCo"], pics=[world, two, hands, act], layout="grid", stats="stats_home",
                      buttons=[("실물 시연 영상", "play", YT, 1), ("모델별 결과", "chart", "1_연구/3_SmolVLA/결과물/README.md"), ("논문 PDF", "doc", PAPER), ("포스터 PDF", "doc", POSTER),
                               ("연구 일지", "book", "3_기록/일지/README.md"), ("포트폴리오", "home", PF)]),
}


def add(path, slug, kind, eyebrow, title, sub, **k):
    PAGES[path + "/README.md"] = dict(slug=slug, kind=kind, eyebrow="KMU CVPR LAB-1309  ·  " + eyebrow, title=title, sub=sub, **k)


# 폴더는 네 묶음 (2026-12-31 에 16개를 다시 나눔). slug 는 그림 파일 이름이라 예전 번호 그대로 둔다

add("1_연구", "g1", "banner", "1", "연구", "지금 하는 연구부터 차례로, 주제마다 코드와 결과를 모았습니다", motif="vla")
add("1_연구/1_Point_Policy_카메라1대", "16", "banner", "1 연구  ·  지금 하는 연구", "Point Policy (카메라 1대)", "사람이 맨손으로 일하는 영상을 카메라 한 대로 찍어 로봇을 가르칩니다", motif="hand_arm")
add("1_연구/2_Point_Policy", "11_point", "hero", "1 연구", "사람 손 영상으로\n로봇 가르치기", "논문 Point Policy 방식을 PiPER 에 맞춰\n시뮬레이션으로 확인했습니다", name="Point Policy",
    chips=["2026.11 ~ 12", "Point Policy", "시뮬 PiPER"], pics=[pp], layout="one")
add("1_연구/3_SmolVLA", "15", "hero", "1 연구", "말로 시키는 로봇팔\nSmolVLA", "일하는 도중 새 명령을 받아도 이어서 해내기,\n9월부터 12월까지의 코드와 결과입니다",
    name="SmolVLA", chips=["2026.09 ~ 12", "SmolVLA", "PiPER", "시뮬레이션"], pics=[world, blocks, panda, (R + "readme_demo_w6r_s1020.gif", .5, (.12, .06, .8, .9))], layout="grid")
add("1_연구/4_ACT_적재논문", "08", "hero", "1 연구  ·  학술대회 논문", "ACT 로 통을\n순서대로 쌓기", "시연을 일정하게 만들면 얼마나 좋아지는지\n시뮬레이션으로 다시 재서 논문으로 냈습니다",
    name="ACT 적재 논문", chips=["대한전자공학회 2026", "ACT", "SO-101"], pics=[sim_act, act], layout="tall",
    buttons=[("논문 PDF", "doc", PAPER, 1), ("포스터 PDF", "doc", POSTER), ("시뮬레이션 코드", "code", "1_연구/4_ACT_적재논문/코드/README.md"), ("실제 시스템 사진과 영상", "play", "1_연구/4_ACT_적재논문/실제시스템_사진영상/README.md")])

add("2_PiPER_로봇팔", "11", "hero", "2", "PiPER 로봇팔", "설치하고, 손으로 조종하고, 부품을 출력하는 데\n필요한 것을 모았습니다",
    chips=["PiPER", "MediaPipe", "3D 프린트"], pics=[hands, two], layout="two",
    buttons=[("실물 시연 영상", "play", YT, 1), ("설치와 조작법", "book", "2_PiPER_로봇팔/1_설치와_조작법/README.md"), ("팔 두 대 조종 (지금 기준)", "code", "2_PiPER_로봇팔/2_팔2대_조종/README.md")])
add("2_PiPER_로봇팔/1_설치와_조작법", "12", "banner", "2 PiPER 로봇팔", "설치와 조작법", "PC 에 설치하고 CAN 으로 연결해 팔을 움직이는 순서입니다", motif="can")
add("2_PiPER_로봇팔/2_팔2대_조종", "13", "hero", "2 PiPER 로봇팔", "두 손으로\n로봇팔 두 대 조종", "왼손은 왼팔을, 오른손은 오른팔을 움직이고\n두 팔이 부딪히지 않게 막습니다",
    name="PiPER 팔 2대 조종", chips=["2026.12", "MediaPipe", "삼각측량", "MuJoCo"], pics=[two, hands], layout="two", stats="stats_13",
    buttons=[("사용 설명서", "book", "2_PiPER_로봇팔/2_팔2대_조종/사용설명서.md", 1), ("실물 한 대 시험", "chart", "#실물-한-대로-1218"), ("설치와 CAN 연결", "code", "2_PiPER_로봇팔/1_설치와_조작법/README.md")])
add("2_PiPER_로봇팔/3_팔1대_조종_이전판", "11_webcam", "hero", "2 PiPER 로봇팔  ·  이전판", "웹캠으로\nPiPER 한 대 조종", "카메라로 손을 재고 연구실 PC 가 팔을 움직여\n시범을 기록합니다", name="팔 1대 조종 (이전판)",
    chips=["2026.11", "MediaPipe", "CAN"], pics=[("3_기록/주간보고/2026-11-20/그림_손_조종화면.png", 0, (0, .22, .42, 1))], layout="one")
add("2_PiPER_로봇팔/4_3D프린트_부품", "parts", "banner", "2 PiPER 로봇팔", "3D 프린트 부품", "카메라 기둥 두 가지와 손목 카메라 마운트의 STL 파일입니다", motif="camera_stand")
add("2_PiPER_로봇팔/5_로봇팔_제원", "05", "banner", "2 PiPER 로봇팔", "로봇팔 제원", "시뮬레이션의 Franka Panda 와 연구실 AgileX PiPER 를 비교합니다", motif="ruler")

add("3_기록", "g3", "banner", "3", "기록", "연구 일지, 주간보고, 논문 리뷰를 날짜별로 모았습니다", motif="folder")
add("3_기록/일지", "03", "banner", "3 기록", "연구 일지", "날짜별로 무엇을 했고, 무엇이 되고 안 됐는지 적었습니다", motif="calendar")
add("3_기록/주간보고", "09", "banner", "3 기록", "주간보고", "랩미팅 슬라이드와 영어 발표 대본을 날짜별로 모았습니다", motif="slides")
add("3_기록/논문리뷰", "14", "banner", "3 기록", "논문 리뷰", "세미나에서 발표한 논문 리뷰의 슬라이드와 대본입니다", motif="papers")

add("4_공부", "g4", "banner", "4", "공부", "처음부터 따라 할 수 있는 순서, 실습, 논문 노트, 용어사전입니다", motif="book")
add("4_공부/공부순서", "01", "banner", "4 공부", "공부 순서", "딥러닝 기초부터 VLA 논문, 시뮬레이션, 실험 방법까지 14주로 나눴습니다", motif="book")
add("4_공부/실습", "04", "banner", "4 공부", "실습", "파이토치, Transformer, CNN 과 ViT 를 직접 돌려 본 실습입니다", motif="terminal")
add("4_공부/논문노트", "02", "banner", "4 공부", "논문 노트", "읽은 논문을 요약하고, 이 연구 어디에 썼는지 적었습니다", motif="papers")

# 04 실습 아래
add("4_공부/실습/03_cnn_vit", "04_cnn", "small", "4 공부  ·  실습", "CNN, ResNet, ViT, 사전학습", "코랩에서 바로 여는 실습 노트북, 약 25분", motif="terminal")

# SmolVLA 아래. slug 는 그림 파일 이름이라 예전 번호 그대로 둔다
add("1_연구/3_SmolVLA/물체", "07", "banner", "1 연구  ·  SmolVLA", "물체", "색 블록 장면의 물체 8개: 크기, 색, 3D 프린터용 STL", motif="cubes")
add("1_연구/3_SmolVLA/문서", "10", "banner", "1 연구  ·  SmolVLA", "SmolVLA 문서", "연구 주제와 논문 방향 초안, 이어받기 안내, 장비와 서버 설치", motif="folder")
add("1_연구/3_SmolVLA/결과물", "06", "hero", "SmolVLA", "모델별 결과", "어떤 모델이 어떤 장면에서 얼마나 성공했는지,\n표와 4K 시연 GIF 로 모았습니다",
    name="결과물", chips=["PiPER", "Panda", "SmolVLA"], pics=[world, blocks, panda, (R + "readme_demo_w6r_s1020.gif", .5, (.12, .06, .8, .9))], layout="grid")
add("1_연구/3_SmolVLA/LIBERO_실험", "04_libero", "banner", "SmolVLA", "LIBERO 전환 실험", "물체를 쥔 채 새 지시를 받으면 왜 실패하는지 찾은 9월 실험 요약입니다", motif="bars")
OLD = ("> [!NOTE]\n> LIBERO(Franka Panda) 시기에 쓴 기록입니다. 그 뒤로는 PiPER 로 옮겨 연구 장면과 기준이 바뀌었습니다. "
       "지금 결과는 [저장소 첫 화면]({}README.md)에 있습니다.")
PAGES["1_연구/3_SmolVLA/LIBERO_실험/README.md"]["note"] = OLD.format("../../")
for d, title, sub, motif in [
    ("switch_experiment", "첫 태스크 전환 실험", "지시를 바꾸는 방법 4가지를 600번 비교했습니다 (2026-09-14)", "bars"),
    ("pose_sensitivity", "시작 자세를 얼마나 틀면 무너지나", "팔 10 cm 에 87% → 43%, 손목 30도에 87% → 17% (2026-09-16)", "ruler"),
    ("retreat_ablation", "처음 자세 복귀, 무엇이 효과를 냈나", "회전만 복구 12%, 위치만 64%, 둘 다 89% (2026-09-16)", "bars"),
    ("lora_v1", "LoRA 1차 학습", "전환 성공률은 32% 그대로였고, 원인은 데이터 편향이었습니다 (2026-09-16)", "vla"),
    ("hypothesis_check", "팔 위치가 전환 성공을 가르나", "에피소드 112개를 보니 아니었습니다 (2026-09-17)", "points"),
    ("naturalness", "움직임이 얼마나 자연스러운가", "돌아간 거리, 멈춘 횟수, 덜컹거림으로 잽니다 (2026-09-17)", "pulse"),
    ("training_free", "학습 없이 전환할 수 있을까", "방법 세 가지 모두 가장 단순한 전환 32% 를 넘지 못했습니다 (2026-09-17)", "bars"),
    ("lora_v2", "LoRA 2차 학습", "잊어버림은 고쳤지만 전환은 32% → 31% 로 그대로였습니다", "vla"),
    ("latency", "추론이 늦으면 어떻게 되나", "0.5초만 늦어도 90% → 12% 로 떨어집니다 (2026-09-18)", "gauge"),
    ("failure_mode", "전환은 어떻게 실패하는가", "물체는 잘 놓지만, 6 cm 안에서 왔다 갔다 하다 시간이 끝납니다 (2026-09-18)", "pulse"),
    ("boundary", "어디까지 흔들어도 작동하나", "같은 거리라면 임의로 옮긴 자세보다 실제 전환이 쉬웠습니다 (2026-09-18)", "ruler"),
    ("recovery", "무엇이 policy 를 회복시키는가", "초기 위치에서 7 cm 안까지 들어가야 회복됩니다 (2026-09-18)", "points"),
    ("noise_seed", "생성 노이즈가 결과를 가른다", "다만 좋은 노이즈는 장면마다 다릅니다 (2026-09-18)", "pulse"),
    ("oracle_bon", "좋은 후보가 있기는 한가", "같은 상태에서 노이즈만 바꿔 8번씩 끝까지 해 봤습니다 (2026-09-18)", "bars"),
    ("steerability", "물체를 쥐면 지시문이 덜 들린다", "쥔 직후 지시문의 영향력이 61% 떨어집니다 (2026-09-21)", "vla"),
    ("b_effect", "전환의 난이도는 무엇을 새로 시키느냐가 정한다", "B 의 목표가 물체면 1.4%, 가구나 기구면 44.6% (2026-09-23)", "bars"),
    ("expert", "모델에게 무엇을 가르치면 되는가", "내려놓기와 다음 일 근처로 가기, 두 동작이었습니다 (2026-09-28)", "arm"),
    ("realtime", "실제 로봇 조건 실험", "계산 지연 0.56초를 넣고 쟀습니다 (2026-10-02 ~)", "gauge"),
]:
    add("1_연구/3_SmolVLA/LIBERO_실험/" + d, "libero_" + d, "small", "SmolVLA  ·  LIBERO 전환 실험", title, sub, motif=motif, note=OLD.format("../../../"))
add("1_연구/3_SmolVLA/코드", "libero_code", "small", "SmolVLA", "SmolVLA 실험 코드", "연구실 PC 의 코드를 그대로 옮긴 것이라, 학습한 모델이 있어야 돌아갑니다", motif="terminal")

add("1_연구/3_SmolVLA/결과물/PiPER", "06_piper", "hero", "SmolVLA  ·  결과물", "PiPER 결과", "실물 팔을 그대로 옮긴 시뮬레이션에서\n물체를 집어 판에 놓은 성공률입니다", chips=["10/3 ~ 11/4", "SmolVLA", "디지털 트윈"], pics=[world, blocks], layout="two", name="PiPER")
add("1_연구/3_SmolVLA/결과물/Panda", "06_panda", "small", "SmolVLA  ·  결과물", "Panda 결과 (기록용)", "LIBERO-Goal 시뮬레이터의 Franka Panda, 마지막 모델 v6c3 (2026-10-03)", motif="arm", name="Panda")
add("1_연구/3_SmolVLA/물체/stl", "07_stl", "small", "SmolVLA  ·  물체", "색 블록 장면의 실물 부품", "시뮬레이터와 같은 크기의 STL 파일, 단위 mm", motif="cubes")

# 08 논문 아래
A = "1_연구/4_ACT_적재논문/"
add(A + "실제시스템_사진영상", "08_photo", "hero", "ACT 적재 논문", "실제 시스템\n사진과 영상", "시뮬레이션으로 다시 만들기 전,\n2026년 5월 실물 적재 장치의 기록입니다", name="실제 시스템 사진과 영상",
    chips=["2026.05", "SO-101", "Jetson Orin Nano"], pics=[(A + "실제시스템_사진영상/적재구성_0514.jpg", 0, None), act], layout="tall")
add(A + "논문/포스터", "08_poster", "small", "ACT 적재 논문", "학회 포스터", "대한전자공학회 2026 추계학술대회 포스터 세션 (2026-11-28), 90 × 120 cm", motif="board")
add(A + "논문/제출_1014/업로드용", "08_upload", "small", "ACT 적재 논문", "학회에 올린 파일", "2026-10-14 최종본, 프로시딩 게재용과 서면 심사용", motif="papers")
add(A + "코드", "08_code", "small", "ACT 적재 논문", "시뮬레이션 코드", "장면 만들기, 시연 만들기, ACT 학습과 평가", motif="terminal")
add(A + "코드/paper/poster/logos", "08_logos", "small", "ACT 적재 논문  ·  포스터", "포스터 로고", "학회와 학교 로고의 출처와 만든 방법", motif="board")
add(A + "코드/paper/poster/template", "08_template", "small", "ACT 적재 논문  ·  포스터", "포스터 템플릿", "Genigraphics 연구 포스터 템플릿 (CC BY-SA 4.0)", motif="board")
add(A + "물체", "08_stl", "small", "ACT 적재 논문", "로봇팔과 실험 물체 STL", "SO-101 팔, 카메라 거치대, 분류 통과 큐브의 3D 프린팅 파일", motif="cubes")

# 1 연구 / Point Policy 아래, 2 PiPER 로봇팔 아래
add("1_연구/2_Point_Policy/point_policy", "pp_code", "small", "Point Policy", "코드와 실험 기록", "녹화, 점 뽑기, 학습, 시뮬레이션 평가와 날짜별로 잰 값", motif="terminal")
add("1_연구/3_SmolVLA/코드/real_piper", "11_real", "small", "SmolVLA  ·  코드", "실물 PiPER 에서 VLA 돌리기", "시뮬에서 학습한 모델을 실물 팔에 잇는 코드입니다. 실물에서는 아직 돌려 보지 않았습니다", motif="vla", name="real_piper")
B = "2_PiPER_로봇팔/4_3D프린트_부품/"
add(B + "카메라기둥_80cm", "11_stand_high", "small", "PiPER 로봇팔  ·  3D 프린트 부품", "APC930 높은 기둥", "금속 나사 없이 끼워 맞추는 높이 80 cm 카메라 기둥", motif="camera_stand", name="카메라 기둥 80 cm")
add(B + "카메라기둥_60cm", "11_stand", "small", "PiPER 로봇팔  ·  3D 프린트 부품", "C920 스탠드", "나사 없이 끼워 맞추는 높이 60 cm 카메라 기둥", motif="camera_stand", name="카메라 기둥 60 cm")
add(B + "손목카메라_마운트_U20CAM", "11_mount", "small", "PiPER 로봇팔  ·  3D 프린트 부품", "손목 카메라 마운트", "U20CAM 을 PiPER 그리퍼에 다는 3D 프린트 부품 (2026-11-05)", motif="ruler", name="손목 카메라 마운트")
add("2_PiPER_로봇팔/1_설치와_조작법/예제", "12_ex", "small", "PiPER 로봇팔  ·  설치와 조작법", "예제 4개", "상태 읽기, 관절 하나 움직이기, 그리퍼, 멈추기", motif="terminal")

STATS = {
    "stats_home": [("81%", "시뮬레이션 일 1개 성공률", "VLA + 다듬기, 150장면, 11/3"), ("90.4%", "옮기는 도중 끼어들기", "VLA + 보조, 색 블록 240장면, 10/24"),
                   ("0.7 cm", "실물 팔이 목표를 따라간 오차", "중간값, 80초 시험, 11/16"), ("99.0%", "통 순차 적재 (논문)", "시뮬레이션 기본 장면, 200회")],
    "stats_13": [("96 · 94%", "왼손 · 오른손이 잡힌 비율", "두 손 녹화 366장면, 손 9점, 12/11"), ("4 / 4", "막대를 두 팔로 같이 들기", "시뮬, 각본으로 만든 손, 12/1"),
                 ("13.9° → 8.3°", "손 방향이 장면마다 바뀐 크기", "손 점 21개 → 9개, 12/11"), ("0.32° 안", "처음 자세로 돌아간 관절 차", "실물 한 대, 1.5초, 12/18")],
}
