"""agx-bus 로 실물 PiPER 단계별 점검 (2026-11-12).

연구실 표준 통신 도구 agx-bus(찬혁님, PyPI agx-bus 0.4.0)로 팔을 처음 다룰 때 쓴다.
단위는 agx-bus 그대로 라디안·미터이고, 화면에는 도·mm 로 보여 준다.

실행 (agx-bus 가 깔린 환경 = 찬혁님 piper-teleop 의 .venv):
  PY=~/smolVLA/chanhyuk_piper-teleop/.venv/bin/python
  $PY agx_bus_check.py --stage read                 # 읽기만. 팔이 안 움직임
  $PY agx_bus_check.py --stage joint --joint 6 --deg 10 --speed 10   # 관절 하나 갔다 돌아오기
  $PY agx_bus_check.py --stage gripper --open-mm 40  # 그리퍼 열었다 닫기

안전
  - joint·gripper 단계는 시작 전에 Enter 를 받는다. 팔 주변을 비우고 전원 스위치 옆에 사람이 있을 것.
  - agx-bus 는 connect() 때 속도를 100% 로 맞춘다. 여기서는 바로 --speed(기본 10%)로 다시 낮춘다.
  - 끝나도 힘(토크)은 켜 둔 채로 둔다. 끄면 팔이 바로 떨어지므로, 팔을 손으로 받친 뒤 --stage off 로 끈다.
  - 움직이는 중 Ctrl+C: 지금 자세에 멈추라는 명령을 보내고 끝낸다 (힘은 켜 둠).
    더 급하면 --stage estop (감쇠 비상 정지, 팔이 천천히 내려앉음. 다시 쓰려면 리셋 필요).
"""

from __future__ import annotations

import argparse
import math
import sys
import time

DEG = math.pi / 180


def connect(can: str, speed: int, version: str = "auto"):
    """version="auto": 펌웨어를 읽어 맞는 방식을 고른다 (예: S-V1.9-0 → v189).
    11/12 실물: 'default' 로는 읽기만 되고 모드 명령이 안 먹혔다."""
    from agx_bus import AgilexBus, AgilexGripper
    from agx_bus.pyAgxArm import resolve_firmware_profile

    if version == "auto":
        probe = AgilexBus(can, name="piper", version="default")
        probe.connect()
        fw = probe.robot.get_firmware(timeout=3.0)["software_version"]
        probe.disconnect()
        version = resolve_firmware_profile("piper", fw)
        print(f"펌웨어 {fw} → agx-bus 방식 '{version}'")
    bus = AgilexBus(can, name="piper", version=version)
    bus.connect()
    bus.robot.set_speed_percent(percent=speed)
    return bus, AgilexGripper(bus)


def show(bus, ee) -> None:
    j = bus.read_joints()
    print("관절 (도):", " ".join(f"J{i + 1} {p / DEG:7.2f}" for i, p in enumerate(j.position)))
    print("관절 토크:", " ".join(f"{t:6.2f}" for t in j.torque))
    try:
        g = ee.read_gripper()
        print(f"그리퍼: 폭 {g.width * 1000:.1f} mm, 힘 {g.force:.2f}")
    except Exception as e:  # noqa: BLE001 — 그리퍼가 없거나 각도 모드일 수 있음
        print(f"그리퍼: 못 읽음 ({e})")
    s = bus.read_state()
    print(f"팔 상태: {s.arm.name}, 제어: {s.control.name}, 이동 방식: {s.move_mode.name}, "
          f"동작: {s.motion.name}, 통신 정상: {s.is_comm_ok}, 한계 초과: {s.limit_exceeded}")
    d = bus.read_drivers()
    print("모터 온도 (도씨):", " ".join(f"{t:.0f}" for t in d.motor_temperature),
          f"| 드라이버 정상: {d.is_driver_ok}, 힘 켜짐: {d.is_torque_enabled}")


def confirm(msg: str) -> None:
    input(f"{msg}\n팔 주변을 비우고 Enter (취소 Ctrl+C) ")


def wait_reached(bus, timeout: float) -> bool:
    t0 = time.monotonic()
    time.sleep(0.3)                       # 명령이 들어가 '움직이는 중'으로 바뀔 시간
    while time.monotonic() - t0 < timeout:
        if bus.read_state().reached:
            return True
        time.sleep(0.05)
    return False


def hold_here(bus) -> None:
    try:
        bus.move_joints(bus.read_joints().position)
        print("지금 자세에 멈추라는 명령을 보냄 (힘은 켜져 있음)")
    except Exception as e:  # noqa: BLE001
        print(f"멈춤 명령 실패: {e}. 필요하면 --stage estop")


def stage_joint(bus, ee, joint: int, deg: float, timeout: float) -> None:
    # 관절 범위 (도), 찬혁님 piper/robot.urdf 기준. 5도 여유를 둔다
    limits = {1: (-150, 150), 2: (0, 180), 3: (-170, 0), 4: (-100, 100), 5: (-70, 70), 6: (-120, 120)}
    if not 1 <= joint <= 6 or abs(deg) > 20:
        sys.exit("--joint 는 1~6, --deg 는 20 이하로")
    q0 = list(bus.read_joints().position)
    goal = q0.copy()
    goal[joint - 1] += deg * DEG
    lo, hi = limits[joint]
    if not lo + 5 <= goal[joint - 1] / DEG <= hi - 5:
        sys.exit(f"J{joint} 목표 {goal[joint - 1] / DEG:.1f}도가 범위({lo}~{hi}도) 끝에 너무 가까움. "
                 f"반대 방향(--deg {-deg})으로")
    confirm(f"J{joint} 을 {q0[joint - 1] / DEG:.1f}도 → {goal[joint - 1] / DEG:.1f}도로 움직였다가 돌아옵니다.")
    bus.enable_torque()
    try:
        for name, q in (("가기", goal), ("돌아오기", q0)):
            bus.move_joints(q)
            ok = wait_reached(bus, timeout)
            err = (bus.read_joints().position[joint - 1] - q[joint - 1]) / DEG
            print(f"{name}: {'도착' if ok else '시간 초과'}, 오차 {err:+.2f}도")
    except KeyboardInterrupt:
        hold_here(bus)


def stage_gripper(bus, ee, open_mm: float, timeout: float) -> None:
    if not 0 < open_mm <= 70:
        sys.exit("--open-mm 은 0~70 (100mm형이어도 처음엔 70 이하로)")
    confirm(f"그리퍼를 {open_mm:.0f}mm 로 열었다가 닫습니다. 손가락 사이에 아무것도 두지 마세요.")
    try:
        for name, w in (("열기", open_mm / 1000), ("닫기", 0.0)):
            ee.move_gripper(width=w)
            time.sleep(min(timeout, 2.0))
            print(f"{name}: 지금 폭 {ee.read_gripper().width * 1000:.1f} mm (목표 {w * 1000:.0f})")
    except KeyboardInterrupt:
        print("중단")


def main() -> None:
    ap = argparse.ArgumentParser(description="agx-bus 로 실물 PiPER 단계별 점검")
    ap.add_argument("--stage", required=True, choices=["read", "joint", "gripper", "off", "estop"])
    ap.add_argument("--can", default="can0")
    ap.add_argument("--speed", type=int, default=10, help="움직임 속도 %% (기본 10)")
    ap.add_argument("--joint", type=int, default=6, help="joint 단계: 움직일 관절 1~6 (기본 6 = 손목 돌리기)")
    ap.add_argument("--deg", type=float, default=10.0, help="joint 단계: 움직일 각도 (도, 20 이하)")
    ap.add_argument("--open-mm", type=float, default=40.0, help="gripper 단계: 여는 폭 mm")
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--version", default="auto", help="agx-bus 펌웨어 방식 (auto, default, v183, v188, v189)")
    a = ap.parse_args()

    if not 1 <= a.speed <= 30:
        sys.exit("--speed 는 1~30 으로 (처음 시험용)")
    try:
        bus, ee = connect(a.can, a.speed, a.version)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"연결 실패: {e}\n팔 전원, USB-CAN 연결, CAN 켜기를 확인하세요:\n"
                 f"  sudo ip link set {a.can} up type can bitrate 1000000")
    try:
        if a.stage == "estop":
            bus.e_stop()
            print("감쇠 비상 정지를 보냄. 다시 쓰려면 리셋이 필요합니다 (팔을 받친 뒤).")
            return
        if a.stage == "off":
            input("힘을 끄면 팔이 바로 떨어집니다. 팔을 손으로 받쳤으면 Enter (취소 Ctrl+C) ")
            bus.disable_torque()
            print("힘 끔")
            return
        show(bus, ee)
        if a.stage == "joint":
            stage_joint(bus, ee, a.joint, a.deg, a.timeout)
            show(bus, ee)
        elif a.stage == "gripper":
            stage_gripper(bus, ee, a.open_mm, a.timeout)
    except KeyboardInterrupt:
        print("\n취소")
    finally:
        bus.disconnect()


if __name__ == "__main__":
    main()
