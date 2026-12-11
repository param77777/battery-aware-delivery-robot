#!/usr/bin/env python
"""PyBullet demo of the saved ST-Dyna policy.

Each cycle is a real RobotEnv episode: the greedy action comes from
results/raw/final/e4/stdyna__radius0__S1__seed0.npz. Pickup, drop-off, and
the charger stay on scenario S1. Only the episode start cell changes, so the
drive from the start to the pickup is different each cycle. The robot is
driven between those cells with smooth motion. The charging dock, shelves,
and Husky are simulator geometry, not a physical robot and not ROS 2.
"""

from __future__ import annotations

import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pybullet as p
import pybullet_data
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.config import load_config  # noqa: E402
from rlbot.env.robot_env import RobotEnv, encode  # noqa: E402
from rlbot.paths import FIGURES_DIR, RAW_DIR, ensure_dirs  # noqa: E402

POLICY = RAW_DIR / "final" / "e4" / "stdyna__radius0__S1__seed0.npz"
CELL = 1.6
FPS = 24
# Hardware OpenGL copies the GUI framebuffer, so the window must match the
# picture. 320x180 was the blocky frame. Drop to 960x540 only when a full
# 1280x720 hardware frame is slower than about 0.4s.
WIDTH = 1280
HEIGHT = 720
# Whole 6x6 grid from above the center: far enough that every shelf, the
# robot, the package, and the dock stay in frame, close enough that the
# robot is still large. Pitch is downward but not top-down.
CAM_DISTANCE = 15.2
CAM_YAW = 38.0
CAM_PITCH = -57.0
CAM_FOV = 49.0
# Bias the aim slightly toward the camera so the near wall stays above the caption.
CAM_SHIFT = 1.05
CAM_TARGET_Z = 0.05
# A cell crossing is one short glide. Charge and delivery are brief holds,
# not a four-minute stretch of the same episode.
MOVE_SEC = 0.40
CHARGE_HOLD_SEC = 0.60
DELIVERY_HOLD_SEC = 0.80
N_EPISODES = 8
# Legal S1 starts (not a wall, not pickup or drop-off, battery 9, empty).
# Spread across aisles so the path into the pickup is different each cycle.
# Order alternates regions. Fallbacks are other legal cells if one dies or times out.
DEMO_START_CELLS = (
    (2, 1),
    (5, 5),
    (0, 5),
    (4, 0),
    (0, 3),
    (5, 2),
    (2, 5),
    (4, 4),
)
DEMO_FALLBACK_CELLS = (
    (2, 0),
    (0, 4),
    (1, 5),
    (2, 4),
    (3, 4),
    (4, 5),
    (5, 1),
    (5, 4),
    (5, 3),
    (1, 3),
    (2, 3),
    (0, 2),
    (0, 1),
    (1, 0),
)
DEMO_START_BATTERY = 9
YAWS = {
    "right": 0.0,
    "down": math.pi / 2.0,
    "left": math.pi,
    "up": -math.pi / 2.0,
}


def main() -> None:
    preview = "--preview" in sys.argv
    rows, episodes, meta = rollouts(1 if preview else N_EPISODES)
    ensure_dirs()
    if preview:
        live = _live_scene(rows, meta)
        _preview(
            live["scene"], live["robot"], live["package"], live["tape"],
            meta, live["renderer"],
        )
        p.disconnect()
        return
    path = _write_video(rows, episodes, meta)
    print(f"saved {path}", flush=True)
    if p.isConnected():
        p.disconnect()
    _open_video(path)


def rollouts(n_episodes: int) -> tuple[list[str], list[list[dict]], dict]:
    cfg = load_config()
    policy = np.asarray(np.load(POLICY)["policy_final"], dtype=np.int64)
    env = RobotEnv(cfg=cfg)
    env.set_scenario("S1")
    names = ("up", "down", "left", "right", "charge")
    queue = list(DEMO_START_CELLS[:n_episodes])
    fallback = [cell for cell in DEMO_FALLBACK_CELLS if cell not in DEMO_START_CELLS]
    episodes: list[list[dict]] = []
    replaced: list[tuple[tuple[int, int], str, tuple[int, int]]] = []
    episode = 1
    while len(episodes) < n_episodes:
        if not queue:
            raise RuntimeError("no legal S1 start cell delivered")
        xy = queue.pop(0)
        frames, total, outcome = _episode(env, policy, names, xy, episode)
        if outcome != "delivered":
            if not fallback:
                raise RuntimeError(f"start {xy} {outcome} and no fallback cells remain")
            nxt = fallback.pop(0)
            print(
                f"replaced start {xy} ({outcome}, {len(frames) - 1} steps) with {nxt}",
                flush=True,
            )
            replaced.append((xy, outcome, nxt))
            queue.insert(0, nxt)
            continue
        episodes.append(frames)
        print(
            f"episode {episode}  start {xy}  steps {len(frames) - 1}  "
            f"{outcome}  return {total:.0f}",
            flush=True,
        )
        episode += 1
    if replaced:
        print(f"replaced starts: {replaced}", flush=True)
    else:
        print("replaced starts: none", flush=True)
    rows = ["".join(env.grid.cells[y]) for y in range(env.grid.height)]
    meta = {
        "policy": "ST-Dyna after S1, seed 0",
        "pickup": (int(env.grid.pickup[0]), int(env.grid.pickup[1])),
        "dropoff": (int(env.grid.dropoff[0]), int(env.grid.dropoff[1])),
        "charger": (int(env.grid.charger[0]), int(env.grid.charger[1])),
        "episodes": n_episodes,
        "starts": [tuple(ep[0]["start"]) for ep in episodes],
        "replaced": replaced,
    }
    return rows, episodes, meta


def _legal_start_state(env: RobotEnv, xy: tuple[int, int]) -> int:
    if env.grid.is_wall(*xy):
        raise ValueError(f"{xy} is a wall in S1")
    low, high = (int(v) for v in env.cfg.env.start_battery_range)
    battery = DEMO_START_BATTERY
    if not low <= battery <= high:
        raise ValueError(f"battery {battery} is outside the legal start range")
    state = encode(env.grid.cell_id(*xy), battery, 0, n_levels=env.n_levels)
    legal = {int(item) for item in env.start_states}
    if state not in legal:
        raise ValueError(f"{xy} is not a legal empty S1 start cell")
    return state


def _episode(env, policy, names, xy: tuple[int, int], episode: int):
    state = _legal_start_state(env, xy)
    obs, info = env.reset(seed=0, options={"state": state})
    start = (int(info["x"]), int(info["y"]))
    if start != tuple(xy):
        raise RuntimeError(f"reset started at {start}, requested {xy}")
    total = 0.0
    frames = [_snap(info, None, 0.0, total, episode, start)]
    outcome = "timeout"
    while True:
        action = int(policy[int(obs)])
        obs, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
        frames.append(_snap(info, names[action], float(reward), total, episode, start))
        if terminated or truncated:
            if info["outcome"] == "delivered":
                outcome = "delivered"
            elif info["outcome"] == "dead":
                outcome = "dead"
            else:
                outcome = "timeout"
            break
    return frames, total, outcome


def _snap(
    info: dict,
    action: str | None,
    reward: float,
    total: float,
    episode: int,
    start: tuple[int, int],
) -> dict:
    return {
        "x": int(info["x"]),
        "y": int(info["y"]),
        "battery": int(info["battery"]),
        "carrying": int(info["carrying"]),
        "t": int(info["t"]),
        "outcome": info["outcome"] or "running",
        "action": action or "start",
        "reward": reward,
        "return": total,
        "episode": episode,
        "start": start,
    }


def _frame_count(seconds: float) -> int:
    return max(1, int(round(seconds * FPS)))


def _segments(a: dict, b: dict) -> list[tuple[dict, dict, int, bool]]:
    """Glide when the cell changes. Hold only for charge and delivery."""
    moved = (int(a["x"]), int(a["y"])) != (int(b["x"]), int(b["y"]))
    parts: list[tuple[dict, dict, int, bool]] = []
    if moved:
        parts.append((a, b, _frame_count(MOVE_SEC), True))
    if b["outcome"] == "delivered":
        parts.append((b, b, _frame_count(DELIVERY_HOLD_SEC), False))
    elif b["action"] == "charge" and not moved:
        parts.append((b, b, _frame_count(CHARGE_HOLD_SEC), False))
    elif not moved:
        parts.append((b, b, 1, False))
    return parts


def _planned_seconds(episodes) -> float:
    frames = 0
    for episode in episodes:
        for i in range(len(episode) - 1):
            frames += sum(n for _, _, n, _ in _segments(episode[i], episode[i + 1]))
    return frames / FPS


def _write_video(rows, episodes, meta) -> Path:
    move_frames = _frame_count(MOVE_SEC)
    print(
        f"rendering {len(episodes)} episodes, {move_frames / FPS:.2f}s per move, "
        f"about {_planned_seconds(episodes):.0f}s",
        flush=True,
    )
    holder = {"live": _open_scene(rows, meta, probe_resolution=True)}
    path = FIGURES_DIR / "warehouse_demo_rendering.mp4"
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (WIDTH, HEIGHT),
    )
    if not writer.isOpened():
        path = FIGURES_DIR / "warehouse_demo.avi"
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"MJPG"),
            FPS,
            (WIDTH, HEIGHT),
        )
    font = _font(22)
    small = _font(16)
    cam = np.array([3 * CELL, 3 * CELL], dtype=float)
    yaw = 0.0
    spin = 0.0
    written = 0
    started = time.perf_counter()

    def _again(fn):
        last = None
        for _attempt in range(6):
            try:
                return fn()
            except (p.error, TypeError) as exc:
                last = exc
                print(f"renderer dropped ({exc}); reconnecting", flush=True)
                holder["live"] = _live_scene(rows, meta)
        raise RuntimeError(f"PyBullet disconnected repeatedly: {last}")

    def _step(a, b, t, y0, y1, spin, cam, moving):
        live = holder["live"]
        return _show_step(
            writer, font, small, live["scene"], live["robot"], live["package"],
            live["tape"], live["wheel_ids"],
            a, b, t, y0, y1, spin, cam, meta, live["renderer"], moving,
        )

    for index, frames in enumerate(episodes):
        if index:
            holder["live"] = _live_scene(rows, meta)
        for i in range(len(frames) - 1):
            a, b = frames[i], frames[i + 1]
            for left, right, nframes, moving in _segments(a, b):
                y1 = _travel_yaw(left, right, yaw) if moving else yaw
                y0 = yaw
                for s in range(nframes):
                    t = _ease((s + 1) / nframes) if moving else 1.0
                    cam, spin = _again(
                        lambda left=left, right=right, t=t, y0=y0, y1=y1, spin=spin, cam=cam, moving=moving: _step(
                            left, right, t, y0, y1, spin, cam, moving,
                        )
                    )
                    written += 1
                yaw = y1
        elapsed = time.perf_counter() - started
        print(
            f"episode {frames[0]['episode']} rendered  "
            f"{written} frames  {written / FPS:.0f}s of video  "
            f"wall {elapsed:.0f}s",
            flush=True,
        )
    writer.release()
    duration = written / FPS
    print(f"video frames {written}  duration {duration:.1f}s", flush=True)
    cap = cv2.VideoCapture(str(path))
    opened = bool(cap.isOpened())
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if opened else 0
    fps = float(cap.get(cv2.CAP_PROP_FPS)) if opened else 0.0
    cap.release()
    print(
        f"verify isOpened={opened} frames={frame_count} fps={fps:.2f} path={path}",
        flush=True,
    )
    if path.name != "warehouse_demo_rendering.mp4" or not opened or frame_count <= 100:
        raise RuntimeError(
            f"video verification failed: isOpened={opened} frames={frame_count} path={path}"
        )
    final = FIGURES_DIR / "warehouse_demo.mp4"
    return _install_demo(path, final)


def _show_step(
    writer, font, small, scene, robot, package, tape, wheel_ids,
    a, b, t, y0, y1, spin, cam, meta, renderer, moving,
):
    ax, ay = _center(a["x"], a["y"])
    bx, by = _center(b["x"], b["y"])
    x = ax + (bx - ax) * t
    y = ay + (by - ay) * t
    yaw = _lerp_angle(y0, y1, t)
    if moving:
        spin += 0.95
    _pose_robot(robot, x, y, yaw, wheel_ids, spin)
    carrying = a["carrying"] if t < 0.5 else b["carrying"]
    _pose_package(package, tape, _package_xy(a, b, t, meta, x, y), carrying, (x, y))
    charging = b["action"] == "charge" and (b["x"], b["y"]) == meta["charger"]
    p.changeVisualShape(
        scene["lamp"], -1,
        rgbaColor=(0.15, 0.85, 0.25, 1) if charging else (0.85, 0.45, 0.08, 1),
    )
    if charging:
        p.resetBasePositionAndOrientation(scene["glow"], [x, y, 0.08], [0, 0, 0, 1])
    else:
        p.resetBasePositionAndOrientation(scene["glow"], [0, 0, -3], [0, 0, 0, 1])
    cam = 0.92 * cam + 0.08 * np.array([x, y])
    action = b["action"]
    status = b["outcome"] if b["outcome"] != "running" else (
        "charging" if charging else "carrying package" if carrying else "driving to pickup"
    )
    sx, sy = b["start"]
    title = (
        f"Episode {b['episode']}/{meta['episodes']}   start ({sx},{sy})   {action}   "
        f"battery {b['battery']}/9   return {b['return']:.0f}"
    )
    _frame(writer, font, small, scene, robot, cam, title, status, renderer, charging, (x, y))
    return cam, spin


def _package_xy(a, b, t, meta, rx, ry):
    if a["carrying"] and b["carrying"]:
        return rx, ry
    if not a["carrying"] and b["carrying"]:
        px, py = _center(*meta["pickup"])
        return px + (rx - px) * t, py + (ry - py) * t
    if a["carrying"] and not b["carrying"] and b["outcome"] == "delivered":
        dx, dy = _center(*meta["dropoff"])
        sx, sy = _center(a["x"], a["y"])
        return sx + (dx - sx) * t, sy + (dy - sy) * t
    if b["outcome"] == "delivered":
        return _center(*meta["dropoff"])
    return _center(*meta["pickup"])


def _overview_view(center: tuple[float, float]):
    cx, cy = center
    yaw = math.radians(CAM_YAW)
    target = [
        cx + math.sin(yaw) * CAM_SHIFT,
        cy - math.cos(yaw) * CAM_SHIFT,
        CAM_TARGET_Z,
    ]
    view = p.computeViewMatrixFromYawPitchRoll(
        target, CAM_DISTANCE, CAM_YAW, CAM_PITCH, 0, 2,
    )
    proj = p.computeProjectionMatrixFOV(CAM_FOV, WIDTH / HEIGHT, 0.2, 80.0)
    return view, proj


def _frame(writer, font, small, scene, robot, cam, title, subtitle, renderer, charging, focus=None):
    _ = robot, charging, focus, cam
    view, proj = _overview_view(scene["center"])
    rgba = _camera_image(view, proj, renderer)
    image = Image.fromarray(np.reshape(rgba, (HEIGHT, WIDTH, 4)).astype(np.uint8)[:, :, :3])
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, HEIGHT - 58, WIDTH, HEIGHT), fill=(16, 18, 22))
    draw.text((16, HEIGHT - 50), title, font=font, fill=(245, 245, 245))
    draw.text((16, HEIGHT - 26), subtitle, font=small, fill=(190, 198, 205))
    frame = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    writer.write(frame)
    return cam


def _preview(scene, robot, package, tape, meta, renderer) -> None:
    cx, cy = _center(*meta["charger"])
    _pose_robot(robot, cx + 0.15, cy - 0.05, math.pi, [], 0.0)
    p.changeVisualShape(scene["lamp"], -1, rgbaColor=(0.15, 0.85, 0.25, 1))
    p.resetBasePositionAndOrientation(scene["glow"], [cx + 0.15, cy - 0.05, 0.08], [0, 0, 0, 1])
    px, py = _center(*meta["pickup"])
    _pose_package(package, tape, (px, py), False, (px, py))
    view = p.computeViewMatrixFromYawPitchRoll(
        [cx, cy, 0.4], 3.4, 55, -25, 0, 2,
    )
    proj = p.computeProjectionMatrixFOV(50, WIDTH / HEIGHT, 0.05, 30)
    _, _, rgba, _, _ = p.getCameraImage(
        WIDTH, HEIGHT, view, proj, renderer=renderer,
    )
    image = np.reshape(rgba, (HEIGHT, WIDTH, 4)).astype(np.uint8)[:, :, :3]
    out = FIGURES_DIR / "charger_preview.png"
    ensure_dirs()
    Image.fromarray(image).save(out)
    print(f"preview {out} renderer {renderer}", flush=True)


def _warehouse(rows: list[str], meta: dict) -> dict:
    height = len(rows)
    width = len(rows[0])
    span_x = width * CELL
    span_y = height * CELL
    # Warm sealed concrete, only a short apron past the walls. The old 36 m
    # gray slab is what filled the frame once the camera left the grid.
    apron = span_x / 2 + 12.0
    _box_at(
        span_x / 2, span_y / 2, -0.08, apron, apron, 0.08,
        (0.55, 0.46, 0.34, 1), specular=(0.06, 0.05, 0.04),
    )
    colors = {
        "P": (0.42, 0.68, 0.45, 1),
        "D": (0.42, 0.58, 0.78, 1),
        "C": (0.28, 0.30, 0.33, 1),
        ".": (0.80, 0.70, 0.52, 1),
    }
    lamp = 0
    for y, row in enumerate(rows):
        for x, char in enumerate(row):
            cx, cy = _center(x, y)
            if char == "#":
                shelf = p.loadSDF("kiva_shelf/model.sdf")
                p.resetBasePositionAndOrientation(shelf[0], [cx, cy, 0.0], [0, 0, 0, 1])
            else:
                _tile(cx, cy, colors.get(char, colors["."]))
            if char == "C":
                lamp = _charger(cx, cy)
    _rim(width, height)
    _lights(span_x, span_y)
    glow = _box(0.35, 0.22, 0.01, (0.4, 0.95, 0.45, 1))
    p.resetBasePositionAndOrientation(glow, [0, 0, -3], [0, 0, 0, 1])
    _ = meta
    return {"lamp": lamp, "glow": glow, "center": (span_x / 2, span_y / 2)}


def _charger(cx: float, cy: float) -> int:
    steel = (0.18, 0.20, 0.22, 1)
    metal = (0.55, 0.57, 0.60, 1)
    _box_at(cx, cy, 0.045, 0.68, 0.68, 0.025, (0.14, 0.15, 0.17, 1))
    for i in range(8):
        color = (0.93, 0.74, 0.08, 1) if i % 2 == 0 else (0.08, 0.08, 0.08, 1)
        _box_at(cx + 0.58, cy - 0.62 + i * 0.18, 0.08, 0.06, 0.08, 0.008, color)
    _box_at(cx - 0.34, cy + 0.28, 0.62, 0.16, 0.22, 0.55, steel)
    _box_at(cx - 0.16, cy + 0.28, 0.78, 0.015, 0.22, 0.06, (0.93, 0.74, 0.08, 1))
    _box_at(cx - 0.34, cy + 0.28, 1.22, 0.18, 0.24, 0.05, steel)
    _cylinder(cx - 0.34, cy - 0.05, 0.55, 0.035, 1.05, steel)
    _cylinder(cx + 0.05, cy + 0.28, 0.95, 0.02, 0.55, (0.1, 0.1, 0.1, 1))
    _box_at(cx + 0.05, cy + 0.28, 0.64, 0.06, 0.05, 0.08, metal)
    _box_at(cx + 0.05, cy - 0.18, 0.055, 0.36, 0.025, 0.008, metal)
    _box_at(cx + 0.05, cy + 0.02, 0.055, 0.36, 0.025, 0.008, metal)
    _box_at(cx - 0.34, cy - 0.42, 0.28, 0.12, 0.10, 0.22, steel)
    return _sphere(cx - 0.16, cy + 0.28, 0.95, 0.045, (0.85, 0.45, 0.08, 1))


def _rim(width: int, height: int) -> None:
    thick = 0.10
    span_x = width * CELL
    span_y = height * CELL
    z = 0.22
    specs = (
        (span_x / 2, -thick / 2, span_x / 2, thick / 2),
        (span_x / 2, span_y + thick / 2, span_x / 2, thick / 2),
        (-thick / 2, span_y / 2, thick / 2, span_y / 2),
        (span_x + thick / 2, span_y / 2, thick / 2, span_y / 2),
    )
    for x, y, sx, sy in specs:
        _box_at(x, y, z, sx, sy, z, (0.22, 0.23, 0.26, 1))


def _tile(x: float, y: float, color: tuple[float, float, float, float]) -> None:
    visual = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=[CELL / 2 - 0.02, CELL / 2 - 0.02, 0.012],
        rgbaColor=color,
        specularColor=[0.1, 0.09, 0.07],
    )
    p.createMultiBody(baseMass=0, baseVisualShapeIndex=visual, basePosition=[x, y, 0.02])


def _box(sx: float, sy: float, sz: float, color: tuple[float, float, float, float], specular=(0.4, 0.4, 0.4)) -> int:
    visual = p.createVisualShape(
        p.GEOM_BOX, halfExtents=[sx, sy, sz], rgbaColor=color, specularColor=list(specular),
    )
    return p.createMultiBody(baseMass=0, baseVisualShapeIndex=visual, basePosition=[0, 0, sz])


def _box_at(x, y, z, sx, sy, sz, color, specular=(0.4, 0.4, 0.4)) -> int:
    body = _box(sx, sy, sz, color, specular)
    p.resetBasePositionAndOrientation(body, [x, y, z], [0, 0, 0, 1])
    return body


def _box_at_body(body: int, x: float, y: float, z: float) -> None:
    p.resetBasePositionAndOrientation(body, [x, y, z], [0, 0, 0, 1])


def _cylinder(x, y, z, radius, length, color) -> int:
    visual = p.createVisualShape(
        p.GEOM_CYLINDER, radius=radius, length=length, rgbaColor=color,
    )
    body = p.createMultiBody(baseMass=0, baseVisualShapeIndex=visual, basePosition=[x, y, z])
    return body


def _sphere(x, y, z, radius, color) -> int:
    visual = p.createVisualShape(p.GEOM_SPHERE, radius=radius, rgbaColor=color)
    return p.createMultiBody(baseMass=0, baseVisualShapeIndex=visual, basePosition=[x, y, z])


def _pose_robot(body, x, y, yaw, wheel_ids, spin) -> None:
    quat = p.getQuaternionFromEuler([0, 0, yaw])
    p.resetBasePositionAndOrientation(body, [x, y, 0.02], quat)
    for wheel in wheel_ids:
        p.resetJointState(body, wheel, spin)


def _pose_package(package, tape, xy, carrying, robot_xy) -> None:
    if carrying:
        x, y = robot_xy
        z = 0.58
    else:
        x, y = xy
        z = 0.16
    quat = [0, 0, 0, 1]
    p.resetBasePositionAndOrientation(package, [x, y, z], quat)
    p.resetBasePositionAndOrientation(tape, [x, y, z + 0.02], quat)


def _center(gx: int, gy: int) -> tuple[float, float]:
    return (gx + 0.5) * CELL, (gy + 0.5) * CELL


def _travel_yaw(a: dict, b: dict, previous: float) -> float:
    dx = b["x"] - a["x"]
    dy = b["y"] - a["y"]
    if dx or dy:
        return math.atan2(dy, dx)
    return YAWS.get(b["action"], previous)


def _lerp_angle(a: float, b: float, t: float) -> float:
    d = (b - a + math.pi) % (2 * math.pi) - math.pi
    return a + d * t


def _ease(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


def _font(size: int) -> ImageFont.ImageFont:
    windir = Path("C:/Windows/Fonts/arial.ttf")
    if windir.exists():
        return ImageFont.truetype(str(windir), size)
    return ImageFont.load_default()


def _connect() -> None:
    """Hardware OpenGL on the GUI client. DIRECT renders this scene at ~0.4s/frame."""
    try:
        p.connect(p.GUI, options=f"--width={WIDTH} --height={HEIGHT}")
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        p.configureDebugVisualizer(p.COV_ENABLE_SINGLE_STEP_RENDERING, 1)
        p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
        print(f"pybullet GUI hardware client {WIDTH}x{HEIGHT}", flush=True)
    except Exception as exc:
        print(f"GUI client unavailable ({exc}); using DIRECT", flush=True)
        if p.isConnected():
            p.disconnect()
        p.connect(p.DIRECT)


def _lights(span_x: float, span_y: float) -> None:
    """Brighter overhead light so the concrete reads as a floor, not a gray wash."""
    p.configureDebugVisualizer(
        p.COV_ENABLE_SHADOWS,
        1,
        lightPosition=[span_x / 2, span_y / 2, 22.0],
        shadowMapWorldSize=int(span_x + 8.0),
        shadowMapIntensity=0.45,
        rgbBackground=[0.74, 0.78, 0.82],
    )


def _open_scene(rows, meta, probe_resolution: bool = False) -> dict:
    """Connect, and keep 1280x720 only when a hardware frame is fast enough."""
    global WIDTH, HEIGHT
    if probe_resolution:
        WIDTH, HEIGHT = 1280, 720
    live = _live_scene(rows, meta)
    if not probe_resolution:
        return live
    hardware = live["renderer"] == p.ER_BULLET_HARDWARE_OPENGL
    if not hardware:
        print("hardware renderer unavailable; using 960x540", flush=True)
        if (WIDTH, HEIGHT) != (960, 540):
            p.disconnect()
            WIDTH, HEIGHT = 960, 540
            live = _live_scene(rows, meta)
        return live
    try:
        elapsed = _time_hardware_frame(live)
    except p.error as exc:
        print(f"hardware frame {WIDTH}x{HEIGHT} failed ({exc}); using 960x540", flush=True)
        p.disconnect()
        WIDTH, HEIGHT = 960, 540
        return _live_scene(rows, meta)
    print(f"hardware frame {WIDTH}x{HEIGHT} in {elapsed:.3f}s", flush=True)
    if elapsed <= 0.40:
        return live
    print("hardware frame slower than 0.4s; using 960x540", flush=True)
    p.disconnect()
    WIDTH, HEIGHT = 960, 540
    return _live_scene(rows, meta)


def _camera_image(view, proj, renderer):
    if not p.isConnected():
        raise p.error("Not connected to physics server.")
    result = p.getCameraImage(
        WIDTH, HEIGHT, viewMatrix=view, projectionMatrix=proj,
        renderer=renderer, flags=p.ER_NO_SEGMENTATION_MASK,
    )
    if not result or result[2] is None:
        raise p.error("getCameraImage returned no image")
    return result[2]


def _time_hardware_frame(live: dict) -> float:
    view, proj = _overview_view(live["scene"]["center"])
    started = time.perf_counter()
    _camera_image(view, proj, p.ER_BULLET_HARDWARE_OPENGL)
    return time.perf_counter() - started


def _install_demo(rendering: Path, final: Path) -> Path:
    """Move the verified render onto the demo path. On a sharing lock, keep it and copy later."""
    try:
        rendering.replace(final)
        print(f"replaced {final}", flush=True)
        return final
    except OSError as exc:
        if getattr(exc, "winerror", None) != 32:
            raise
        print(f"replace locked ({exc}); keeping {rendering}", flush=True)
    deadline = time.time() + 180
    while time.time() < deadline:
        time.sleep(3)
        try:
            final.write_bytes(rendering.read_bytes())
            print(f"copied over locked demo {final}", flush=True)
            return final
        except OSError as exc:
            if getattr(exc, "winerror", None) != 32:
                raise
            print(f"demo still locked ({exc})", flush=True)
    print(f"lock did not clear; playable file remains {rendering}", flush=True)
    return rendering


def _live_scene(rows, meta) -> dict:
    if p.isConnected():
        p.disconnect()
    _connect()
    return {**_build_scene(rows, meta), "renderer": _pick_renderer()}


def _build_scene(rows, meta) -> dict:
    """Build the warehouse in the current PyBullet client."""
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    scene = _warehouse(rows, meta)
    robot = p.loadURDF(
        "husky/husky.urdf",
        [0, 0, 0.02],
        globalScaling=1.0,
        useFixedBase=True,
    )
    package = _box(0.18, 0.14, 0.12, (0.62, 0.42, 0.22, 1))
    _box_at_body(package, 0, 0, -3)
    tape = _box(0.185, 0.03, 0.125, (0.82, 0.72, 0.35, 1))
    wheel_ids = [
        j
        for j in range(p.getNumJoints(robot))
        if b"wheel" in p.getJointInfo(robot, j)[1]
    ]
    return {
        "scene": scene,
        "robot": robot,
        "package": package,
        "tape": tape,
        "wheel_ids": wheel_ids,
    }


def _open_video(path: Path) -> bool:
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-Command", f'Start-Process -FilePath "{path}"'],
        check=False,
    )
    opened = completed.returncode == 0
    print(f"player opened={opened}", flush=True)
    return opened


def _pick_renderer() -> int:
    view = p.computeViewMatrixFromYawPitchRoll([3, 3, 0.3], 6, 40, -30, 0, 2)
    proj = p.computeProjectionMatrixFOV(50, WIDTH / HEIGHT, 0.1, 30)
    for renderer in (p.ER_BULLET_HARDWARE_OPENGL, p.ER_TINY_RENDERER):
        try:
            started = time.perf_counter()
            p.getCameraImage(
                160, 90, view, proj, renderer=renderer, flags=p.ER_NO_SEGMENTATION_MASK,
            )
            print(f"renderer {renderer} ok in {time.perf_counter() - started:.3f}s", flush=True)
            return renderer
        except Exception as exc:
            print(f"renderer {renderer} unavailable: {exc}", flush=True)
    return p.ER_TINY_RENDERER


if __name__ == "__main__":
    main()
