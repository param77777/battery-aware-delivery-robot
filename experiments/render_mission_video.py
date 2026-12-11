"""Render a warehouse trace as an animated PyBullet MP4."""

import argparse
import json
from pathlib import Path
import sys

import imageio_ffmpeg
import numpy as np
import pybullet as p
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import warehouse_pybullet as warehouse


SIZE = (1280, 720)
VIEWPORT = (1280, 614)
RENDER_SIZE = (960, 460)
FPS = 24
DIRECTIONS = ((0, -1), (0, 1), (-1, 0), (1, 0))
TERMINAL = {"dead": "BATTERY DEPLETED", "timeout": "STEP LIMIT REACHED",
            "interrupted": "MISSION INTERRUPTED", "delivered": "DELIVERED"}


def barrier(cell):
    x, y = warehouse._center(*cell)
    warehouse._box_at(x, y, 0.32, 0.66, 0.66, 0.30, (0.61, 0.13, 0.15, 1))
    for offset in (-0.48, -0.24, 0, 0.24, 0.48):
        warehouse._box_at(x + offset, y, 0.626, 0.055, 0.64, 0.008, (0.98, 0.72, 0.24, 1))


def hud(image, record, frame, title, setup, event_caption, fonts):
    draw = ImageDraw.Draw(image)
    big, medium, small = fonts
    sensors = frame["sensors"]
    result = frame.get("outcome")
    battery = sensors["battery"]
    color = "#ff9186" if result and result != "delivered" else "#f6f9fd"

    draw.rectangle((0, VIEWPORT[1], SIZE[0], SIZE[1]), fill="#111b28")
    draw.line((0, VIEWPORT[1], SIZE[0], VIEWPORT[1]), fill="#cf6a59" if result else "#42566e", width=2)
    draw.rounded_rectangle((22, 19, 537, 98), radius=12, fill="#111b28")
    draw.text((39, 31), title, font=big, fill="#f6f9fd")
    draw.text((40, 68), f"SEED {record['seed']}  /  {setup}", font=small, fill="#c1d0df")

    action = frame.get("action", "Awaiting first move")
    status = TERMINAL[result] if result else f"Step {frame['step']} / {record['steps']}   ·   {action}"
    draw.text((27, 626), status, font=big, fill=color)
    pos = tuple(sensors["position"])
    cargo = "carrying package" if sensors["carrying"] else "cargo empty"
    dock = "at dock" if sensors["dock_contact"] else "away from dock"
    draw.text((28, 662), f"Position {pos}   ·   {cargo}   ·   {dock}", font=small, fill="#d5dfe9")
    detail = event_caption if event_caption else "Green floor: pickup    Blue floor: drop-off"
    draw.text((28, 688), detail, font=small, fill="#f0b788" if event_caption else "#a7c2da")

    draw.text((668, 630), f"Battery {battery}/9", font=medium, fill="#f6f9fd")
    draw.text((1005, 630), f"Drain ×{frame['energy_factor']:g}", font=medium, fill="#f6f9fd")
    for i in range(9):
        start = 791 + i * 20
        fill = ("#ef917e" if battery <= 2 else "#85cbb0") if i < battery else "#3b4e65"
        draw.rounded_rectangle((start, 634, start + 15, 647), radius=3, fill=fill)
    for i, (name, blocked) in enumerate(zip(("Up", "Down", "Left", "Right"), sensors["blocked"])):
        x = 668 + i * 146
        draw.rounded_rectangle((x, 671, x + 131, 701), radius=6,
                               fill="#572c36" if blocked else "#213d3d")
        draw.text((x + 11, 676), f"{name} {'blocked' if blocked else 'clear'}", font=small,
                  fill="#ffc0b6" if blocked else "#aee7cf")


def render(record, output, title, setup):
    frames = record["frames"]
    stations = {key: tuple(value) for key, value in record["stations"].items()}
    added = set()
    fonts = tuple(warehouse._font(size) for size in (28, 20, 17))
    events = {}
    for event in record["events"]:
        events.setdefault(event["before_step"], []).append(event)
    connection = p.connect(p.DIRECT)
    if connection < 0:
        raise RuntimeError("PyBullet could not create a software renderer")
    writer = imageio_ffmpeg.write_frames(str(output), SIZE, fps=FPS, codec="libx264", quality=8,
                                        macro_block_size=1, output_params=["-movflags", "+faststart"])
    try:
        live = warehouse._build_scene(frames[0]["grid"], stations)
        robot = live["robot"]
        scene = live["scene"]
        view, _ = warehouse._overview_view(scene["center"])
        proj = p.computeProjectionMatrixFOV(warehouse.CAM_FOV, VIEWPORT[0] / VIEWPORT[1], 0.2, 80.0)
        rays = [warehouse._box(0.26 if dx else 0.028, 0.26 if dy else 0.028, 0.013, (0, 1, 0, 1))
                for dx, dy in DIRECTIONS]
        caption = ""
        yaw = 0.0
        spin = 0.0

        def emit(before, after, fraction, hold=1):
            nonlocal spin
            start = before["sensors"]["position"]
            finish = after["sensors"]["position"]
            x0, y0 = warehouse._center(*start)
            x1, y1 = warehouse._center(*finish)
            t = warehouse._ease(fraction)
            x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            target_yaw = warehouse._travel_yaw(dict(zip(("x", "y"), start)),
                                             {"x": finish[0], "y": finish[1],
                                              "action": after.get("action", "").lower()}, yaw)
            spin += 0.65 if start != finish else 0.0
            warehouse._pose_robot(robot, x, y, warehouse._lerp_angle(yaw, target_yaw, t), live["wheel_ids"], spin)
            visible = after if fraction == 1 else {**after, "sensors": before["sensors"], "outcome": None}
            sensors = visible["sensors"]
            package_xy = warehouse._center(*stations["dropoff" if visible.get("outcome") == "delivered" else "pickup"])
            warehouse._pose_package(live["package"], live["tape"], package_xy, sensors["carrying"], (x, y))
            charging = after.get("action") == "Charge" and sensors["dock_contact"]
            p.changeVisualShape(scene["lamp"], -1, rgbaColor=(0.15, 0.85, 0.25, 1) if charging else (0.85, 0.45, 0.08, 1))
            for ray, blocked, (dx, dy) in zip(rays, sensors["blocked"], DIRECTIONS):
                warehouse._box_at_body(ray, x + 0.60 * dx, y + 0.60 * dy, 0.07)
                p.changeVisualShape(ray, -1, rgbaColor=(0.95, 0.14, 0.10, 1) if blocked else (0.14, 0.84, 0.39, 1))
            rgba = p.getCameraImage(*RENDER_SIZE, viewMatrix=view, projectionMatrix=proj, renderer=p.ER_TINY_RENDERER,
                                    flags=p.ER_NO_SEGMENTATION_MASK, shadow=1, lightDirection=[2, 1, 6],
                                    lightAmbientCoeff=0.55, lightDiffuseCoeff=0.62, lightSpecularCoeff=0.16)[2]
            scene_image = Image.fromarray(np.asarray(rgba, dtype=np.uint8).reshape(RENDER_SIZE[1], RENDER_SIZE[0], 4))
            image = Image.new("RGB", SIZE)
            image.paste(scene_image.resize(VIEWPORT, Image.Resampling.LANCZOS).convert("RGB"))
            hud(image, record, visible, title, setup, caption, fonts)
            pixels = image.tobytes()
            for _ in range(hold):
                writer.send(pixels)
            return target_yaw

        writer.send(None)
        emit(frames[0], frames[0], 1, FPS * 2)
        for before, after in zip(frames, frames[1:]):
            changes = events.get(after["step"], [])
            for event in changes:
                if event["event"] == "double_drain":
                    caption = "Live change  ·  Battery drain doubled"
                elif event["event"] == "block_cell":
                    cell = tuple(event["cell"])
                    if cell not in added:
                        barrier(cell)
                        added.add(cell)
                    caption = "Live change  ·  New barriers appear in the warehouse"
                elif event["event"] == "obstacle_detected":
                    cells = ", ".join(str(tuple(cell)) for cell in event["cells"])
                    caption = f"Proximity detected {cells}  ·  Map updated"
            delay = FPS * 3 if after.get("outcome") else FPS if changes else 5
            if before["sensors"]["position"] != after["sensors"]["position"]:
                for i in range(1, 8):
                    emit(before, after, i / 8)
            elif after["action"] == "Charge":
                delay = max(delay, FPS // 2)
            yaw = emit(before, after, 1, delay)
    finally:
        writer.close()
        p.disconnect(connection)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mission", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--title", required=True)
    parser.add_argument("--setup", default="Recorded software simulation")
    args = parser.parse_args()
    record = json.loads(args.mission.read_text(encoding="utf-8"))
    render(record, args.output, args.title, args.setup)


if __name__ == "__main__":
    main()
