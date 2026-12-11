#!/usr/bin/env python
"""3D playback of one simulator episode: warehouse grid, robot, package, charger.

Uses the saved ST-Dyna S1 seed-0 greedy policy and RobotEnv. Nothing is hand-placed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.config import load_config  # noqa: E402
from rlbot.env.robot_env import RobotEnv  # noqa: E402
from rlbot.paths import FIGURES_DIR, RAW_DIR, ensure_dirs  # noqa: E402

POLICY = RAW_DIR / "final" / "e4" / "stdyna__radius0__S1__seed0.npz"


def record() -> tuple[list[str], list[dict], dict]:
    cfg = load_config()
    blob = np.load(POLICY)
    policy = np.asarray(blob["policy_final"], dtype=np.int64)
    env = RobotEnv(cfg=cfg)
    env.set_scenario("S1")
    env.reseed(0)
    obs, info = env.reset()
    names = ("up", "down", "left", "right", "charge")
    total = 0.0
    frames = [_frame(info, None, 0.0, total)]
    while True:
        action = int(policy[int(obs)])
        obs, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
        frames.append(_frame(info, names[action], float(reward), total))
        if terminated or truncated:
            break
    rows = ["".join(env.grid.cells[y]) for y in range(env.grid.height)]
    meta = {
        "scenario": "S1",
        "seed": 0,
        "policy": "ST-Dyna after S1, seed 0",
        "steps": len(frames) - 1,
        "outcome": frames[-1]["outcome"],
        "pickup": list(env.grid.pickup),
        "dropoff": list(env.grid.dropoff),
        "charger": [int(env.grid.charger[0]), int(env.grid.charger[1])],
    }
    return rows, frames, meta


def _frame(info: dict, action: str | None, reward: float, total: float) -> dict:
    return {
        "x": int(info["x"]),
        "y": int(info["y"]),
        "battery": int(info["battery"]),
        "carrying": int(info["carrying"]),
        "t": int(info["t"]),
        "outcome": info["outcome"],
        "action": action,
        "reward": reward,
        "return": total,
    }


def write_html(rows: list[str], frames: list[dict], meta: dict, path: Path) -> None:
    payload = json.dumps({"rows": rows, "frames": frames, "meta": meta})
    path.write_text(_PAGE.replace("__PAYLOAD__", payload), encoding="utf-8", newline="\n")


def write_gif(rows: list[str], frames: list[dict], meta: dict, path: Path) -> None:
    from matplotlib.animation import PillowWriter

    fig = plt.figure(figsize=(7.2, 5.6), dpi=110)
    ax = fig.add_subplot(111, projection="3d")
    writer = PillowWriter(fps=4)
    path.parent.mkdir(parents=True, exist_ok=True)
    with writer.saving(fig, str(path), dpi=110):
        for frame in frames:
            ax.clear()
            _draw_mpl(ax, rows, frame, meta)
            writer.grab_frame()
    plt.close(fig)


def _draw_mpl(ax, rows: list[str], frame: dict, meta: dict) -> None:
    height = len(rows)
    width = len(rows[0])
    for y, row in enumerate(rows):
        for x, char in enumerate(row):
            if char == "#":
                _box(ax, x, y, 0, 1, 1, 1.15, "#4a4a4a")
            else:
                color = {"P": "#8fd694", "D": "#8db4e2", "C": "#f6c85f"}.get(char, "#eceae4")
                _box(ax, x, y, 0, 1, 1, 0.06, color)
            if char == "C":
                _box(ax, x + 0.35, y + 0.35, 0.06, 0.3, 0.3, 0.85, "#e0a020")
    if frame["carrying"] == 0 and frame["outcome"] != "delivered":
        px, py = meta["pickup"]
        _box(ax, px + 0.28, py + 0.28, 0.08, 0.44, 0.44, 0.28, "#8b5a2b")
    rx, ry = frame["x"], frame["y"]
    _box(ax, rx + 0.22, ry + 0.22, 0.08, 0.56, 0.56, 0.42, "#d94747")
    if frame["carrying"]:
        _box(ax, rx + 0.34, ry + 0.34, 0.50, 0.32, 0.32, 0.22, "#8b5a2b")
    if frame["outcome"] == "delivered":
        dx, dy = meta["dropoff"]
        _box(ax, dx + 0.28, dy + 0.28, 0.08, 0.44, 0.44, 0.28, "#8b5a2b")
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_zlim(0, 1.6)
    ax.set_box_aspect((width, height, 1.8))
    ax.view_init(elev=28, azim=-58)
    ax.set_axis_off()
    outcome = frame["outcome"] or "running"
    ax.set_title(
        f"S1 warehouse  step {frame['t']}  battery {frame['battery']}/9  "
        f"package {'on robot' if frame['carrying'] else 'at pickup'}  {outcome}",
        fontsize=9,
    )


def _box(ax, x, y, z, w, d, h, color) -> None:
    v = np.array(
        [
            [x, y, z],
            [x + w, y, z],
            [x + w, y + d, z],
            [x, y + d, z],
            [x, y, z + h],
            [x + w, y, z + h],
            [x + w, y + d, z + h],
            [x, y + d, z + h],
        ],
        dtype=float,
    )
    faces = [
        [v[0], v[1], v[2], v[3]],
        [v[4], v[5], v[6], v[7]],
        [v[0], v[1], v[5], v[4]],
        [v[1], v[2], v[6], v[5]],
        [v[2], v[3], v[7], v[6]],
        [v[3], v[0], v[4], v[7]],
    ]
    ax.add_collection3d(Poly3DCollection(faces, facecolors=color, edgecolors="#222222", linewidths=0.3))


_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Warehouse 3D playback</title>
<style>
  body { margin: 0; background: #1c2430; color: #e8e6e1; font-family: Segoe UI, sans-serif; }
  header { padding: 14px 18px 0; }
  h1 { font-size: 18px; margin: 0 0 4px; }
  p { margin: 0; color: #b7c0cc; font-size: 13px; }
  #view { width: 100%; height: 640px; display: block; background: #243044; }
  .bar { display: flex; gap: 10px; align-items: center; padding: 10px 18px 18px; }
  button { background: #d94747; color: white; border: 0; border-radius: 6px; padding: 8px 14px; cursor: pointer; }
  input[type=range] { flex: 1; }
  #readout { min-width: 280px; font-size: 14px; }
</style>
</head>
<body>
<header>
  <h1>Warehouse playback</h1>
  <p id="sub"></p>
</header>
<div id="view"></div>
<div class="bar">
  <button id="play" type="button">Play</button>
  <input id="scrub" type="range" min="0" value="0" />
  <div id="readout"></div>
</div>
<script type="importmap">
{ "imports": {
  "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
  "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"
} }
</script>
<script type="module">
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
const DATA = __PAYLOAD__;
const host = document.getElementById("view");
const scrub = document.getElementById("scrub");
const playBtn = document.getElementById("play");
const readout = document.getElementById("readout");
scrub.max = String(DATA.frames.length - 1);
document.getElementById("sub").textContent =
  "RL model: " + DATA.meta.policy + " · not a random walk · drag to orbit the 3D view · " +
  DATA.meta.steps + " steps · " + DATA.meta.outcome;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x243044);
const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 100);
camera.position.set(9, 8, 11);
const renderer = new THREE.WebGLRenderer({ antialias: true });
host.appendChild(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(2.5, 0.4, 2.5);
controls.update();
scene.add(new THREE.AmbientLight(0xffffff, 0.65));
const sun = new THREE.DirectionalLight(0xffffff, 0.9);
sun.position.set(6, 12, 4);
scene.add(sun);

function addBox(x, z, y, w, d, h, color) {
  const mesh = new THREE.Mesh(
    new THREE.BoxGeometry(w, h, d),
    new THREE.MeshStandardMaterial({ color })
  );
  mesh.position.set(x, y + h / 2, z);
  scene.add(mesh);
  return mesh;
}
const rows = DATA.rows;
for (let y = 0; y < rows.length; y++) {
  for (let x = 0; x < rows[y].length; x++) {
    const ch = rows[y][x];
    if (ch === "#") addBox(x + 0.5, y + 0.5, 0, 0.92, 0.92, 1.15, 0x3b3b3b);
    else {
      const color = ch === "P" ? 0x8fd694 : ch === "D" ? 0x8db4e2 : ch === "C" ? 0xf6c85f : 0xf4f4f0;
      addBox(x + 0.5, y + 0.5, 0, 0.96, 0.96, 0.06, color);
    }
    if (ch === "C") addBox(x + 0.5, y + 0.5, 0.06, 0.28, 0.28, 0.9, 0xe0a020);
  }
}
const robot = addBox(0, 0, 0.08, 0.55, 0.55, 0.4, 0xd94747);
const pack = addBox(0, 0, 0.08, 0.32, 0.32, 0.24, 0x8b5a2b);

function draw(index) {
  const frame = DATA.frames[index];
  robot.position.set(frame.x + 0.5, 0.08 + 0.2, frame.y + 0.5);
  const delivered = frame.outcome === "delivered";
  if (frame.carrying) {
    pack.visible = true;
    pack.position.set(frame.x + 0.5, 0.58, frame.y + 0.5);
  } else if (!delivered) {
    pack.visible = true;
    pack.position.set(DATA.meta.pickup[0] + 0.5, 0.2, DATA.meta.pickup[1] + 0.5);
  } else {
    pack.visible = true;
    pack.position.set(DATA.meta.dropoff[0] + 0.5, 0.2, DATA.meta.dropoff[1] + 0.5);
  }
  const where = frame.carrying ? "on the robot" : (delivered ? "delivered" : "at pickup");
  readout.textContent = "RL POLICY  step " + frame.t + "  ·  action " + (frame.action || "—") + "  ·  reward " + frame.reward + "  ·  return " + frame.return + "  ·  battery " + frame.battery + "/9  ·  package " + where + "  ·  " + (frame.outcome || "running");
}
function fit() {
  const w = host.clientWidth, h = host.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / Math.max(h, 1);
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", fit);
fit();
function loop() { requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); }
loop();
let timer = null;
playBtn.addEventListener("click", () => {
  if (timer) { clearInterval(timer); timer = null; playBtn.textContent = "Play"; return; }
  playBtn.textContent = "Pause";
  timer = setInterval(() => {
    let i = Number(scrub.value) + 1;
    if (i >= DATA.frames.length) i = 0;
    scrub.value = String(i);
    draw(i);
    if (i === DATA.frames.length - 1) { clearInterval(timer); timer = null; playBtn.textContent = "Play"; }
  }, 420);
});
scrub.addEventListener("input", () => draw(Number(scrub.value)));
draw(0);
</script>
</body>
</html>
"""


def main() -> int:
    ensure_dirs()
    rows, frames, meta = record()
    html = FIGURES_DIR / "warehouse_3d.html"
    gif = FIGURES_DIR / "warehouse_3d.gif"
    write_html(rows, frames, meta, html)
    write_gif(rows, frames, meta, gif)
    print(f"html {html}")
    print(f"gif {gif}")
    print(f"steps {meta['steps']} outcome {meta['outcome']} map {rows}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
