"""Open the autonomous software demo, run a seeded case, or replay a log."""

import argparse
import json
from pathlib import Path
from secrets import randbelow
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.env.robot_env import MOVE_DIRS
from rlbot.mission import ACTIONS, CONTROLLERS, Mission, PROFILES, SHOW_FOLDER

CONTROLLER_LABELS = dict(zip(CONTROLLERS, ("Planner only", "Planner + Dyna-Q", "Planner + ST-Dyna")))


def open_demo(seed=None, profile="standard", replay=None, controller="planner_stdyna"):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("Autonomous Warehouse · Software Demo")
    root.geometry("990x745")
    root.minsize(925, 720)
    root.configure(bg="#f4f6f9")
    style = ttk.Style(root)
    style.configure("TButton", padding=(10, 6))
    style.configure("TFrame", background="#f4f6f9")
    style.configure("TLabel", background="#f4f6f9", foreground="#16243a", font=("Segoe UI", 10))
    style.configure("Title.TLabel", font=("Segoe UI Semibold", 21))
    style.configure("Section.TLabel", font=("Segoe UI Semibold", 12))

    content = ttk.Frame(root, padding=20)
    content.pack(fill="both", expand=True)
    ttk.Label(content, text="Autonomous warehouse", style="Title.TLabel").pack(anchor="w")
    job_text = tk.StringVar()
    ttk.Label(content, textvariable=job_text).pack(anchor="w", pady=(3, 12))
    toolbar = ttk.Frame(content)
    toolbar.pack(fill="x", pady=(0, 10))
    profile_box = ttk.Combobox(toolbar, values=tuple(PROFILES.values()), width=44, state="readonly")
    profile_box.set(PROFILES[profile])
    profile_box.pack(side="left", padx=(0, 8))
    controller_box = ttk.Combobox(toolbar, values=tuple(CONTROLLER_LABELS.values()), width=21, state="readonly")
    controller_box.set(CONTROLLER_LABELS[controller])
    controller_box.pack(side="left", padx=(0, 8))
    buttons = ttk.Frame(content)
    buttons.pack(fill="x", pady=(0, 8))

    body = ttk.Frame(content)
    body.pack(fill="both", expand=True)
    board = tk.Canvas(body, width=480, height=480, bg="#fff", highlightthickness=0)
    board.pack(side="left", anchor="n")
    panel = ttk.Frame(body, padding=(22, 5, 0, 0))
    panel.pack(side="left", fill="both", expand=True)

    def section(title):
        ttk.Label(panel, text=title, style="Section.TLabel").pack(anchor="w", pady=(6, 2))
        variable = tk.StringVar()
        ttk.Label(panel, textvariable=variable, wraplength=385, justify="left").pack(anchor="w", pady=(0, 7))
        return variable

    phase_text = section("Mission status")
    sensor_text = section("Simulated sensors")
    action_text = section("Controller decision")
    event_text = section("Last transition")
    log_text = tk.StringVar()
    ttk.Label(content, textvariable=log_text, wraplength=950).pack(anchor="w", pady=(5, 0))
    mission = None
    record = None
    index = 0
    timer = None
    previous_stations = None

    colors = {"#": "#293950", ".": "#eaf0f6", "P": "#ade9c6", "D": "#bad9ff", "C": "#ffe199"}
    marker = {"P": "PICKUP", "D": "DROP-OFF", "C": "CHARGE"}
    outcome_labels = {None: "In progress", "delivered": "Delivered", "dead": "Failed · battery depleted",
                      "timeout": "Failed · step limit reached", "interrupted": "Interrupted",
                      "unreachable": "Stopped · destination unreachable"}

    def draw(frame):
        sensors = frame["sensors"]
        x, y = sensors["position"]
        board.delete("all")
        for row, cells in enumerate(frame["grid"]):
            for col, cell in enumerate(cells):
                px, py = col * 80, row * 80
                board.create_rectangle(px + 2, py + 2, px + 78, py + 78, fill=colors[cell], outline="")
                if cell in marker:
                    board.create_text(px + 40, py + 68, text=marker[cell], fill="#16243a",
                                      font=("Segoe UI Semibold", 9))
        history = record["frames"][:index + 1] if record else mission.frames
        trail = [value for entry in history for value in (
            entry["sensors"]["position"][0] * 80 + 40, entry["sensors"]["position"][1] * 80 + 37,
        )]
        if len(trail) > 2:
            board.create_line(*trail, fill="#82a9d7", width=3)
        cx, cy = x * 80 + 40, y * 80 + 37
        for blocked, (dx, dy) in zip(sensors["blocked"], MOVE_DIRS):
            board.create_line(cx + dx * 17, cy + dy * 17, cx + dx * 33, cy + dy * 33,
                              fill="#bb2727" if blocked else "#17865a", width=4, capstyle="round")
        board.create_oval(cx - 17, cy - 17, cx + 17, cy + 17, fill="#1b4f9a", outline="")
        board.create_text(cx, cy, text="■" if sensors["carrying"] else "R", fill="white",
                          font=("Segoe UI Semibold", 12))

        phase = "Go to drop-off" if sensors["carrying"] else "Find package"
        outcome = frame.get("outcome")
        phase_text.set(f"{outcome_labels[outcome]}  ·  Step {frame['step']}\n" + (phase if not outcome else ""))
        proximity = "   ".join(f"{name}: {'blocked' if seen else 'clear'}"
                                for name, seen in zip(ACTIONS, sensors["blocked"]))
        sensor_text.set(f"Position ({x}, {y})   ·   Battery {sensors['battery']}/9\n"
                        f"Cargo {'on board' if sensors['carrying'] else 'empty'}   ·   "
                        f"Dock {'connected' if sensors['dock_contact'] else 'away'}\n"
                        f"{proximity}\nGrid marks: red = blocked, green = clear")
        if frame["step"]:
            scores = "   ".join(f"{a} {v:.1f}" for a, v in frame["q"].items() if a in frame["allowed"])
            action_text.set(f"{frame['action']}  ·  {'exploration' if frame['exploring'] else 'highest allowed Q'}\n"
                            f"Allowed action values: {scores}")
            effects = [label for key, label in (("slipped", "slip"), ("bumped", "bump"),
                       ("battery_dropped", "battery drop")) if frame[key]]
            surprise = frame["surprise"]
            signal = "collecting counts" if surprise is None else f"{surprise:.2f}"
            event_text.set(f"Reward {frame['reward']:+g}  ·  Drain ×{frame['energy_factor']:g}\n"
                           f"{', '.join(effects) or 'Normal movement / charging'}\n"
                           f"ST-Dyna surprise: {signal}  ·  Alert {'on' if frame['alert'] else 'off'}")
        else:
            action_text.set("Press Run or Step to let the robot choose a move.")
            event_text.set(f"Drain ×{frame['energy_factor']:g}")

    def set_header(seed_value, profile_key, stations, controller_key):
        pickup, dropoff, charger = stations
        job_text.set(f"{PROFILES[profile_key]}  ·  {CONTROLLER_LABELS[controller_key]}  ·  Seed {seed_value}\n"
                     f"Pickup {tuple(pickup)}     Drop-off {tuple(dropoff)}     Charger {tuple(charger)}")

    def stop():
        nonlocal timer
        if timer is not None:
            root.after_cancel(timer)
            timer = None
        run_button.configure(text="Run")

    def preserve_mission():
        if mission and mission.outcome is None and (len(mission.frames) > 1 or mission.events):
            mission.outcome = "interrupted"
            mission.frames[-1]["outcome"] = "interrupted"
            mission.agent.end_episode()
            mission.save()

    def next_frame():
        nonlocal index
        if record:
            index = min(index + 1, len(record["frames"]) - 1)
            draw(record["frames"][index])
            return index < len(record["frames"]) - 1
        if mission and mission.outcome is None:
            draw(mission.step())
            if mission.outcome:
                path = mission.save()
                log_text.set(f"Saved {path.relative_to(SHOW_FOLDER)}")
            return mission.outcome is None
        return False

    def tick():
        nonlocal timer
        timer = None
        if next_frame():
            timer = root.after(280, tick)
        else:
            stop()

    def toggle():
        if timer is not None:
            stop()
        else:
            run_button.configure(text="Pause")
            tick()

    def new_mission(seed_value=None):
        nonlocal mission, record, previous_stations
        stop()
        preserve_mission()
        profile_key = tuple(PROFILES)[profile_box.current()]
        controller_key = CONTROLLERS[controller_box.current()]
        mission = Mission(seed_value if seed_value is not None else randbelow(2**32), profile_key,
                          previous_stations=previous_stations, controller=controller_key)
        previous_stations = mission.stations
        record = None
        set_header(mission.seed, mission.profile, mission.stations, mission.controller)
        draw(mission.frames[0])
        log_text.set("Click an empty cell to block it during the mission, or select Double drain.")

    def change_drain():
        if not record and mission.double_drain():
            log_text.set("World updated: battery drain doubled. The robot still uses its sensor readings and Q values.")

    def block_click(event):
        if record or not mission or not mission.block_cell((event.x // 80, event.y // 80)):
            return
        draw({**mission.frames[-1], "grid": mission.env.grid.cells, "sensors": mission.sense()})
        log_text.set(f"World updated: corridor blocked at ({event.x // 80}, {event.y // 80}).")

    def load_replay(path):
        nonlocal record, index, mission
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if data["format_version"] != 1 or not data["frames"]:
                raise ValueError("Unsupported replay format")
            stations = tuple(data["stations"][role] for role in ("pickup", "dropoff", "charger"))
            set_header(data["seed"], data["profile"], stations, data.get("controller", "planner_stdyna"))
        except (OSError, ValueError, KeyError, TypeError) as error:
            messagebox.showerror("Unable to open replay", str(error))
            return
        stop()
        preserve_mission()
        record, index, mission = data, 0, None
        draw(record["frames"][0])
        log_text.set(f"Replay · {outcome_labels[data['outcome']]} · {data['steps']} steps · {path}")

    def browse_replay():
        path = filedialog.askopenfilename(initialdir=SHOW_FOLDER, filetypes=[("Mission log", "*.json")])
        if path:
            load_replay(path)

    def close():
        stop()
        preserve_mission()
        root.destroy()

    for label, command in (("New mission", new_mission), ("Run", toggle), ("Step", next_frame),
                           ("Double drain", change_drain), ("Open replay", browse_replay)):
        button = ttk.Button(buttons, text=label, command=command)
        button.pack(side="left", padx=(0, 6))
        if label == "Run":
            run_button = button
    board.bind("<Button-1>", block_click)
    root.protocol("WM_DELETE_WINDOW", close)
    new_mission(seed)
    if replay:
        load_replay(replay)
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="standard")
    parser.add_argument("--controller", choices=CONTROLLERS, default="planner_stdyna")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_true", help="Run to completion and save the trace")
    mode.add_argument("--replay", type=Path, help="Open a saved mission.json")
    parser.add_argument("--output-dir", type=Path, default=SHOW_FOLDER, help="Headless log directory")
    args = parser.parse_args()
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.headless:
        mission = Mission(args.seed if args.seed is not None else randbelow(2**32), args.profile,
                          controller=args.controller)
        while mission.outcome is None:
            mission.step()
        print(f"{mission.outcome} in {len(mission.frames) - 1} steps: {mission.save(args.output_dir)}")
    else:
        open_demo(args.seed, args.profile, args.replay, args.controller)


if __name__ == "__main__":
    main()
