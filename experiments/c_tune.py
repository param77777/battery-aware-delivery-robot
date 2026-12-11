#!/usr/bin/env python
"""Stage C5: S6-only coordinate search for ST-Dyna and Dyna-Q+ kappa.

    python experiments/c_tune.py --workers 15 --chunk 30 --runs-only
    python experiments/c_tune.py --workers 15

Tuning seeds 100-109, scenario S6 (never reported). Selection: mean post-change
regret over the first 1000 post-change episodes, subject to mean S0-like false
alerts (alerts before the change, after warm-up) <= st_dyna.max_false_alerts_s0.

Coordinate order: theta in {0.3, 0.5, 0.8}, then kappa in {0.003, 0.01, 0.03},
then boost_decay_episodes in {100, 500, 1000}. Dyna-Q+ kappa is independent.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.agents.runner import run_learning  # noqa: E402
from rlbot.agents.sweep import MORE_WORK_EXIT_CODE, add_sweep_args, resolve_workers, run_jobs  # noqa: E402
from rlbot.config import load_config  # noqa: E402
from rlbot.metrics.curves import regret  # noqa: E402
from rlbot.paths import RAW_DIR, TABLES_DIR, ensure_dirs  # noqa: E402

THETA_GRID = (0.3, 0.5, 0.8)
KAPPA_GRID = (0.003, 0.01, 0.03)
BOOST_GRID = (100, 500, 1000)
DEFAULT_KAPPA = 0.01
DEFAULT_BOOST = 500
CHOSEN_PATH = TABLES_DIR / "c_tune_chosen.json"
YAML_PATH = ROOT / "configs" / "default.yaml"


def _stem(algo: str, tag: str, seed: int) -> str:
    return f"{algo}__{tag}__seed{seed}"


TUNE_CACHE = RAW_DIR / "stagec" / "tune"


def _raw(algo: str, tag: str, seed: int) -> Path:
    return TUNE_CACHE / f"{_stem(algo, tag, seed)}.npz"


def _job(spec: dict) -> str:
    path = _raw(spec["algo"], spec["tag"], spec["seed"])
    if path.exists():
        return f"{path.name} (cached)"
    t0 = time.perf_counter()
    res = run_learning(
        spec["algo"],
        spec["overrides"],
        spec["scenario"],
        spec["seed"],
        spec["episodes"],
        spec["eval_every"],
        change_episode=spec["change_episode"],
    )
    wall = time.perf_counter() - t0
    payload = {
        "eval_episode": res["eval_episode"],
        "eval_rho": res["eval_rho"],
        "train_seconds": res["train_seconds"],
        "eval_seconds": res["eval_seconds"],
        "wall": wall,
        "episodes_run": res["episodes_run"],
        "n_alerts": int(res.get("n_alerts", 0)),
        "forgetting_events": int(res.get("forgetting_events", 0)),
        "alert_start_episode": res.get("alert_start_episode", np.zeros(0, dtype=np.int64)),
        "alert_region_size": res.get("alert_region_size", np.zeros(0, dtype=np.int64)),
    }
    _atomic_savez(path, **payload)
    return f"{path.name} {wall:7.1f}s"


def _atomic_savez(path: Path, **payload) -> None:
    """Write then replace, so a kill cannot leave a half-written cache file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        np.savez(handle, **payload)
    os.replace(tmp, path)


def _done(spec: dict) -> bool:
    return _raw(spec["algo"], spec["tag"], spec["seed"]).exists()


def _false_alerts(starts: np.ndarray, *, change: int, warmup: int) -> int:
    if starts.size == 0:
        return 0
    return int(np.sum((starts >= warmup) & (starts < change)))


def _spec_key(spec: dict) -> tuple:
    overrides = tuple(sorted((str(key), repr(spec["overrides"][key])) for key in spec["overrides"]))
    return (
        spec["algo"],
        spec["scenario"],
        int(spec["seed"]),
        int(spec["episodes"]),
        int(spec["eval_every"]),
        int(spec["change_episode"]),
        overrides,
    )


def _reuse_identical(jobs: list[dict], donors: list[dict]) -> int:
    """Copy a finished cache file when algo, seed and overrides already match.

    Coordinate search repeats the default point. The copy is that finished run,
    not a new mean.
    """
    index: dict[tuple, dict] = {}
    for spec in donors:
        if _done(spec):
            index[_spec_key(spec)] = spec
    reused = 0
    for spec in jobs:
        if _done(spec):
            continue
        donor = index.get(_spec_key(spec))
        if donor is None:
            continue
        dest = _raw(spec["algo"], spec["tag"], spec["seed"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_raw(donor["algo"], donor["tag"], donor["seed"]), dest)
        reused += 1
    return reused


def _summarise(specs: list[dict], *, change: int, warmup: int, window: int, eval_every: int) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for spec in specs:
        grouped.setdefault(spec["tag"], []).append(spec)
    rows = []
    for tag, items in grouped.items():
        done = [spec for spec in items if _done(spec)]
        base = {
            "algo": items[0]["algo"],
            "tag": tag,
            "n_seeds": len(items),
            "n_seeds_done": len(done),
            "status": "complete" if len(done) == len(items) else "unfinished",
            "mean_regret_first1000": "",
            "mean_false_alerts": "",
            "max_false_alerts": "",
            "theta": items[0]["overrides"].get("theta", ""),
            "kappa": items[0]["overrides"].get("kappa", ""),
            "boost_decay_episodes": items[0]["overrides"].get("boost_decay_episodes", ""),
        }
        if len(done) != len(items):
            rows.append(base)
            continue
        regrets = []
        alarms = []
        for spec in items:
            data = np.load(_raw(spec["algo"], spec["tag"], spec["seed"]))
            regrets.append(
                regret(
                    data["eval_episode"],
                    data["eval_rho"],
                    start_episode=change,
                    window_episodes=window,
                    eval_every=eval_every,
                )
            )
            starts = np.asarray(data["alert_start_episode"], dtype=np.int64)
            alarms.append(_false_alerts(starts, change=change, warmup=warmup))
        base["mean_regret_first1000"] = float(np.mean(regrets))
        base["mean_false_alerts"] = float(np.mean(alarms))
        base["max_false_alerts"] = int(np.max(alarms))
        rows.append(base)
    return rows


def _pick(rows: list[dict], *, cap: float, label: str) -> tuple[dict, str]:
    if any(row.get("status") != "complete" for row in rows):
        missing = [row["tag"] for row in rows if row.get("status") != "complete"]
        raise SystemExit(f"{label}: refusing to choose; unfinished configs {missing}")
    eligible = [row for row in rows if row["mean_false_alerts"] <= cap] if cap is not None else list(rows)
    reason = f"{label}: {len(eligible)}/{len(rows)} configs with mean false alerts <= {cap}"
    if not eligible:
        if label == "theta":
            chosen = max(rows, key=lambda r: (float(r["theta"] or 0.0), -r["mean_false_alerts"]))
            reason += f"; NONE met the cap, raising theta to {chosen['theta']} (C-G4)"
        else:
            chosen = min(rows, key=lambda r: (r["mean_false_alerts"], r["mean_regret_first1000"]))
            reason += f"; NONE met the cap, keeping lowest-FA {chosen['tag']} (C-G4)"
        return chosen, reason
    chosen = min(eligible, key=lambda r: (r["mean_regret_first1000"], r["mean_false_alerts"]))
    reason += f"; selected {chosen['tag']} mean regret {chosen['mean_regret_first1000']:.6f}"
    return chosen, reason


def _stdyna_jobs(cfg, seeds, episodes, eval_every, change, tag, overrides) -> list[dict]:
    jobs = []
    for seed in seeds:
        jobs.append({
            "algo": "stdyna",
            "tag": tag,
            "seed": int(seed),
            "scenario": "S6",
            "episodes": episodes,
            "eval_every": eval_every,
            "change_episode": change,
            "overrides": {
                "n_planning": 20,
                "epsilon": 0.1,
                "epsilon_schedule": "fixed",
                "alpha": 0.1,
                "initial_q": 0.0,
                **overrides,
            },
        })
    return jobs


def _dynaplus_jobs(seeds, episodes, eval_every, change, kappa: float) -> list[dict]:
    tag = f"dynaplus_kappa_{kappa:g}"
    jobs = []
    for seed in seeds:
        jobs.append({
            "algo": "dynaplus",
            "tag": tag,
            "seed": int(seed),
            "scenario": "S6",
            "episodes": episodes,
            "eval_every": eval_every,
            "change_episode": change,
            "overrides": {
                "n_planning": 20,
                "epsilon": 0.1,
                "epsilon_schedule": "fixed",
                "alpha": 0.1,
                "initial_q": 0.0,
                "kappa": float(kappa),
            },
        })
    return jobs


def _replace_in_section(text: str, section: str, key: str, value: str) -> str:
    lines = text.splitlines(keepends=True)
    in_section = False
    for i, line in enumerate(lines):
        stripped = line.split("#", 1)[0].rstrip()
        if stripped == f"{section}:":
            in_section = True
            continue
        if in_section and stripped and not line.startswith((" ", "\t")):
            in_section = False
        if in_section and re.match(rf"^  {re.escape(key)}:", line):
            comment = ""
            if "#" in line:
                comment = "  #" + line.split("#", 1)[1].rstrip("\n")
            newline = "\n" if line.endswith("\n") else ""
            lines[i] = f"  {key}: {value}{comment}{newline}"
            return "".join(lines)
    raise SystemExit(f"failed to patch {section}.{key}")


def _patch_yaml(section_updates: dict[str, dict[str, str]]) -> None:
    text = YAML_PATH.read_text(encoding="utf-8")
    for section, updates in section_updates.items():
        for key, value in updates.items():
            text = _replace_in_section(text, section, key, value)
    YAML_PATH.write_text(text, encoding="utf-8", newline="\n")


def _log(message: str) -> None:
    print(message, flush=True)
    path = TABLES_DIR / "c5_progress.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(message + "\n")


def _write_table(rows: list[dict], notes: list[str], chosen: dict, *, complete: bool) -> None:
    if not rows:
        return
    table = TABLES_DIR / "c5_tuning.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = ["Stage C5 S6 tuning (seeds 100-109; S6 never reported as an evaluation result)\n"]
    if not complete:
        lines.append("INCOMPLETE: later configs are unfinished. Their means are blank. Hyperparameters are not final.\n")
    for row in rows:
        if row["status"] != "complete":
            lines.append(
                f"{row['algo']:8s} {row['tag']:28s} UNFINISHED "
                f"{row['n_seeds_done']}/{row['n_seeds']} seeds\n"
            )
            continue
        lines.append(
            f"{row['algo']:8s} {row['tag']:28s} regret1k {row['mean_regret_first1000']:.6f} "
            f"FA {row['mean_false_alerts']:.3f} (max {row['max_false_alerts']})\n"
        )
    if notes:
        lines.append("\n" + "\n".join(notes) + "\n")
    if complete:
        lines.append(
            f"chosen ST-Dyna theta={chosen['theta']} kappa={chosen['kappa']} "
            f"boost_decay_episodes={chosen['boost_decay_episodes']}\n"
        )
        lines.append(f"chosen Dyna-Q+ kappa={chosen['dynaplus_kappa']}\n")
    else:
        partial = {key: chosen[key] for key in ("theta", "kappa", "boost_decay_episodes", "dynaplus_kappa") if key in chosen}
        lines.append(f"partial selection (not final): {partial}\n")
    (TABLES_DIR / "c5_tuning.txt").write_text("".join(lines), encoding="utf-8", newline="\n")


def _load_chosen() -> dict:
    if CHOSEN_PATH.exists():
        return json.loads(CHOSEN_PATH.read_text(encoding="utf-8"))
    return {}


def _save_chosen(data: dict) -> None:
    CHOSEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHOSEN_PATH.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_cache_snapshot(cfg, seeds, episodes, eval_every, change, window, warmup, cap) -> int:
    """Write c5_tuning.* from the cache. Never trains. Never patches yaml."""
    chosen = _load_chosen()
    notes: list[str] = []
    kw = dict(change=change, warmup=warmup, window=window, eval_every=eval_every)
    theta_jobs = []
    for value in THETA_GRID:
        theta_jobs.extend(_stdyna_jobs(
            cfg, seeds, episodes, eval_every, change,
            f"stdyna_theta_{value:g}",
            {"theta": value, "kappa": DEFAULT_KAPPA, "boost_decay_episodes": DEFAULT_BOOST},
        ))
    theta_rows = _summarise(theta_jobs, **kw)
    rows: list[dict] = list(theta_rows)
    theta = chosen.get("theta")
    if all(row["status"] == "complete" for row in theta_rows):
        pick_t, note_t = _pick(theta_rows, cap=cap, label="theta")
        notes.append(note_t)
        theta = float(pick_t["theta"])
        chosen["theta"] = theta
    else:
        notes.append("theta grid unfinished; theta is not chosen")

    if theta is not None:
        kappa_jobs = []
        for value in KAPPA_GRID:
            kappa_jobs.extend(_stdyna_jobs(
                cfg, seeds, episodes, eval_every, change,
                f"stdyna_kappa_{value:g}",
                {"theta": float(theta), "kappa": value, "boost_decay_episodes": DEFAULT_BOOST},
            ))
        kappa_rows = _summarise(kappa_jobs, **kw)
        rows.extend(kappa_rows)
        kappa = chosen.get("kappa")
        if all(row["status"] == "complete" for row in kappa_rows):
            pick_k, note_k = _pick(kappa_rows, cap=cap, label="kappa")
            notes.append(note_k)
            kappa = float(pick_k["kappa"])
            chosen["kappa"] = kappa
        else:
            notes.append(
                "kappa grid unfinished; kappa is not chosen "
                f"({sum(r['n_seeds_done'] for r in kappa_rows)}/"
                f"{sum(r['n_seeds'] for r in kappa_rows)} seeds on disk)"
            )
            chosen.pop("kappa", None)
            kappa = None
        boost_jobs = []
        for value in BOOST_GRID:
            boost_jobs.extend(_stdyna_jobs(
                cfg, seeds, episodes, eval_every, change,
                f"stdyna_boost_{value}",
                {
                    "theta": float(theta),
                    "kappa": float(kappa if kappa is not None else DEFAULT_KAPPA),
                    "boost_decay_episodes": int(value),
                },
            ))
        boost_rows = _summarise(boost_jobs, **kw)
        rows.extend(boost_rows)
        if kappa is not None and all(row["status"] == "complete" for row in boost_rows):
            pick_b, note_b = _pick(boost_rows, cap=cap, label="boost_decay_episodes")
            notes.append(note_b)
            chosen["boost_decay_episodes"] = int(pick_b["boost_decay_episodes"])
        else:
            notes.append("boost_decay grid unfinished; boost_decay_episodes is not chosen")
            chosen.pop("boost_decay_episodes", None)
    else:
        notes.append("kappa and boost grids skipped because theta is not chosen")

    dynaplus_jobs = []
    for value in KAPPA_GRID:
        dynaplus_jobs.extend(_dynaplus_jobs(seeds, episodes, eval_every, change, value))
    dynaplus_rows = _summarise(dynaplus_jobs, **kw)
    rows.extend(dynaplus_rows)
    if all(row["status"] == "complete" for row in dynaplus_rows):
        pick_d = min(dynaplus_rows, key=lambda r: (r["mean_regret_first1000"], r["mean_false_alerts"]))
        notes.append(
            f"dynaplus: selected {pick_d['tag']} mean regret {pick_d['mean_regret_first1000']:.6f}"
        )
        chosen["dynaplus_kappa"] = float(pick_d["kappa"])
    else:
        notes.append(
            "Dyna-Q+ kappa grid unfinished; rl.kappa is not chosen "
            f"({sum(r['n_seeds_done'] for r in dynaplus_rows)}/"
            f"{sum(r['n_seeds'] for r in dynaplus_rows)} seeds on disk)"
        )
        chosen.pop("dynaplus_kappa", None)

    chosen["selection_complete"] = False
    chosen["notes"] = notes
    _save_chosen(chosen)
    _write_table(rows, notes, chosen, complete=False)
    text = (TABLES_DIR / "c5_tuning.txt").read_text(encoding="utf-8")
    print(text, end="" if text.endswith("\n") else "\n")
    print("tables-only: configs/default.yaml was not patched", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_sweep_args(parser)
    parser.add_argument(
        "--smoke-episodes", type=int, default=0,
        help="one short S6 job under results/raw/stagec/tune_smoke; does not choose hyperparameters",
    )
    parser.add_argument(
        "--tables-only",
        action="store_true",
        help="summarise results/raw/stagec/tune; do not train; do not patch yaml",
    )
    args = parser.parse_args(argv)
    ensure_dirs()
    cfg = load_config()
    seeds = [int(s) for s in cfg.seeds.tuning]
    episodes = int(cfg.scenarios.total_episodes)
    eval_every = int(cfg.metrics.eval_every_episodes)
    change = int(cfg.scenarios.change_episode)
    window = int(cfg.metrics.regret_window_episodes)
    warmup = int(cfg.st_dyna.warmup_episodes)
    cap = float(cfg.st_dyna.max_false_alerts_s0)
    workers = resolve_workers(args.workers)
    if int(args.smoke_episodes) > 0:
        global TUNE_CACHE
        TUNE_CACHE = RAW_DIR / "stagec" / "tune_smoke"
        smoke_episodes = int(args.smoke_episodes)
        smoke_jobs = _stdyna_jobs(
            cfg, seeds[:1], smoke_episodes, eval_every, change,
            "stdyna_theta_smoke",
            {"theta": THETA_GRID[0], "kappa": DEFAULT_KAPPA, "boost_decay_episodes": DEFAULT_BOOST},
        )
        print(
            f"Stage C5 SMOKE: {smoke_episodes} episodes, 1 job, workers 1, cache {TUNE_CACHE}",
            flush=True,
        )
        print(
            "SMOKE ONLY: this is not the S6 grid. Tuning did not finish. "
            "Hyperparameters were NOT chosen.",
            flush=True,
        )
        run_jobs(_job, smoke_jobs, workers=1, chunk=1, is_done=_done, label="run")
        print("SMOKE ONLY: stopped before selection. configs/default.yaml was not changed.", flush=True)
        return 0
    if args.tables_only:
        return _write_cache_snapshot(cfg, seeds, episodes, eval_every, change, window, warmup, cap)
    chosen = _load_chosen()
    chosen.pop("selection_complete", None)
    budget = int(args.chunk)
    ran_jobs = False
    notes: list[str] = []
    summarise_kw = dict(change=change, warmup=warmup, window=window, eval_every=eval_every)

    def run_stage(name: str, jobs: list[dict]) -> bool:
        nonlocal ran_jobs
        pending = [job for job in jobs if not _done(job)]
        _log(f"Stage C5 {name}: {len(jobs)} runs, {len(pending)} missing, workers {workers}")
        if not pending:
            return False
        _, remaining = run_jobs(
            _job, jobs, workers=workers, chunk=budget, is_done=_done, label="run"
        )
        ran_jobs = True
        return remaining

    def checkpoint(rows: list[dict], *, complete: bool) -> None:
        payload = dict(chosen)
        payload["selection_complete"] = bool(complete)
        payload["notes"] = list(notes)
        _save_chosen(payload)
        _write_table(rows, notes, chosen, complete=complete)

    theta_jobs = []
    for value in THETA_GRID:
        theta_jobs.extend(_stdyna_jobs(
            cfg, seeds, episodes, eval_every, change,
            f"stdyna_theta_{value:g}",
            {"theta": value, "kappa": DEFAULT_KAPPA, "boost_decay_episodes": DEFAULT_BOOST},
        ))
    if run_stage("theta", theta_jobs):
        checkpoint(_summarise(theta_jobs, **summarise_kw), complete=False)
        _log("theta stage incomplete; not choosing theta")
        return MORE_WORK_EXIT_CODE
    theta_rows = _summarise(theta_jobs, **summarise_kw)
    pick_t, note_t = _pick(theta_rows, cap=cap, label="theta")
    chosen["theta"] = float(pick_t["theta"])
    notes.append(note_t)
    checkpoint(theta_rows, complete=False)
    _log(note_t)
    if budget and ran_jobs:
        _log("chunk budget used; stopping before the next family")
        return MORE_WORK_EXIT_CODE

    theta = chosen["theta"]
    kappa_jobs = []
    for value in KAPPA_GRID:
        kappa_jobs.extend(_stdyna_jobs(
            cfg, seeds, episodes, eval_every, change,
            f"stdyna_kappa_{value:g}",
            {"theta": theta, "kappa": value, "boost_decay_episodes": DEFAULT_BOOST},
        ))
    reused = _reuse_identical(kappa_jobs, theta_jobs)
    if reused:
        _log(f"reused {reused} identical cached runs for the kappa grid")
    if run_stage("kappa", kappa_jobs):
        checkpoint(theta_rows + _summarise(kappa_jobs, **summarise_kw), complete=False)
        _log("kappa stage incomplete; not choosing kappa")
        return MORE_WORK_EXIT_CODE
    kappa_rows = _summarise(kappa_jobs, **summarise_kw)
    pick_k, note_k = _pick(kappa_rows, cap=cap, label="kappa")
    chosen["kappa"] = float(pick_k["kappa"])
    notes.append(note_k)
    checkpoint(theta_rows + kappa_rows, complete=False)
    _log(note_k)
    if budget and ran_jobs:
        _log("chunk budget used; stopping before the next family")
        return MORE_WORK_EXIT_CODE

    kappa = chosen["kappa"]
    boost_jobs = []
    for value in BOOST_GRID:
        boost_jobs.extend(_stdyna_jobs(
            cfg, seeds, episodes, eval_every, change,
            f"stdyna_boost_{value}",
            {"theta": theta, "kappa": kappa, "boost_decay_episodes": int(value)},
        ))
    reused = _reuse_identical(boost_jobs, theta_jobs + kappa_jobs)
    if reused:
        _log(f"reused {reused} identical cached runs for the boost grid")
    if run_stage("boost", boost_jobs):
        checkpoint(theta_rows + kappa_rows + _summarise(boost_jobs, **summarise_kw), complete=False)
        _log("boost stage incomplete; not choosing boost_decay_episodes")
        return MORE_WORK_EXIT_CODE
    boost_rows = _summarise(boost_jobs, **summarise_kw)
    pick_b, note_b = _pick(boost_rows, cap=cap, label="boost_decay_episodes")
    chosen["boost_decay_episodes"] = int(pick_b["boost_decay_episodes"])
    notes.append(note_b)
    checkpoint(theta_rows + kappa_rows + boost_rows, complete=False)
    _log(note_b)
    if budget and ran_jobs:
        _log("chunk budget used; stopping before the next family")
        return MORE_WORK_EXIT_CODE

    dynaplus_jobs = []
    for value in KAPPA_GRID:
        dynaplus_jobs.extend(_dynaplus_jobs(seeds, episodes, eval_every, change, value))
    if run_stage("dynaplus", dynaplus_jobs):
        checkpoint(
            theta_rows + kappa_rows + boost_rows + _summarise(dynaplus_jobs, **summarise_kw),
            complete=False,
        )
        _log("dynaplus stage incomplete; not choosing dynaplus kappa")
        return MORE_WORK_EXIT_CODE
    dynaplus_rows = _summarise(dynaplus_jobs, **summarise_kw)
    if any(row["status"] != "complete" for row in dynaplus_rows):
        checkpoint(theta_rows + kappa_rows + boost_rows + dynaplus_rows, complete=False)
        raise SystemExit("dynaplus: refusing to choose; unfinished configs remain")
    pick_d = min(dynaplus_rows, key=lambda r: (r["mean_regret_first1000"], r["mean_false_alerts"]))
    chosen["dynaplus_kappa"] = float(pick_d["kappa"])
    notes.append(
        f"dynaplus: selected {pick_d['tag']} mean regret {pick_d['mean_regret_first1000']:.6f} "
        f"(Dyna-Q+ has no surprise detector; false alerts are 0)"
    )
    if args.runs_only:
        checkpoint(theta_rows + kappa_rows + boost_rows + dynaplus_rows, complete=False)
        _log("runs-only: tables checkpointed, configs/default.yaml not patched")
        return 0

    chosen["selection_complete"] = True
    all_rows = theta_rows + kappa_rows + boost_rows + dynaplus_rows
    _save_chosen(dict(chosen) | {"notes": list(notes)})
    _write_table(all_rows, notes, chosen, complete=True)
    _patch_yaml({
        "st_dyna": {
            "theta": str(chosen["theta"]),
            "kappa": str(chosen["kappa"]),
            "boost_decay_episodes": str(chosen["boost_decay_episodes"]),
            "epsilon_boost_episodes": str(chosen["boost_decay_episodes"]),
        },
        "rl": {
            "kappa": str(chosen["dynaplus_kappa"]),
        },
    })
    _log((TABLES_DIR / "c5_tuning.txt").read_text(encoding="utf-8"))
    _log(f"wrote {TABLES_DIR / 'c5_tuning.csv'} and patched configs/default.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
