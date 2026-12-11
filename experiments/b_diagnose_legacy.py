#!/usr/bin/env python
"""Stage B, Task 2: diagnose the legacy n-step SARSA and ST-Dyna anomalies (report only).

    python experiments/b_diagnose_legacy.py nstep     # legacy Q-learning vs n-step SARSA, S0
    python experiments/b_diagnose_legacy.py compare   # legacy Q / Dyna-Q / Dyna-Q+ / ST-Dyna, S0
    python experiments/b_diagnose_legacy.py stdyna    # legacy ST-Dyna alerts + forgetting, S0 and S1

Runs the FROZEN pre-Stage-B agents (rlbot/agents/legacy.py) with the OLD runner
semantics: Q0 = rl.optimistic_q0, the config decay overriding epsilon, and the
episode end passed as terminated. Seed 0, old protocol (change at 300).
Findings: ISSUES.md #17.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rlbot.agents import legacy as L
from rlbot.config import load_config
from rlbot.env.robot_env import RobotEnv
from rlbot.model.exact import build_model
from rlbot.physics.dynamics import nominal_params, scenario_params
from rlbot.seeding import make_rngs
from rlbot.metrics.reference import scenario_model, J_star
from rlbot.dp.value_iteration import J_gamma

def make(name, cfg, rng, baseline, cells):
    dec = cfg.rl.decaying_epsilon
    common = dict(n_states=582, n_actions=5, gamma=0.99, alpha=0.1, initial_q=float(cfg.rl.optimistic_q0),
                  epsilon=float(dec.start), rng=rng, cfg=cfg)
    if name == "nstep": return L.NStepSarsa(**common, n_steps=4)
    if name == "qlearn": return L.QLearning(**common)
    if name == "dyna": return L.DynaQ(**common, n_planning=20)
    if name == "dynaplus": return L.DynaQPlus(**common, n_planning=20, kappa=0.01)
    if name == "stdyna":
        return L.STDyna(**common, n_planning=20, kappa=0.01, surprise_threshold=0.5, local_radius=2,
                        epsilon_boost=0.3, transition_baseline=baseline, state_cells=cells)

# The legacy agents read rl.decaying_epsilon from the config; pin the OLD value (200
# episodes) so this reproduces the pre-Stage-B runner after the protocol change.
LEGACY_OVERRIDES = {"rl": {"decaying_epsilon": {"start": 1.0, "end": 0.05, "episodes": 200}}}


def run(name, scenario, episodes, change, seed=0, log=print):
    cfg = load_config().override(LEGACY_OVERRIDES)
    rngs = make_rngs(base_seed=0, run_id=seed, cfg=cfg)
    env = RobotEnv(cfg=cfg, rng=rngs.env); env.set_params(nominal_params(cfg))
    baseline = build_model(params=env.params, cfg=cfg).P if name == "stdyna" else None
    ag = make(name, cfg, rngs.agent, baseline, env.grid.state_cells)
    st = {"alerts": [], "forget_calls": 0, "forget_removed": 0, "region": [], "model_size": [], "maxdiff": 0.0,
          "nonzero_score": 0, "steps_high": 0, "score_events": 0}
    if name == "stdyna":
        orig_forget = ag._forget_local_model
        def forget():
            before = len(ag.model); orig_forget(); st["forget_calls"] += 1; st["forget_removed"] += before - len(ag.model)
        ag._forget_local_model = forget
        orig_sur = ag._surprise_for
        def sur(s, a, s2):
            z = orig_sur(s, a, s2); st["score_events"] += 1; st["nonzero_score"] += int(z > 0); return z
        ag._surprise_for = sur
    win = {"ret": [], "len": [], "dead": [], "bumps": [], "rho": []}
    t = 0; was = False; cur = "S0"
    for ep in range(episodes):
        if scenario != "S0" and ep == change:
            env.set_params(scenario_params(scenario, cfg)); cur = scenario
        ag.reset_episode(); s, _ = env.reset(); ag.begin_episode(ep)
        a = ag.choose_action(s); R = 0; n = 0; bumps = 0
        while True:
            s2, r, term, trunc, info = env.step(a); R += r; n += 1; t += 1; bumps += int(info.get("bumped", False))
            done = term or trunc
            a2 = None if done else ag.choose_action(int(s2))
            ag.train_step(s, a, r, s2, done, next_action=a2)        # OLD: episode_done as terminated
            if name == "stdyna":
                if ag.alert and not was: st["alerts"].append([t, None, ep, len(ag.local_region)])
                if was and not ag.alert: st["alerts"][-1][1] = t
                was = ag.alert
                for k in ag.fast_surprise:
                    d = ag.fast_surprise[k] - ag.slow_surprise.get(k, 0.0)
                    if d > st["maxdiff"]: st["maxdiff"] = d
            if done: break
            s, a = int(s2), a2
        win["ret"].append(R); win["len"].append(n); win["dead"].append(info.get("outcome") == "dead"); win["bumps"].append(bumps)
        if name == "stdyna": st["region"].append(len(ag.local_region)); st["model_size"].append(len(ag.model))
        if (ep + 1) % 100 == 0:
            pol = np.argmax(ag.Q, axis=1)
            base = load_config()   # reference models do not depend on the epsilon override
            win["rho"].append(J_gamma(scenario_model(cur, base), pol, 0.99) / J_star(cur, 0.99, base))
    return win, st, ag

if __name__ == "__main__":
    which = sys.argv[1]
    if which == "nstep":
        for name in ("qlearn", "nstep"):
            w, _, ag = run(name, "S0", 1000, 300)
            for lo in range(0, 1000, 200):
                sl = slice(lo, lo + 200)
                print(f"legacy {name:6s} ep {lo:4d}-{lo+199}: return {np.mean(w['ret'][sl]):8.1f} length {np.mean(w['len'][sl]):6.1f} "
                      f"death {np.mean(w['dead'][sl]):.3f} bumps/ep {np.mean(w['bumps'][sl]):5.1f}")
            print(f"legacy {name} exact rho every 100 ep: {np.round(w['rho'], 2)}")
            print(f"legacy {name} Q stats: mean {ag.Q[:580].mean():.1f}, frac of Q still at 120: {np.mean(ag.Q[:580] == 120.0):.3f}, min {ag.Q[:580].min():.1f}")
    elif which == "compare":
        for name in ("qlearn", "dyna", "dynaplus", "stdyna"):
            w, st, ag = run(name, "S0", 1000, 300)
            dead = [np.mean(w["dead"][lo:lo+200]) for lo in range(0, 1000, 200)]
            print(f"legacy {name:8s} S0 death per 200-ep window {np.round(dead,3)}  mean len {np.mean(w['len']):.1f}  rho@100s {np.round(w['rho'],2)}")
    else:
        for scen, eps in (("S0", 1000), ("S1", 600)):
            w, st, ag = run("stdyna", scen, eps, 300)
            print(f"legacy ST-Dyna {scen} {eps} ep: alerts {len(st['alerts'])}: {st['alerts'][:6]}")
            print(f"   surprise events {st['score_events']}, with z>0: {st['nonzero_score']}; max per-key (fast-slow) seen {st['maxdiff']:.3f} (theta 0.5)")
            print(f"   forget calls {st['forget_calls']}, model entries removed {st['forget_removed']}")
            print(f"   final |local_region| {len(ag.local_region)}, alert now {ag.alert}; model size at ep 100/300/end: "
                  f"{st['model_size'][99]}/{st['model_size'][299]}/{st['model_size'][-1]}; region size at ep 100/300/end "
                  f"{st['region'][99]}/{st['region'][299]}/{st['region'][-1]}")
            print(f"   death rate last 200 ep {np.mean(w['dead'][-200:]):.3f}; exact rho every 100 ep {np.round(w['rho'], 2)}")
