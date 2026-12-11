#!/usr/bin/env python
"""E1: exploration vs exploitation on the 10-armed testbed (CO3, CO5).

Studies (Sutton & Barto, Reinforcement Learning: An Introduction, 2nd ed., Ch. 2):

  S-a  Fig 2.2 analogue: sample-average epsilon-greedy, eps in {0, 0.01, 0.1}
  S-b  Fig 2.3 analogue: optimistic initial values vs realistic tracking
  S-c  Fig 2.4 analogue: UCB(c=2) vs epsilon-greedy (eps=0.1)
  S-d  Fig 2.5 analogue: gradient bandit, with/without baseline, q* shifted +4
  S-e  Fig 2.5 analogue for a random walk (Ex. 2.5): non-stationary q*
  S-f  long stationary run: does eps=0.01 overtake eps=0.1, and when?
  S-g  Fig 2.6 analogue: average reward vs parameter on a log2 axis

Everything numeric comes from ``configs/default.yaml``. Runs are cached under
``results/raw/e1/`` so a rerun skips finished work; ``--force`` recomputes.

Usage
-----
    python experiments/e1_bandits.py            # full protocol (a minute or two)
    python experiments/e1_bandits.py --quick    # 200 runs / 300 steps, seconds
    python experiments/e1_bandits.py --force    # ignore the cache
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

# Make "python experiments/e1_bandits.py" work from any directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")  # headless: figures are written to disk, never shown
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rlbot.bandits.agents import BanditAgent, EpsilonGreedy, GradientBandit, UCB
from rlbot.bandits.runner import BanditResult, load_or_run
from rlbot.bandits.testbed import BanditTestbed
from rlbot.config import Config, load_config
from rlbot.paths import FIGURES_DIR, RAW_DIR, TABLES_DIR, ensure_dirs
from rlbot.stats.bootstrap import bootstrap_ci

E1_RAW = RAW_DIR / "e1"
SUMMARY_CSV = TABLES_DIR / "e1_summary.csv"
PARAM_CSV = TABLES_DIR / "e1_parameter_study.csv"
GATES_CSV = TABLES_DIR / "e1_gates.csv"

# A --quick run is for debugging: its figures and tables carry a _quick suffix so
# they can never overwrite the reported (full-protocol) artefacts.
def _suffix(quick: bool) -> str:
    return "_quick" if quick else ""

# ---------------------------------------------------------------------------
# Method and study descriptions
# ---------------------------------------------------------------------------
AgentBuilder = Callable[[Config, int, int], BanditAgent]
TestbedBuilder = Callable[[Config, int, int, np.random.Generator], BanditTestbed]


@dataclass(frozen=True)
class Method:
    """One curve: how to build its agent and the shared study testbed."""

    label: str
    build_agent: AgentBuilder
    build_testbed: TestbedBuilder
    eps: float | None = None  # for the eps-greedy analytic bound (None: not applicable)


@dataclass(frozen=True)
class Study:
    """One figure: a shared testbed plus the methods compared on it."""

    key: str
    title: str
    steps: int
    methods: tuple[Method, ...]
    panels: tuple[str, ...] = ("reward",)
    nonstationary: bool = False
    q_mean_shift: float = 0.0
    window: int = 10


def _testbed_builder(
    cfg: Config,
    runs: int,
    k: int,
    *,
    nonstationary: bool = False,
    q_mean_shift: float = 0.0,
) -> TestbedBuilder:
    """One testbed factory: identical for every method inside a study."""

    def build(rng: np.random.Generator) -> BanditTestbed:
        return BanditTestbed(
            k,
            runs,
            rng,
            nonstationary=nonstationary,
            walk_sd=float(cfg.bandits.random_walk_sigma),
            q_star_sd=float(cfg.bandits.q_star_sd),
            reward_sd=float(cfg.bandits.reward_sd),
            q_star_mean=float(cfg.bandits.q_star_mean) + float(q_mean_shift),
        )

    return build


def _eps_builder(cfg: Config, k: int, runs: int, *, eps: float, q0: float, alpha: float | None) -> AgentBuilder:
    label = f"eps={eps:g}"

    def build() -> BanditAgent:
        agent = EpsilonGreedy(k, runs, eps=eps, q0=q0, alpha=alpha)
        agent.name = label
        return agent

    return build


def _ucb_builder(cfg: Config, k: int, runs: int, *, c: float) -> AgentBuilder:
    label = f"UCB c={c:g}"

    def build() -> BanditAgent:
        agent = UCB(k, runs, c=c)
        agent.name = label
        return agent

    return build


def _gradient_builder(
    cfg: Config, k: int, runs: int, *, alpha: float, baseline: bool
) -> AgentBuilder:
    label = f"gradient alpha={alpha:g}" + (", with baseline" if baseline else ", no baseline")

    def build() -> BanditAgent:
        agent = GradientBandit(k, runs, alpha=alpha, baseline=baseline)
        agent.name = label
        return agent

    return build


def _eps_method(cfg: Config, k: int, runs: int, eps: float, *, q0: float = 0.0,
                alpha: float | None = None, testbed: TestbedBuilder | None = None) -> Method:
    builder = testbed or _testbed_builder(cfg, runs, k)
    label = f"eps={eps:g} (sample avg)" if alpha is None else f"eps={eps:g}, alpha={alpha:g}"
    return Method(label=label, build_agent=_eps_builder(cfg, k, runs, eps=eps, q0=q0, alpha=alpha),
                  build_testbed=builder, eps=eps)


def _ucb_method(cfg: Config, k: int, runs: int, c: float, *, testbed: TestbedBuilder | None = None) -> Method:
    builder = testbed or _testbed_builder(cfg, runs, k)
    return Method(label=f"UCB c={c:g}", build_agent=_ucb_builder(cfg, k, runs, c=c), build_testbed=builder)


def _gradient_method(
    cfg: Config, k: int, runs: int, alpha: float, baseline: bool, *, testbed: TestbedBuilder | None = None
) -> Method:
    builder = testbed or _testbed_builder(cfg, runs, k)
    label = f"gradient alpha={alpha:g}" + (", baseline" if baseline else ", no baseline")
    return Method(label=label,
                  build_agent=_gradient_builder(cfg, k, runs, alpha=alpha, baseline=baseline),
                  build_testbed=builder)


def build_studies(cfg: Config, quick: bool = False) -> list[Study]:
    """All curve studies, with sizes taken from the config (or its quick block)."""
    b = cfg.bandits
    runs = int(b.quick["runs"]) if quick else int(b.runs)
    steps = int(b.quick["steps"]) if quick else int(b.steps)
    ns_steps = int(b.quick["ns_steps"]) if quick else int(b.ns_steps)
    long_steps = int(b.quick["long_steps"]) if quick else int(b.long_steps)
    k = int(b.k_arms)
    epsilons = [float(e) for e in b.sample_avg_epsilons]

    stationary = _testbed_builder(cfg, runs, k)
    shifted = _testbed_builder(cfg, runs, k, q_mean_shift=float(b.q_mean_shift))
    drifting = _testbed_builder(cfg, runs, k, nonstationary=True)

    studies: list[Study] = []
    studies.append(
        Study(
            key="S-a",
            title="S-a  sample-average epsilon-greedy (Fig 2.2 analogue)",
            steps=steps,
            methods=tuple(_eps_method(cfg, k, runs, e, testbed=stationary) for e in epsilons),
            panels=("reward", "optimal"),
        )
    )
    studies.append(
        Study(
            key="S-b",
            title="S-b  optimistic initial values vs realistic tracking (Fig 2.3 analogue)",
            steps=steps,
            methods=(
                _eps_method(cfg, k, runs, 0.0, q0=float(b.optimistic_q0),
                            alpha=float(b.constant_alpha), testbed=stationary),
                _eps_method(cfg, k, runs, 0.1, q0=float(b.realistic_q0),
                            alpha=float(b.constant_alpha), testbed=stationary),
            ),
            panels=("optimal",),
        )
    )
    studies.append(
        Study(
            key="S-c",
            title="S-c  UCB(c=2) vs epsilon-greedy (Fig 2.4 analogue)",
            steps=steps,
            methods=(
                _ucb_method(cfg, k, runs, float(b.ucb_c), testbed=stationary),
                _eps_method(cfg, k, runs, 0.1, testbed=stationary),
            ),
            panels=("reward",),
        )
    )
    studies.append(
        Study(
            key="S-d",
            title="S-d  gradient bandit, with/without baseline, q* shifted +4 (Fig 2.5 analogue)",
            steps=steps,
            methods=tuple(
                _gradient_method(cfg, k, runs, float(a), baseline, testbed=shifted)
                for a in b.gradient_alphas
                for baseline in (True, False)
            ),
            panels=("reward",),
            q_mean_shift=float(b.q_mean_shift),
        )
    )
    studies.append(
        Study(
            key="S-e",
            title="S-e  non-stationary random walk (Ex. 2.5 analogue)",
            steps=ns_steps,
            methods=(
                _eps_method(cfg, k, runs, 0.1, testbed=drifting),
                _eps_method(cfg, k, runs, 0.1, alpha=float(b.constant_alpha), testbed=drifting),
                _ucb_method(cfg, k, runs, float(b.ucb_c), testbed=drifting),
                _eps_method(cfg, k, runs, 0.0, q0=float(b.optimistic_q0),
                            alpha=float(b.constant_alpha), testbed=drifting),
            ),
            panels=("reward", "optimal"),
            nonstationary=True,
            window=100,
        )
    )
    studies.append(
        Study(
            key="S-f",
            title="S-f  long stationary run: eps=0.01 vs eps=0.1 (does the slower exploration win?)",
            steps=long_steps,
            methods=(
                _eps_method(cfg, k, runs, 0.01, testbed=stationary),
                _eps_method(cfg, k, runs, 0.1, testbed=stationary),
            ),
            panels=("reward", "moving"),
            window=100,
        )
    )
    return studies


# ---------------------------------------------------------------------------
# Running and plotting
# ---------------------------------------------------------------------------
def run_study(study: Study, index: int, cfg: Config, quick: bool, force: bool) -> list[BanditResult]:
    """Run (or load) every method of one study; returns them in order."""
    runs = int(cfg.bandits.quick["runs"]) if quick else int(cfg.bandits.runs)
    results: list[BanditResult] = []
    for method_index, method in enumerate(study.methods):
        result = load_or_run(
            raw_dir=E1_RAW,
            key=study.key,
            label=method.label,
            agent_factory=method.build_agent,
            testbed_factory=method.build_testbed,
            steps=study.steps,
            runs=runs,
            seed=index,
            method_index=method_index,
            cfg=cfg,
            force=force,
            expected_k=int(cfg.bandits.k_arms),
            extra_meta={"study": study.key, "title": study.title},
        )
        results.append(result)
    return results


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    window = int(min(window, values.size))
    if window <= 1:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def _panel_series(result: BanditResult, panel: str, window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Return (x, y, se, ylabel) for one panel type."""
    if panel == "reward":
        y = _smooth(result.mean_reward(), window)
        se = _smooth(result.se_reward(), window)
        return np.arange(1, y.size + 1), y, se, "average reward per step"
    if panel == "optimal":
        y = 100.0 * _smooth(result.pct_optimal(), window)
        se = 100.0 * _smooth(result.pct_optimal() * (1.0 - result.pct_optimal()), window) / np.sqrt(
            max(result.runs, 1)
        ) * np.sqrt(window)
        return np.arange(1, y.size + 1), y, se, "% optimal action"
    if panel == "moving":
        y = _smooth(result.mean_reward(), window)
        se = _smooth(result.se_reward(), window)
        return np.arange(window, window + y.size), y, se, f"average reward ({window}-step moving average)"
    raise ValueError(f"unknown panel type {panel!r}")


def plot_study(study: Study, results: Sequence[BanditResult], quick: bool) -> pd.DataFrame:
    """Write one figure per study and return its rows of the summary table."""
    panels = study.panels
    figure, axes = plt.subplots(
        len(panels), 1, figsize=(6.4, 2.8 * len(panels)), sharex=True, squeeze=False
    )
    window = 1 if quick else study.window
    for axis, panel in zip(axes[:, 0], panels):
        for result in results:
            x, y, se, ylabel = _panel_series(result, panel, window)
            axis.plot(x, y, linewidth=1.4, label=result.name)
            if quick:
                continue
            axis.fill_between(x, y - 1.96 * se, y + 1.96 * se, alpha=0.2, linewidth=0)
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.3)
        if panel == panels[-1]:
            axis.set_xlabel("steps")
    axes[0, 0].legend(fontsize=7, loc="best")
    figure.suptitle(study.title + (f"   [runs={results[0].runs}, steps={study.steps}]"), fontsize=9)
    figure.tight_layout()
    out = FIGURES_DIR / f"e1_{study.key.lower().replace('-', '_')}{_suffix(quick)}.png"
    figure.savefig(out, dpi=150)
    plt.close(figure)
    print(f"    figure -> {out.relative_to(RAW_DIR.parent.parent)}")
    return pd.DataFrame()


def figure_parameter_study(table: pd.DataFrame, quick: bool) -> None:
    """Fig 2.6 analogue: average reward vs parameter, log2 x-axis."""
    """Fig 2.6 analogue: average reward vs parameter, log2 x-axis."""
    families = list(dict.fromkeys(table["family"]))
    figure, axes = plt.subplots(2, 2, figsize=(8.0, 6.0))
    for axis, family in zip(axes.ravel(), families):
        rows = table[table["family"] == family].sort_values("value")
        x = rows["value"].to_numpy(dtype=float)
        y = rows["mean_reward"].to_numpy(dtype=float)
        lo = rows["mean_reward_lo"].to_numpy(dtype=float)
        hi = rows["mean_reward_hi"].to_numpy(dtype=float)
        axis.plot(x, y, marker="o", linewidth=1.4)
        if not quick:
            axis.fill_between(x, lo, hi, alpha=0.2, linewidth=0)
        axis.set_xscale("log", base=2)
        axis.set_xlabel(f"{family} (log2 scale)")
        axis.set_ylabel("average reward (first 1000 steps)")
        axis.grid(alpha=0.3)
        axis.set_title(family, fontsize=9)
    figure.suptitle("S-g  parameter study (Fig 2.6 analogue)", fontsize=10)
    figure.tight_layout()
    out = FIGURES_DIR / f"e1_s_g_parameter_study{_suffix(quick)}.png"
    figure.savefig(out, dpi=150)
    plt.close(figure)
    print(f"    figure -> {out.relative_to(RAW_DIR.parent.parent)}")


# ---------------------------------------------------------------------------
# Parameter study (S-g)
# ---------------------------------------------------------------------------
def run_parameter_study(cfg: Config, quick: bool, force: bool) -> pd.DataFrame:
    """S-g: mean reward over the first 1000 steps vs one parameter at a time."""
    b = cfg.bandits
    param = b.parameter_study
    runs = int(b.quick["runs"]) if quick else int(b.runs)
    k = int(b.k_arms)
    steps = int(param.steps)
    testbed = _testbed_builder(cfg, runs, k)
    rng = np.random.default_rng(int(cfg.project.base_seed))

    families: list[tuple[str, Sequence[float], Callable[[float], Method]]] = [
        ("epsilon", [float(v) for v in param.epsilons],
         lambda v: _eps_method(cfg, k, runs, v, testbed=testbed)),
        ("gradient alpha", [float(v) for v in param.gradient_alphas],
         lambda v: _gradient_method(cfg, k, runs, v, True, testbed=testbed)),
        ("UCB c", [float(v) for v in param.ucb_c],
         lambda v: _ucb_method(cfg, k, runs, v, testbed=testbed)),
        ("optimistic Q0", [float(v) for v in param.optimistic_q0],
         lambda v: _eps_method(cfg, k, runs, 0.0, q0=v, alpha=float(b.constant_alpha),
                               testbed=testbed)),
    ]

    rows: list[dict[str, float | str]] = []
    index = 100
    for family, values, make_method in families:
        for value in values:
            method = make_method(value)
            result = load_or_run(
                raw_dir=E1_RAW,
                key="S-g",
                label=f"{family}={value:g}",
                agent_factory=method.build_agent,
                testbed_factory=method.build_testbed,
                steps=steps,
                runs=runs,
                seed=index,
                method_index=0,
                cfg=cfg,
                force=force,
                expected_k=k,
                extra_meta={"study": "S-g", "family": family, "value": value},
            )
            ci = bootstrap_ci(
                result.per_run["reward_all"],
                resamples=int(b.summary.bootstrap_resamples),
                level=float(b.summary.ci),
                rng=rng,
            )
            rows.append(
                {
                    "family": family,
                    "value": float(value),
                    "steps": steps,
                    "runs": runs,
                    "mean_reward": ci.mean,
                    "mean_reward_lo": ci.lo,
                    "mean_reward_hi": ci.hi,
                }
            )
            index += 1
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Gates (G1)
# ---------------------------------------------------------------------------
def expected_max_of_k_normals(k: int) -> float:
    """E[max of k i.i.d. N(0,1)] by quadrature (about 1.5388 for k=10)."""
    from scipy.integrate import quad
    from scipy.stats import norm

    value, _err = quad(lambda x: x * k * norm.pdf(x) * norm.cdf(x) ** (k - 1), -12.0, 12.0, limit=200)
    return float(value)


def _se(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    return float(values.std(ddof=1) / np.sqrt(values.size)) if values.size > 1 else 0.0


def check_gates(studies: Sequence[Study], results: dict[str, list[BanditResult]], cfg: Config) -> pd.DataFrame:
    """Analytic bound checks (G1.2) and qualitative checks (G1.3)."""
    k = int(cfg.bandits.k_arms)
    bound_reward = expected_max_of_k_normals(k)
    rows: list[dict[str, object]] = []

    def add(name: str, ok: bool, detail: str, verdict: str | None = None) -> None:
        """Record one gate. ``verdict='REPORT'`` marks an informational row."""
        rows.append(
            {
                "check": name,
                "verdict": verdict or ("PASS" if ok else "FAIL"),
                "pass": bool(ok),
                "detail": detail,
            }
        )

    # Bound 1: no method can beat E[max_a q*] on the stationary testbed.
    for result in results.get("S-a", []):
        mean = float(np.mean(result.per_run["reward_all"]))
        se = _se(result.per_run["reward_all"])
        add(
            f"mean reward <= E[max {k} N(0,1)] + 3SE  [{result.name}]",
            mean <= bound_reward + 3.0 * se,
            f"{mean:.3f} + 3*{se:.3f} = {mean + 3 * se:.3f} vs bound {bound_reward:.4f}",
        )

    # Bound 2: an eps-greedy method cannot be optimal more often than
    # (1 - eps) * 1 + eps * (1/k).
    for study in studies:
        if study.nonstationary or study.key not in ("S-a",):
            continue
        for method, result in zip(study.methods, results.get(study.key, [])):
            if method.eps is None or method.eps == 0.0:
                continue
            limit = 1.0 - method.eps + method.eps / k
            value = float(np.mean(result.per_run["optimal_late"]))
            se = _se(result.per_run["optimal_late"])
            add(
                f"% optimal <= 1-eps+eps/k + 3SE  [{result.name}]",
                value <= limit + 3.0 * se,
                f"{value:.4f} + 3*{se:.4f} = {value + 3 * se:.4f} vs bound {limit:.4f}",
            )

    by_key = {key: {r.name: r for r in value} for key, value in results.items()}

    def find(key: str, needle: str) -> BanditResult | None:
        for name, result in by_key.get(key, {}).items():
            if needle in name:
                return result
        return None

    # Qualitative checks: report the numbers whichever way they go.
    greedy = find("S-a", "eps=0 (sample avg)")
    eps001 = find("S-a", "eps=0.01")
    eps01 = find("S-a", "eps=0.1")
    if greedy is not None and eps01 is not None:
        late = float(np.mean(greedy.per_run["optimal_late"]))
        add(
            "greedy eps=0 stays stuck (book reports about one third optimal)",
            0.20 <= late <= 0.50,
            f"eps=0: {100 * late:.1f}% optimal in the last 100 steps (expected 20-50%); "
            f"eps=0.1: {100 * float(np.mean(eps01.per_run['optimal_late'])):.1f}%",
        )
    if eps001 is not None and eps01 is not None:
        window = min(400, eps001.steps)
        early_slow = float(np.mean(eps001.per_run["reward_early"]))
        early_fast = float(np.mean(eps01.per_run["reward_early"]))
        mid_slow = float(np.mean(eps001.mean_reward()[:window]))
        mid_fast = float(np.mean(eps01.mean_reward()[:window]))
        add(
            "eps=0.1 learns faster than eps=0.01 early on",
            early_fast > early_slow and mid_fast > mid_slow,
            f"first-100 reward: eps=0.01 {early_slow:.3f} vs eps=0.1 {early_fast:.3f}; "
            f"first-{window}: {mid_slow:.3f} vs {mid_fast:.3f}",
        )
    optimistic = find("S-b", "Q0") or find("S-b", "eps=0")
    realistic = find("S-b", "eps=0.1")
    if optimistic is not None:
        # S&B Ex. 2.6 (optimistic initial values, eps=0). With Q0=5 every first
        # pull drops an arm to 4.5 + 0.1*r < 5, so steps 1..k are a forced sweep
        # and the %-optimal is about 1/k = 10%. Step 11 is the first greedy pick
        # after the sweep: it takes the arm with the best first reward, which is a
        # genuinely informative choice, so the curve must SPIKE at step 11 and
        # then oscillate as arms are retried. The Phase 1 gate averaged 20 steps
        # and looked for a minimum at step 30, which hid a one-step spike: the
        # gate was wrong, not the algorithm (ISSUES.md #9).
        curve = optimistic.pct_optimal()
        early = float(np.mean(curve[:10]))          # steps 1..10: the forced sweep
        spike = float(curve[10])                    # step 11: first informed pick
        late = float(np.mean(optimistic.per_run["optimal_late"]))
        realistic_late = float(np.mean(realistic.per_run["optimal_late"])) if realistic else float("nan")
        spike_se = float(np.sqrt(max(spike * (1.0 - spike), 0.0) / optimistic.runs))
        margin = max(5.0 * spike_se, 0.10)
        add(
            "optimistic initial values spike at step 11 after the forced first sweep",
            spike > early + margin and late > early + 0.10,
            f"steps 1-10 mean {100 * early:.2f}% -> step 11 {100 * spike:.2f}% "
            f"(+{100 * (spike - early):.2f} pts, {spike / early:.2f}x; 1 binomial SE = "
            f"{100 * spike_se:.2f}%) -> step 12 {100 * curve[11]:.2f}% -> last 100 steps "
            f"{100 * late:.2f}%",
        )
        add(
            "optimistic initial values end above the realistic eps=0.1 method",
            bool(late > realistic_late),
            f"last 100 steps: optimistic {100 * late:.1f}% vs eps=0.1 {100 * realistic_late:.1f}%",
        )
    ucb = find("S-c", "UCB")
    eps_c = find("S-c", "eps=0.1")
    if ucb is not None and eps_c is not None:
        after = 20
        ucb_after = float(np.mean(ucb.mean_reward()[after:]))
        eps_after = float(np.mean(eps_c.mean_reward()[after:]))
        ucb_before = float(np.mean(ucb.mean_reward()[:after]))
        eps_before = float(np.mean(eps_c.mean_reward()[:after]))
        add(
            "UCB(c=2) beats eps=0.1 after the first ~20 steps",
            ucb_after > eps_after,
            f"steps 21+: UCB {ucb_after:.3f} vs eps=0.1 {eps_after:.3f}; "
            f"steps 1-20: UCB {ucb_before:.3f} vs eps=0.1 {eps_before:.3f}",
        )
    ns_avg = find("S-e", "sample avg")
    ns_const = find("S-e", f"alpha={cfg.bandits.constant_alpha:g}")
    if ns_avg is not None and ns_const is not None:
        tail = max(100, ns_avg.steps // 10)
        avg_tail = float(np.mean(ns_avg.mean_reward()[-tail:]))
        const_tail = float(np.mean(ns_const.mean_reward()[-tail:]))
        add(
            "non-stationary: constant alpha beats sample averaging in the long run",
            const_tail > avg_tail,
            f"last {tail} steps: constant alpha {const_tail:.3f} vs sample avg {avg_tail:.3f}",
        )
    long_slow = find("S-f", "eps=0.01")
    long_fast = find("S-f", "eps=0.1")
    if long_slow is not None and long_fast is not None:
        step = crossover_step(long_slow.moving_average(100), long_fast.moving_average(100))
        add(
            "S-f: eps=0.01 eventually overtakes eps=0.1",
            step is not None,
            (f"crossover at step ~{step}" if step is not None else "no crossover in the observed window"),
        )
    return pd.DataFrame(rows)


def crossover_step(slow: np.ndarray, fast: np.ndarray) -> int | None:
    """First step after which ``slow`` stays above ``fast`` (None if never)."""
    size = min(slow.size, fast.size)
    above = slow[:size] > fast[:size]
    for index in range(size):
        if above[index:].all():
            return int(index + 1)
    return None


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
def summarise(results: dict[str, list[BanditResult]], cfg: Config) -> pd.DataFrame:
    """Per study/method scalars with 95% bootstrap CIs over runs."""
    resamples = int(cfg.bandits.summary.bootstrap_resamples)
    level = float(cfg.bandits.summary.ci)
    rng = np.random.default_rng(int(cfg.project.base_seed))
    rows: list[dict[str, object]] = []
    for study_key, study_results in results.items():
        for result in study_results:
            row: dict[str, object] = {
                "study": study_key,
                "method": result.name,
                "steps": result.steps,
                "runs": result.runs,
            }
            for key in ("reward_early", "reward_late", "reward_all", "optimal_late", "regret_all"):
                ci = bootstrap_ci(result.per_run[key], resamples=resamples, level=level, rng=rng)
                row[f"{key}"] = round(ci.mean, 4)
                row[f"{key}_lo"] = round(ci.lo, 4)
                row[f"{key}_hi"] = round(ci.hi, 4)
            rows.append(row)
    return pd.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="200 runs / 300 steps (seconds)")
    parser.add_argument("--force", action="store_true", help="ignore the results cache")
    parser.add_argument("--skip-parameter-study", action="store_true")
    args = parser.parse_args(argv)

    ensure_dirs()
    E1_RAW.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    studies = build_studies(cfg, quick=args.quick)

    print(f"E1 bandits  quick={args.quick}  config fingerprint={cfg.fingerprint()}")
    all_results: dict[str, list[BanditResult]] = {}
    started = time.perf_counter()
    for index, study in enumerate(studies):
        t0 = time.perf_counter()
        results = run_study(study, index, cfg, args.quick, args.force)
        elapsed = time.perf_counter() - t0
        all_results[study.key] = results
        print(f"  {study.key}: {len(results)} methods x {study.steps} steps x "
              f"{results[0].runs} runs in {elapsed:.1f}s")
        plot_study(study, results, args.quick)

    param_table = pd.DataFrame()
    if not args.skip_parameter_study:
        t0 = time.perf_counter()
        param_table = run_parameter_study(cfg, args.quick, args.force)
        print(f"  S-g: parameter study ({len(param_table)} runs) in {time.perf_counter() - t0:.1f}s")
        out_csv = TABLES_DIR / f"e1_parameter_study{_suffix(args.quick)}.csv"
        param_table.to_csv(out_csv, index=False)
        figure_parameter_study(param_table, args.quick)
        print(f"    table  -> results/tables/{out_csv.name}")

    summary = summarise(all_results, cfg)
    out_summary = TABLES_DIR / f"e1_summary{_suffix(args.quick)}.csv"
    summary.to_csv(out_summary, index=False)
    print(f"    table  -> results/tables/{out_summary.name}")

    columns = ["study", "method", "reward_early", "reward_late", "reward_all", "optimal_late", "regret_all"]
    print("\n=== E1 summary (mean [95% CI] over runs) ===")
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(summary[columns].to_string(index=False))

    gates = check_gates(studies, all_results, cfg)
    print("\n=== G1 gates ===")
    for _, row in gates.iterrows():
        print(f"  [{row['verdict']}] {row['check']}: {row['detail']}")
    failed = int((gates["verdict"] == "FAIL").sum())
    reported = int((gates["verdict"] == "REPORT").sum())
    print(f"\nfailed gates: {failed} / {len(gates)} (informational rows: {reported})")
    gates.to_csv(TABLES_DIR / f"e1_gates{_suffix(args.quick)}.csv", index=False)
    print(f"total wall-clock: {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
