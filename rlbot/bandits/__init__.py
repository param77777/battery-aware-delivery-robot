"""Multi-armed bandit methods (Sutton & Barto, Ch. 2) and experiment running.

``testbed``  vectorised stationary / random-walk 10-armed testbed
``agents``   epsilon-greedy, UCB, gradient bandit (all implemented from scratch)
``runner``   accumulators, per-run summaries, npz caching
"""

from rlbot.bandits.agents import BanditAgent, EpsilonGreedy, GradientBandit, UCB
from rlbot.bandits.runner import BanditResult, run_bandit
from rlbot.bandits.testbed import BanditTestbed

__all__ = [
    "BanditAgent",
    "BanditResult",
    "BanditTestbed",
    "EpsilonGreedy",
    "GradientBandit",
    "UCB",
    "run_bandit",
]
