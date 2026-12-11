"""ST-Dyna: Surprise-Triggered Dyna-Q for a battery-aware delivery robot.

Package layout
--------------
``rlbot.config``   config loading / overrides / validation (single source of truth)
``rlbot.seeding``  reproducible RNG streams (env / agent / model / bandit / eval)
``rlbot.env``      grid geometry, environment, tabular state encoding
``rlbot.physics``  energy + slip formulas and the exact transition model
``rlbot.agents``   tabular agents (MC, TD, n-step, Dyna, ST-Dyna)
``rlbot.bandits``  multi-armed bandit methods
``rlbot.baselines``A*-static, A*-replan, imitation learner (CO1)
``rlbot.metrics``  metrics + normalisation
``rlbot.stats``    bootstrap CIs, Wilcoxon, effect sizes
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
