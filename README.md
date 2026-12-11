# Battery-Aware Delivery Robot

Software warehouse simulator with a nominal planner, tabular Q-learning and Surprise-Triggered Dyna (ST-Dyna). Missions vary pickup, delivery and charging locations. The controller observes simulated position, charge, cargo and nearby blocked cells; no physical robot or real sensors are required.

## Quick start

Use Python 3.11 or later. Open PowerShell in this repository:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe experiments/autonomous_demo.py --seed 104
```

The interactive demo uses a graphical desktop. Video replay uses PyBullet; it visualizes recorded simulator states.

## Classroom parameter demonstration

Edit `configs/default.yaml`, under `rl`, save it, then run the parameter lab. These commands also allow a repeatable comparison without editing the file:

```powershell
.\.venv\Scripts\python.exe experiments/manual_parameter_lab.py --case carrying --gamma 0.99 --label before
.\.venv\Scripts\python.exe experiments/manual_parameter_lab.py --case carrying --gamma 0.999 --label after
```

For the fixed carrying case (seed 104), the baseline previously exhausted its battery after 12 steps. Gamma 0.999 delivered after 29 steps with four charge actions. This is one diagnostic example, not evidence that the setting improves every mission. Each run saves its effective configuration, JSON trace and summary CSV in `outputs/manual_parameter_lab/<label>/`.

Use `--case drain` or `--case blocked` for disruptions; `--stop-unreachable` enables a diagnostic stop when the known map disconnects the destination. The baseline has this option disabled. `configs/classroom_gamma_0.999.yaml` retains the classroom configuration separately.

## Where to find the code

| Folder or file | Purpose |
| --- | --- |
| `rlbot/env/robot_env.py` | Custom simulated warehouse environment |
| `rlbot/agents/tabular.py` | Q-learning, Dyna-Q, Dyna-Q+ and ST-Dyna; other tabular learners |
| `rlbot/mission.py` | Mission controller, sensing, nominal planner and online updates |
| `configs/default.yaml` | Rewards, environment and RL hyperparameters |
| `experiments/manual_parameter_lab.py` | Repeatable failure and parameter demonstrations |
| `experiments/mission_benchmark.py` | Randomized mission evaluation |
| `experiments/final_stage.py` | Historical training/evaluation pipeline |
| `experiments/teaching/` | Capture and explain 20 model backups per real step |
| `tests/` | Environment, model, algorithms and mission checks |
| `docs/` | MDP, experimental protocol and historical evidence notes |

Default training outputs go to `results/`; mission logs go to `outputs/missions/`. Generated outputs are ignored by Git. Reports, slides, videos and large historical training archives are intentionally not part of this code upload. Historical documentation may refer to those separate artifacts. Plot scripts that read saved archives require those archives or regenerated results; cloning this repository does not provide the historical data. Frozen manifests refer to the historical source snapshot, so intentional reruns of `final_stage.py` require `--allow-modified`.

## Verify the core code

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_autonomous_mission.py tests/test_manual_parameter_lab.py tests/test_env.py tests/test_grid.py tests/test_model.py tests/test_dynaplus_stdyna.py
.\.venv\Scripts\python.exe experiments/teaching/capture.py
```

The capture records 10 real transitions and 200 sampled model backups, and checks that tracing leaves actions and Q-values unchanged. Sampling is with replacement: 20 backups do not require 20 distinct remembered transitions.

## Interpretation

ST-Dyna adds a surprise-triggered response to Dyna-Q's real and simulated updates. The nominal planner supplies initial action values; the learning component updates them using experience. Demonstrated failure recovery does not establish that ST-Dyna is universally better than another controller. Keep observed failures and inconclusive comparisons when presenting results.

## Team

- Tallapalli Parameswara Reddy — BL.EN.U4RAE23045
- Chaganti Shanmukh Narayana — BL.EN.U4RAE23051
- Koduru Uday Kiran — BL.EN.U4RAE23053
