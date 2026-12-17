# MAESTRO

**MAESTRO** (Multi-Agent Enhanced Safety-Constrained Traffic Optimization) is a multi-agent reinforcement learning framework for the cooperative control of connected and automated vehicles (CAVs) and traffic signals in mixed traffic.

## Method

Every CAV and every traffic signal is an independent agent. On each decision step (2 s) each CAV chooses its own continuous acceleration and each signal chooses a discrete phase action (keep / switch / extend) from a local observation. The CAV actor is a shared Gaussian policy with a role embedding (near / far from the stop line); the signal actor is a shared categorical policy over a directional observation that separates the loads of the two phase groups. The actors are trained under centralized training with decentralized execution (CTDE): a centralized entity-attention critic aggregates the observations of all CAVs and signals (used in training only) and provides the shared advantage for the clipped PPO update (MAPPO).

Every CAV command passes through a closed-form **safe action truncation**: the raw acceleration is clipped to the largest value from which the vehicle can still stop behind its leader and behind a red or yellow stop line, assuming worst-case braking at the vehicle limit (4.5 m/s^2) after one decision interval. Safety is therefore a property of the executed action rather than a reward term. See the accompanying paper for the full formulation and further evaluation.

## Scenario

This repository implements MAESTRO on the 1x2 corridor (two signalized intersections, six routes, random demand of 1500 vehicles over 1800 s at 60% CAV penetration). A trained policy for this scenario is included.

## Project structure

```
MAESTRO/
├── main.py                      entry point (evaluate a saved policy or train one)
├── requirements.txt
├── checkpoints/
│   └── maestro_1x2.pt           trained CAV and signal actor weights (1x2 corridor)
├── net/1x2/
│   ├── 1x2.net.xml              SUMO network with two two-phase traffic lights
│   ├── 1x2.rou.xml              vehicle types and the six route definitions
│   └── 1x2.sumocfg              SUMO configuration
└── maestro/
    ├── env.py                   SUMO environment: observations, signal and CAV actions, reward, demand
    ├── safety.py                worst-case braking bound (safe action truncation)
    ├── models.py                CAV actor, signal actor, entity-attention critic, role manager
    ├── trainer.py               CTDE-MAPPO learner (rollout, GAE, PPO updates, evaluation)
    └── metrics.py               traffic indicators (TTC, DRAC, hard braking, stops, CO2, flow)
```

## Requirements

- Python 3.9+
- [Eclipse SUMO](https://eclipse.dev/sumo/) 1.21.0 (the `sumo` binary must be on `PATH` and `SUMO_HOME` must point to the SUMO installation directory that contains its `tools/` folder)
- Python packages listed in `requirements.txt` (`torch`, `numpy`)

## Installation

```bash
pip install -r requirements.txt
```

Set `SUMO_HOME` if it is not already set, for example:

```bash
# Linux / macOS
export SUMO_HOME=/path/to/sumo
# Windows (PowerShell)
$env:SUMO_HOME = "C:\path\to\sumo"
```

## Running

Evaluate the trained policy on the 1x2 corridor:

```bash
python main.py --mode eval
```

Train a new policy from scratch (for example 5 episodes):

```bash
python main.py --mode train --episodes 5 --out outputs/train
```

Optional arguments: `--seed`, `--vehicles`, `--horizon`, `--penetration`, `--max-steps`, `--checkpoint`, `--action-repeat`, `--device`.

## Expected output

Evaluation prints one summary line and writes `outputs/eval/result.json`:

```
speed=6.600 m/s  halting=9.80  stops/veh=0.98  CO2=446.1 g/km  flow=2755 veh/h  collisions=0  arrived=1500
```

The values are for the default evaluation (`--seed 42`, 1500 vehicles over 1800 s at 60% CAV penetration, deterministic policy). Training prints progress every 5 episodes and saves `history.json` and checkpoints under the output directory.

## Notes

- The repository implements the shared actors, the centralized attention critic, the MAPPO training loop and the safe action truncation of MAESTRO on the 1x2 corridor.
- The included checkpoint `checkpoints/maestro_1x2.pt` contains only the actor weights; the critic is needed for training only.
- SUMO is distributed under the Eclipse Public License 2.0 (https://eclipse.dev/sumo/).
