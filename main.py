"""Run MAESTRO on the 1x2 corridor: train a policy from scratch or evaluate a saved checkpoint."""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maestro.env import SumoEnv, prepare_net
from maestro.trainer import Config, Trainer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['train', 'eval'], default='eval')
    p.add_argument('--checkpoint', type=Path, default=ROOT / 'checkpoints' / 'maestro_1x2.pt')
    p.add_argument('--out', type=Path, default=ROOT / 'outputs' / 'eval')
    p.add_argument('--episodes', type=int, default=5, help='training episodes (train mode)')
    p.add_argument('--max-steps', type=int, default=1800)
    p.add_argument('--vehicles', type=int, default=1500)
    p.add_argument('--horizon', type=float, default=1800.0)
    p.add_argument('--penetration', type=int, default=60)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--action-repeat', type=int, default=2)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()

    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sumocfg = prepare_net(out)
    env = SumoEnv(str(sumocfg), penetration=a.penetration, total_vehicles=a.vehicles,
                  horizon=a.horizon, seed=a.seed, enable_tripinfo=True, action_repeat=a.action_repeat)
    trainer = Trainer(env, Config(), device=a.device)

    if a.mode == 'eval':
        trainer.load(a.checkpoint)
        torch.manual_seed(0)
        res = trainer.run_episode(a.seed, a.max_steps, 'deterministic', learn=False)
        (out / 'result.json').write_text(json.dumps(res, indent=1))
        print(f"speed={res['avg_speed']:.3f} m/s  halting={res['avg_halting']:.2f}  "
              f"stops/veh={res['m_stops_per_veh']:.2f}  CO2={res['m_co2_g_per_km']:.1f} g/km  "
              f"flow={res['m_flow_veh_h']:.0f} veh/h  collisions={res['m_collision_vehicle_steps']}  "
              f"arrived={res['m_arrived']}")
    else:
        trainer.train(a.episodes, a.max_steps, out, seed=a.seed, log=lambda s: print(s, flush=True))


if __name__ == '__main__':
    main()
