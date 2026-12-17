"""SUMO environment for the 1x2 corridor with connected automated vehicles (CAVs)
and traffic signals, and helpers for preparing the scenario files."""
import os
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

_sumo_home = os.environ.get('SUMO_HOME')
if _sumo_home:
    _tools = os.path.join(_sumo_home, 'tools')
    if _tools not in sys.path:
        sys.path.append(_tools)

try:
    import traci
except ImportError as exc:
    raise ImportError('traci not found: set SUMO_HOME to your SUMO installation directory') from exc

from .metrics import TrafficMeter


def prepare_net(out_dir):
    """Copy the 1x2 network into the run directory so generated demand never touches the repository files."""
    src = Path(__file__).resolve().parent.parent / 'net' / '1x2'
    dst = Path(out_dir) / 'net' / '1x2'
    dst.mkdir(parents=True, exist_ok=True)
    for name in ('1x2.net.xml', '1x2.rou.xml', '1x2.sumocfg'):
        shutil.copy2(src / name, dst / name)
    return dst / '1x2.sumocfg'


def generate_route_file(sumocfg_path, penetration, total_vehicles, horizon, seed):
    """Seeded random demand: uniform departure times over the horizon, a random route and a random CAV/HV type per vehicle."""
    sumocfg_dir = os.path.dirname(os.path.abspath(sumocfg_path))
    tree = ET.parse(sumocfg_path)
    route_file = next(tree.getroot().iter('route-files')).get('value')
    path = os.path.join(sumocfg_dir, route_file)
    root = ET.parse(path).getroot()
    routes = [(r.get('id'), r.get('edges')) for r in root.findall('route')]
    vtypes = [ET.tostring(v, encoding='unicode').strip() for v in root.findall('vType')]
    rng = random.Random(seed)
    departs = sorted(rng.uniform(0.0, horizon) for _ in range(total_vehicles))
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<routes>'] + ['    ' + v for v in vtypes]
    for rid, edges in routes:
        lines.append(f'    <route id="{rid}" edges="{edges}"/>')
    cav = hv = 0
    pen = penetration / 100.0
    for d in departs:
        rid = rng.choice(routes)[0]
        if rng.random() < pen:
            vtype, vid = 'CAV', f'CAV_{cav}'; cav += 1
        else:
            vtype, vid = 'HV', f'HV_{hv}'; hv += 1
        lines.append(f'    <vehicle id="{vid}" type="{vtype}" route="{rid}" depart="{d:.2f}" '
                     f'departLane="best" departSpeed="max"/>')
    lines.append('</routes>')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    return path


def parse_tripinfo(path):
    """Mean trip duration, mean time loss and number of completed trips from a SUMO tripinfo file."""
    if not os.path.exists(path):
        return {}
    root = ET.parse(path).getroot()
    trips = root.findall('tripinfo')
    durations = [float(t.get('duration', 0.0)) for t in trips]
    time_losses = [float(t.get('timeLoss', 0.0)) for t in trips]
    return {'duration_mean': float(np.mean(durations)) if durations else 0.0,
            'timeLoss_mean': float(np.mean(time_losses)) if time_losses else 0.0,
            'arrived': len(durations)}


class SumoEnv:
    """SUMO simulation environment with CAV and signal observations and action repeat.

    Every decision step covers `action_repeat` simulation seconds. Signal actions are
    applied on the first second; CAV accelerations are executed as exact kinematics
    (the speed is set to v + a*dt at every simulation second of the decision step).
    """

    def __init__(self, sumocfg, penetration=60, total_vehicles=1500, horizon=1800.0, seed=42,
                 enable_tripinfo=False, action_repeat=2, gui=False):
        self.sumocfg = sumocfg
        self.penetration = penetration
        self.total_vehicles = total_vehicles
        self.horizon = horizon
        self.seed = seed
        self.enable_tripinfo = enable_tripinfo
        self.action_repeat = action_repeat
        self.gui = gui
        self._sumocfg_dir = os.path.dirname(os.path.abspath(sumocfg))
        self._tripinfo_path = os.path.join(self._sumocfg_dir, 'tripinfo.xml')
        self._devnull = open(os.devnull, 'w')
        self.meter = TrafficMeter()

        self._tls_ids = []
        self._tls_green_left = {}
        self._tls_pending_green = {}
        self._speedmode_set = set()
        self._commands = {}
        self._lane_ids = []
        self._controlled_lanes = {}
        self._signal_groups = {}
        self._arrived_count = 0
        self._teleport_count = 0
        self._n_junctions = 0

    def reset(self):
        route_path = generate_route_file(self.sumocfg, self.penetration, self.total_vehicles,
                                         self.horizon, seed=self.seed)
        sumo_binary = 'sumo-gui' if self.gui else 'sumo'
        sumo_bin = shutil.which(sumo_binary)
        if sumo_bin is None:
            home = os.environ.get('SUMO_HOME', '')
            for rel in ('bin', os.path.join('..', 'bin')):
                cand = os.path.normpath(os.path.join(home, rel, sumo_binary + ('.exe' if os.name == 'nt' else '')))
                if os.path.isfile(cand):
                    sumo_bin = cand
                    break
        if sumo_bin is None:
            raise FileNotFoundError(f'Could not find {sumo_binary}: add it to PATH or set SUMO_HOME')

        cmd = [sumo_bin, '-c', self.sumocfg, '--step-length', '1.0', '--seed', str(self.seed),
               '--no-warnings', '--no-step-log', '--route-files', route_path]
        if self.enable_tripinfo:
            cmd += ['--tripinfo-output', self._tripinfo_path]
        else:
            cmd += ['--tripinfo-output', os.devnull, '--summary-output', os.devnull]

        if traci.isLoaded():
            traci.close()
        traci.start(cmd, stdout=self._devnull, numRetries=10, verbose=False)

        self._tls_ids = list(traci.trafficlight.getIDList())
        self._n_junctions = len(self._tls_ids)
        self._tls_green_left = {tls: 0 for tls in self._tls_ids}
        self._tls_pending_green = {}
        self._arrived_count = 0
        self._teleport_count = 0
        self._speedmode_set.clear()
        self._commands = {}
        self._lane_ids = list(traci.lane.getIDList())
        self._controlled_lanes = {tls: list(set(traci.trafficlight.getControlledLanes(tls)))
                                  for tls in self._tls_ids}
        self._signal_groups = self._build_signal_groups()
        self.meter.reset()
        return self._get_obs()

    def close(self):
        tripinfo_stats = {}
        try:
            if traci.isLoaded():
                traci.close()
            if self.enable_tripinfo:
                tripinfo_stats = parse_tripinfo(self._tripinfo_path)
        except Exception:
            pass
        return tripinfo_stats

    def _build_signal_groups(self):
        """Incoming lanes served by green phase 0 (group A) and green phase 2 (group B) of each junction."""
        groups = {}
        for tls in self._tls_ids:
            program = traci.trafficlight.getProgram(tls)
            logics = traci.trafficlight.getAllProgramLogics(tls)
            phases = next((lg for lg in logics if lg.programID == program), logics[0]).phases
            links = traci.trafficlight.getControlledLinks(tls)
            state_a, state_b = phases[0].state, phases[2].state
            lanes_a = sorted({l[0][0] for i, l in enumerate(links) if l and state_a[i] in 'Gg'})
            lanes_b = sorted({l[0][0] for i, l in enumerate(links) if l and state_b[i] in 'Gg'})
            groups[tls] = (lanes_a, lanes_b)
        return groups

    def _get_obs(self):
        obs = {'vehicles': {}, 'signals': {}}

        for vid in traci.vehicle.getIDList():
            if not vid.startswith('CAV_'):
                continue
            lane_id = traci.vehicle.getLaneID(vid)
            speed = traci.vehicle.getSpeed(vid)
            pos = traci.vehicle.getLanePosition(vid)
            lane_len = traci.lane.getLength(lane_id)
            dist_stop = max(lane_len - pos, 0.0)
            leader = traci.vehicle.getLeader(vid)
            gap = leader[1] if leader else 100.0
            rel_speed = (speed - traci.vehicle.getSpeed(leader[0])) if leader else 0.0

            tls_dist, tls_state, tls_time_remaining = 100.0, 'g', 30.0
            next_tls = traci.vehicle.getNextTLS(vid)
            if next_tls:
                tls_dist = next_tls[0][2]
                state = next_tls[0][3].lower()
                tls_state = 'r' if 'r' in state else ('y' if 'y' in state else 'g')
                tls_id = next_tls[0][0]
                try:
                    tls_time_remaining = max(0.0, traci.trafficlight.getNextSwitch(tls_id) - traci.simulation.getTime())
                except Exception:
                    tls_time_remaining = 15.0

            obs['vehicles'][vid] = {
                'type': 'CAV', 'speed': speed, 'pos': pos, 'lane_len': lane_len,
                'dist_to_stop': dist_stop, 'gap': gap, 'rel_speed': rel_speed,
                'tls_dist': tls_dist, 'tls_state': tls_state, 'tls_time_remaining': tls_time_remaining,
            }

        for tls in self._tls_ids:
            lanes = self._controlled_lanes.get(tls, [])
            d = {
                'queue': sum(traci.lane.getLastStepHaltingNumber(ln) for ln in lanes),
                'waiting': sum(traci.lane.getWaitingTime(ln) for ln in lanes),
                'phase': traci.trafficlight.getPhase(tls),
                'green_left': self._tls_green_left.get(tls, 0),
            }
            for name, group_lanes in zip(('A', 'B'), self._signal_groups.get(tls, ([], []))):
                halt = sum(traci.lane.getLastStepHaltingNumber(l) for l in group_lanes)
                veh = sum(traci.lane.getLastStepVehicleNumber(l) for l in group_lanes)
                d['halt_' + name] = halt
                d['moving_' + name] = max(0, veh - halt)
                d['wait_' + name] = sum(traci.lane.getWaitingTime(l) for l in group_lanes)
            obs['signals'][tls] = d

        return obs

    def _get_metrics(self):
        total_speed = 0.0
        total_vehicles = 0
        total_waiting = 0.0
        halted = 0
        for ln in self._lane_ids:
            lane_veh_count = traci.lane.getLastStepVehicleNumber(ln)
            if lane_veh_count > 0:
                total_speed += traci.lane.getLastStepMeanSpeed(ln) * lane_veh_count
                total_vehicles += lane_veh_count
                total_waiting += traci.lane.getWaitingTime(ln)
            halted += traci.lane.getLastStepHaltingNumber(ln)
        n_veh = total_vehicles
        return {
            'n_vehicles': n_veh,
            'halted': halted,
            'avg_speed': total_speed / max(1, n_veh),
            'avg_waiting': total_waiting / max(1, n_veh),
            'n_junctions': self._n_junctions,
            'teleport_starting': 0,
            'teleport_total': self._teleport_count,
            'arrived_this_step': 0,
            'arrived_total': self._arrived_count,
        }

    def _apply_signal_action(self, tls, action, n_phases):
        current_phase = traci.trafficlight.getPhase(tls)
        is_green_phase = (current_phase % 2 == 0)
        if action == 1 and self._tls_green_left[tls] <= 0 and is_green_phase:
            # switch: green -> yellow -> next green
            yellow_phase = (current_phase + 1) % n_phases
            traci.trafficlight.setPhase(tls, yellow_phase)
            traci.trafficlight.setPhaseDuration(tls, 3)
            self._tls_pending_green[tls] = (current_phase + 2) % n_phases
            self._tls_green_left[tls] = 3
        elif action == 2 and is_green_phase:
            # extend the current green
            self._tls_green_left[tls] = min(42, self._tls_green_left.get(tls, 0) + self.action_repeat)
            traci.trafficlight.setPhaseDuration(tls, self._tls_green_left[tls])
        elif action == 0 and is_green_phase:
            # keep the current green and lock its phase duration
            remaining = max(1, self._tls_green_left.get(tls, self.action_repeat))
            traci.trafficlight.setPhaseDuration(tls, remaining)
        if tls in self._tls_pending_green and self._tls_green_left[tls] <= 0:
            target_green = self._tls_pending_green.pop(tls)
            traci.trafficlight.setPhase(tls, target_green)
            traci.trafficlight.setPhaseDuration(tls, 8)
            self._tls_green_left[tls] = 8

    def _execute_commands(self):
        dt = traci.simulation.getDeltaT()
        for vid in list(self._commands):
            acc, remaining = self._commands[vid]
            try:
                traci.vehicle.setSpeed(vid, max(0.0, traci.vehicle.getSpeed(vid) + acc * dt))
            except Exception:
                del self._commands[vid]
                continue
            if remaining <= 1:
                del self._commands[vid]
            else:
                self._commands[vid][1] = remaining - 1

    def step(self, signal_actions, vehicle_actions=None):
        arrived_interval = 0
        teleport_interval = 0
        for sub in range(self.action_repeat):
            for tls in self._tls_ids:
                self._tls_green_left[tls] = max(0, self._tls_green_left.get(tls, 0) - 1)

            if sub == 0:
                for tls, action in signal_actions.items():
                    if tls not in self._tls_ids:
                        continue
                    logics = traci.trafficlight.getAllProgramLogics(tls)
                    if not logics:
                        continue
                    self._apply_signal_action(tls, action, len(logics[0].phases))

                if vehicle_actions:
                    veh_set = set(traci.vehicle.getIDList())
                    for vid, acc in vehicle_actions.items():
                        if vid not in veh_set:
                            continue
                        if vid not in self._speedmode_set:
                            traci.vehicle.setSpeedMode(vid, 31)
                            self._speedmode_set.add(vid)
                        self._commands[vid] = [float(acc), int(self.action_repeat)]

            self._execute_commands()
            traci.simulationStep()
            arrived_interval += traci.simulation.getArrivedNumber()
            teleport_interval += traci.simulation.getStartingTeleportNumber()
            self.meter.sample()

        last_obs = self._get_obs()
        last_metrics = self._get_metrics()
        last_metrics['arrived_this_step'] = arrived_interval
        last_metrics['teleport_starting'] = teleport_interval
        self._arrived_count += arrived_interval
        self._teleport_count += teleport_interval
        last_metrics['arrived_total'] = self._arrived_count
        last_metrics['teleport_total'] = self._teleport_count

        n_veh = last_metrics['n_vehicles']
        if n_veh > 0:
            cav_speeds, cav_waitings, cav_count = [], [], 0
            all_speeds, all_waitings, halted = [], [], 0
            for vid in traci.vehicle.getIDList():
                try:
                    vtype = traci.vehicle.getTypeID(vid)
                    speed = traci.vehicle.getSpeed(vid)
                    waiting = traci.vehicle.getAccumulatedWaitingTime(vid)
                    all_speeds.append(speed)
                    all_waitings.append(waiting)
                    if speed < 0.1:
                        halted += 1
                    if vtype == 'CAV':
                        cav_speeds.append(speed)
                        cav_waitings.append(waiting)
                        cav_count += 1
                except Exception:
                    continue

            cav_reward = 0.0
            if cav_count > 0:
                avg_cav_speed = sum(cav_speeds) / cav_count
                avg_cav_waiting = sum(cav_waitings) / cav_count
                cav_reward = 0.1 * avg_cav_speed - 0.02 * avg_cav_waiting

            signal_reward = 0.0
            if len(all_speeds) > 0:
                avg_speed = sum(all_speeds) / len(all_speeds)
                avg_waiting = sum(all_waitings) / len(all_waitings)
                signal_reward = (0.05 * avg_speed * len(all_speeds) - 0.01 * avg_waiting * len(all_waitings)
                                 - 0.1 * halted) / n_veh

            reward = 0.6 * cav_reward + 0.4 * signal_reward
            teleport_count = last_metrics['teleport_starting']
            if teleport_count > 0:
                reward -= 20.0 * teleport_count
            arrived_this_step = last_metrics['arrived_this_step']
            if arrived_this_step > 0:
                reward += 0.2 * arrived_this_step
        else:
            reward = 0.0

        # A momentarily empty network with vehicles still waiting to depart is not the end of the episode.
        if last_metrics.get('n_vehicles', 1) == 0 and traci.simulation.getMinExpectedNumber() > 0:
            last_metrics['n_vehicles'] = 1
        return last_obs, last_metrics, reward
