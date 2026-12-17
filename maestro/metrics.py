"""Traffic indicators sampled once per simulated second during an episode."""


def following_metrics(gap, closing_speed):
    """Time-to-collision (s) and deceleration rate to avoid a collision (m/s^2)."""
    if gap <= 0 or closing_speed <= 0:
        return None, 0.0
    return gap / closing_speed, closing_speed ** 2 / (2 * gap)


class TrafficMeter:
    """TTC exposure, DRAC exposure, hard braking, stops, CO2, flow and integrity counters."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.a = dict(vehicle_seconds=0.0, following_seconds=0.0, closing_seconds=0.0, low_ttc_seconds=0.0,
                      high_drac_seconds=0.0, hard_brake_seconds=0.0, overlap_seconds=0.0, stop_events=0,
                      distance_m=0.0, co2_mg=0.0, simulated_seconds=0.0, departed=0, arrived=0,
                      teleports=0, collision_vehicle_steps=0)
        self.prev = {}
        self.seen = set()

    def sample(self):
        import traci
        a = self.a
        dt = traci.simulation.getDeltaT()
        a['simulated_seconds'] += dt
        a['departed'] += traci.simulation.getDepartedNumber()
        a['arrived'] += traci.simulation.getArrivedNumber()
        a['teleports'] += traci.simulation.getStartingTeleportNumber()
        a['collision_vehicle_steps'] += traci.simulation.getCollidingVehiclesNumber()
        ids = set(traci.vehicle.getIDList())
        cur = {}
        for vid in ids:
            speed = traci.vehicle.getSpeed(vid)
            accel = traci.vehicle.getAcceleration(vid)
            dist = traci.vehicle.getDistance(vid)
            co2 = traci.vehicle.getCO2Emission(vid)
            leader = traci.vehicle.getLeader(vid, 100.0)
            stopped, braking = speed < 0.1, accel < -3.0
            old = self.prev.get(vid)
            a['stop_events'] += int(old is not None and not old[0] and stopped)
            if old is not None:
                a['distance_m'] += max(0.0, dist - old[1])
            elif vid not in self.seen:
                a['distance_m'] += max(0.0, dist)
            self.seen.add(vid)
            cur[vid] = (stopped, dist)
            a['vehicle_seconds'] += dt
            a['hard_brake_seconds'] += dt * braking
            a['co2_mg'] += co2 * dt
            if leader and leader[0] in ids:
                gap = leader[1] + traci.vehicle.getMinGap(vid)
                dv = speed - traci.vehicle.getSpeed(leader[0])
                a['following_seconds'] += dt
                ttc, drac = following_metrics(gap, dv)
                if gap <= 0:
                    a['overlap_seconds'] += dt
                elif dv > 0:
                    a['closing_seconds'] += dt
                    a['low_ttc_seconds'] += dt * (ttc < 1.5)
                    a['high_drac_seconds'] += dt * (drac > 3.0)
        self.prev = cur

    def summary(self):
        a = self.a
        div = lambda x, y: (x / y) if y else None
        return dict(
            m_ttc_pct=100 * div(a['low_ttc_seconds'], a['closing_seconds']) if a['closing_seconds'] else None,
            m_drac_pct=100 * div(a['high_drac_seconds'], a['following_seconds']) if a['following_seconds'] else None,
            m_brake_pct=100 * div(a['hard_brake_seconds'], a['vehicle_seconds']) if a['vehicle_seconds'] else None,
            m_stops_per_veh=div(a['stop_events'], a['departed']),
            m_co2_g_per_km=div(a['co2_mg'], a['distance_m']),
            m_flow_veh_h=div(a['arrived'], a['simulated_seconds'] / 3600.0) if a['simulated_seconds'] else None,
            m_arrived=a['arrived'], m_departed=a['departed'], m_teleports=a['teleports'],
            m_collision_vehicle_steps=a['collision_vehicle_steps'], m_overlap_seconds=a['overlap_seconds'],
            m_sim_seconds=a['simulated_seconds'])
