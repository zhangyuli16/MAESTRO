"""Safe action truncation: closed-form worst-case braking bound for CAVs.

A commanded acceleration is held for one decision interval (2 s) and the
vehicle then brakes at B = 4.5 m/s^2, while the leader may brake at B from now
on. The largest acceleration that still lets the CAV stop behind the leader
(and behind a red or yellow stop line) is found by bisection on the
simulator's 1 s update. The bounds are applied as a truncation of the raw
actor output before the command reaches the simulator.
"""
import torch

A_MIN = -4.5
A_MAX = 2.6
B = 4.5
DT = 1.0
MARGIN = 0.2


def _stopping_distance(speed, dt=DT):
    """Distance covered while braking at B from `speed` on the 1 s update."""
    n = torch.floor(speed / (B * dt))
    return dt * (n * speed - B * dt * n * (n + 1) / 2)


def _max_acceleration(speed, room, dt=DT, iters=24):
    """Largest acceleration such that the stopped position stays within `room`."""
    lo = torch.full_like(speed, A_MIN)
    hi = torch.full_like(speed, A_MAX)

    def used(a):
        u1 = torch.clamp(speed + a * dt, min=0.0)
        u2 = torch.clamp(speed + 2 * a * dt, min=0.0)
        return u1 * dt + u2 * dt + _stopping_distance(u2, dt)

    feasible = used(lo) <= room
    for _ in range(iters):
        mid = (lo + hi) / 2
        ok = used(mid) <= room
        lo = torch.where(ok, mid, lo)
        hi = torch.where(ok, hi, mid)
    a = torch.where(used(hi) <= room, hi, lo)
    return torch.where(feasible, a, torch.full_like(a, A_MIN)), feasible


def safe_acceleration_bounds(obs_batch, margin=MARGIN):
    """Return [n, 2] (min_acc, max_acc) for the normalized CAV observations.

    Observation columns: [0] speed/13.89, [2] tls_dist/200, [3] gap/100,
    [4] relative speed (ego - leader)/13.89, [6] red-or-yellow indicator.
    """
    speed = obs_batch[:, 0] * 13.89
    gap = obs_batch[:, 3] * 100.0
    rel = obs_batch[:, 4] * 13.89
    tls_dist = obs_batch[:, 2] * 200.0
    red_or_yellow = obs_batch[:, 6] > 0.5
    n = obs_batch.shape[0]
    max_acc = torch.full((n,), A_MAX, device=obs_batch.device)
    min_acc = torch.full((n,), A_MIN, device=obs_batch.device)

    leader_speed = torch.clamp(speed - rel, min=0.0)
    room_follow = torch.clamp(gap - margin, min=0.0) + _stopping_distance(leader_speed)
    a_follow, _ = _max_acceleration(speed, room_follow)
    max_acc = torch.where(gap < 90.0, torch.minimum(max_acc, a_follow), max_acc)

    a_stop, feasible_stop = _max_acceleration(speed, torch.clamp(tls_dist, min=0.0))
    apply_stop = red_or_yellow & feasible_stop & (tls_dist < 150.0)
    max_acc = torch.where(apply_stop, torch.minimum(max_acc, a_stop), max_acc)

    max_acc = torch.maximum(max_acc, min_acc)
    max_acc = torch.where(torch.isnan(max_acc), torch.zeros_like(max_acc), max_acc)
    return torch.stack([min_acc, max_acc], dim=1)
