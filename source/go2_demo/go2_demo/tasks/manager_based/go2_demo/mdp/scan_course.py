"""GPU course sampling and the body-frame SCAN controller surrogate. No ROS dependency."""
import math
import torch

# idle/mixed, turn, accelerate/stop, basic single, basic double,
# scan open, scan single, scan straight multi, scan polyline multi
MIX, TURN, START, SINGLE, DOUBLE, OPEN, ONE, LINE, BENDS = range(9)
MIXTURE = (
    (30, 0, 0, 40, 30, 0, 0, 0, 0),
    (10, 30, 10, 20, 0, 10, 20, 0, 0),
    (15, 15, 0, 20, 0, 10, 25, 15, 0),
    (10, 10, 0, 10, 0, 10, 0, 25, 35),
    (0, 8, 5, 7, 0, 10, 10, 20, 40),
)
# Use fixed collision shapes, permuted on reset. Moving kinematic bodies is reliable
# during simulation, unlike scaling USD after PhysX has created the shapes.
BANKS = (
    ((1.2, .20), (1.2, .20)),
    ((1.0, .10), (1.4, .20)),
    ((.8, .06), (1.1, .12), (1.4, .17), (1.8, .20)),
    ((.6, .04), (.9, .10), (1.2, .15), (1.6, .20), (2., .30)),
)
WIDTH = 3.
SLOTS = 5
LEVEL_START = (0, 100, 500, 1200, 2200)
MAX_SPEED = (1., 1., 1., 1.2, 1.2)
ANGLE = (0., 10., 30., 45., 45.)
GAP = ((3., 10.), (3., 10.), (3., 8.), (.5, 8.), (.3, 10.))
CLEARANCE = ((.34, .34), (.34, .34), (.34, .38), (.33, .42), (.32, .50))


def direction(angle):
    return torch.stack((angle.cos(), angle.sin()), -1)


def generate(n, level, device):
    """Each segment has at most one plate. All distances use local ground coordinates."""
    def rand(*shape):
        return torch.rand(n, *shape, device=device)

    weights = torch.tensor(MIXTURE[level], device=device)
    kind = torch.searchsorted(weights.cumsum(0), rand() * 100, right=True)
    scan = kind >= OPEN
    bends = (kind == BENDS) | ((kind == OPEN) & (level >= 3))
    bank = max(0, level - 1)
    sizes = torch.tensor(BANKS[bank], device=device)
    k = len(sizes)
    order = rand(k).argsort(1)
    length, thickness = sizes[order].unbind(-1)
    count = ((kind == SINGLE) | (kind == ONE)).long() + 2 * (kind == DOUBLE)
    count += (kind >= LINE) * torch.randint(2, k + 1, (n,), device=device)
    legs = torch.where((kind == OPEN) & bends, 3, count.clamp_min(1))
    col = torch.arange(k, device=device)[None, :]
    active = col < count[:, None]
    # A path starts along +x. Keep subsequent legs within a forward cone and
    # give bends room for the whole plate and a turning robot on either side.
    angles = (rand(k) * 2 - 1) * math.radians(34) * bends[:, None]
    angles[:, 0] = 0.
    limit = torch.full_like(length, math.radians(ANGLE[level]))
    if level == 4:
        limit = torch.where(rand(k) < .15, math.radians(60), limit)
    limit = torch.minimum(limit, torch.atan((WIDTH - .9) / length))
    # For straight multi-plate courses keep oblique corners separated as well.
    tilt = (rand(k) * 2 - 1) * limit * scan[:, None]
    yaw = angles + tilt
    extent = .5 * (length * tilt.cos() + WIDTH * tilt.sin().abs())
    lo, hi = GAP[level]
    gap = lo + (hi - lo) * rand(k)
    # Bound course duration even with five plates. Short gaps are aligned so
    # the nearest points of the physical rectangles really are close.
    gap = torch.minimum(gap, (13. / (legs.float() - 1).clamp_min(1))[:, None])
    gap = torch.where(bends[:, None], gap.clamp(2.0, 3.0), gap)
    start = 1.6 + 2.4 * rand()
    before = extent + .5 * gap
    before[:, 0] = start + extent[:, 0]
    after = extent + .5 * gap.roll(-1, 1)
    after = torch.where(col == legs[:, None] - 1, extent + 1.8, after)
    unit = direction(angles)
    segments = (before + after).unsqueeze(-1) * unit
    end = segments.cumsum(1)
    centers = end - after.unsqueeze(-1) * unit
    lo, hi = CLEARANCE[level]
    clear = lo + (hi - lo) * rand(k)
    # Include many crawl-required plates even after adding tall, passable ones.
    clear = torch.where(rand(k) < .45, .34, clear)
    spawn_yaw = (rand() * 2 - 1) * (math.pi / 2 if level == 1 else math.pi) * scan
    speed_max = (.99, .8, 1., 1.2, 1.2)[level]
    distance = ((before + after) * (col < legs[:, None])).sum(1)
    speed = torch.maximum(.2 + (speed_max - .2) * rand(), distance / 29.).clamp_max(speed_max)
    return dict(kind=kind, legs=legs, active=active, order=order, end=end, centers=centers,
                yaw=yaw, length=length, thickness=thickness, clear=clear,
                spawn_yaw=spawn_yaw, speed=speed)


def scan_velocity(pos, yaw, start, goal, speed, progress, dt, pause):
    """Piecewise linear analogue of SCAN's timed reference with frozen progress on turns."""
    delta = goal - start
    length = delta.norm(dim=-1).clamp_min(.01)
    unit = delta / length[:, None]
    error = torch.atan2(delta[:, 1], delta[:, 0]) - yaw
    error = torch.atan2(error.sin(), error.cos())
    turn = error.abs() > .8
    progress = torch.minimum(length, progress + speed * dt * ~(turn | pause))
    ref = start + progress[:, None] * unit
    vel = (speed * (progress < length))[:, None] * unit + .8 * (ref - pos)
    vel *= (1.2 / vel.norm(dim=-1, keepdim=True).clamp_min(1.2))
    c, s = yaw.cos(), yaw.sin()
    vx = (c * vel[:, 0] + s * vel[:, 1]).clamp(-1.2, 1.2)
    vy = (-s * vel[:, 0] + c * vel[:, 1]).clamp(-.35, .35)
    cmd = torch.stack((vx * ~turn, vy * ~turn, (1.5 * error).clamp(-.6, .6)), 1)
    reached = (progress >= length) & ((goal - pos).norm(dim=-1) < .15)
    return cmd.masked_fill((pause | reached)[:, None], 0.), progress, reached, error
