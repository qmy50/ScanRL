"""V2 per-plate crossing state. Distances are in each plate's own frame."""
import torch


class Crossing:
    def __init__(self, active):
        self.approached = torch.zeros_like(active)
        self.traversing = torch.zeros_like(active)
        self.previous = torch.zeros_like(active, dtype=torch.float)
        self.furthest = torch.zeros_like(self.previous)

    def reset(self, ids, initial_x):
        self.approached[ids] = False
        self.traversing[ids] = False
        self.previous[ids] = initial_x
        self.furthest[ids] = initial_x

    def step(self, x, y, half, half_width, active, clearance, entered, passed, failed,
             projected_command, dt):
        lane = y.abs() < half_width
        near = active & (x >= -half - 1.1) & (x <= half + .4)
        restricted = (near & (y.abs() < half_width + .18) & (clearance < .44)).any(1)
        pending = active & ~passed
        self.approached |= near & lane & pending
        # Crossing the front edge arms this plate. A lateral escape or backing out
        # cancels the attempt. The historical entered mask survives for diagnostics.
        crossing_front = (self.previous < -half) & (x >= -half)
        self.traversing |= pending & crossing_front & lane
        self.traversing &= lane & (x >= -half) & pending
        entered |= self.traversing
        event = self.traversing & (x > half + .35) & ~failed[:, None]
        passed |= event
        # Only reward new ground, at most the commanded distance, with no
        # accumulation from overlapping approach zones or repeated oscillation.
        dx = (x - self.furthest).clamp_min(0.)
        allowed = torch.minimum(projected_command.clamp(0., 1.2), dx / dt)
        progress = (allowed * pending * near * lane * (clearance < .44)).amax(1)
        self.furthest.copy_(torch.maximum(self.furthest, x))
        self.previous.copy_(x)
        return restricted, event, progress * ~failed
