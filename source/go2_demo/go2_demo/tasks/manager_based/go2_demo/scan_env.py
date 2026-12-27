"""Visual Go2 PPO task. Only the critic has access to obstacle geometry."""
import torch

import isaaclab.sim as sim
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import CommandTerm, CommandTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.utils import configclass

from . import mdp
from .go2_demo_velocity import (
    GO2RobotDemoEnv, CrawlNoWallSceneCfg, AERDistillObservationsCfg, EndToEndPrivilegedObservationsCfg,
)
from .mdp import scan_course as course
from .mdp.scan_v2 import Crossing


class HybridScanVelocityCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.next_level = 0
        n = env.num_envs
        def zeros(*shape, dtype=torch.float):
            return torch.zeros(n, *shape, device=self.device, dtype=dtype)

        self.cmd = zeros(3)
        self.kind = zeros(dtype=torch.long)
        self.level = zeros(dtype=torch.long)
        self.legs = zeros(dtype=torch.long)
        self.index = zeros(dtype=torch.long)
        self.rows = torch.arange(n, device=self.device)
        self.points = zeros(course.SLOTS + 1, 2)
        self.center = zeros(course.SLOTS, 2)
        self.axis = zeros(course.SLOTS, 2)
        self.length = zeros(course.SLOTS)
        self.clearance = zeros(course.SLOTS)
        self.active = zeros(course.SLOTS, dtype=torch.bool)
        self.entered = self.active.clone()
        self.passed = self.active.clone()
        self.recovery = zeros(course.SLOTS)
        self.finished = zeros(dtype=torch.bool)
        self.heading_error = zeros()
        self.cross_track = zeros()
        self.speed = zeros()
        self.progress = zeros()
        self.wait = zeros()
        self.goal_hold = zeros()
        self.replanned = zeros(dtype=torch.bool)
        self.pause_at = zeros()
        self.timer = zeros()
        self.elapsed = zeros()
        self.max_speed = torch.tensor(course.MAX_SPEED, device=self.device)
        self.grid = torch.cartesian_prod(torch.linspace(-1., 3., 17, device=self.device),
                                         torch.linspace(-1., 1., 11, device=self.device))
        self.stats = {}
        self.crossing = Crossing(self.active) if env.cfg.crawl_v2 else None
        self.crossing_step = -1
        self.foot_ids = env.scene["contact_forces"].find_bodies(".*_foot")[0]
        self.base_ids = env.scene["contact_forces"].find_bodies("base")[0]

    @property
    def command(self):
        return self.cmd

    def sample_basic(self, ids):
        n = len(ids)
        r = torch.rand(n, 5, device=self.device)
        kind = self.kind[ids]
        level = self.level[ids]
        v = .2 + (self.max_speed[level] - .2) * r[:, 0]
        sign = torch.where(r[:, 1] < .5, -1., 1.)
        turn = (kind == course.TURN) & (r[:, 2] < .85)
        stop = ((kind == course.START) & (r[:, 2] < .5)) | ((kind == course.MIX) & (r[:, 2] < .12))
        mixed = (kind == course.MIX) & (level > 0) & ~stop
        vy = sign * r[:, 3] * torch.where(level == 1, .15, .35) * mixed
        w = sign * r[:, 4] * .6 * mixed
        # Include deployment rate in most turns and a small margin on the remainder.
        w = torch.where(turn, sign * torch.where(r[:, 4] < .75, .6, .3 + .4*r[:, 0]), w)
        vx = torch.minimum(v, (1.2**2 - vy.square()).sqrt()) * ~(turn | stop)
        self.cmd[ids] = torch.stack((vx, vy, w), 1)
        self.timer[ids] = 3. + 5. * torch.rand(n, device=self.device)

    def _resample_command(self, env_ids):
        ids = self.rows[env_ids] if isinstance(env_ids, slice) else env_ids
        n = len(ids)
        level = self.next_level
        layout = course.generate(n, level, self.device)
        self.level[ids] = level
        self.kind[ids] = layout["kind"]
        self.legs[ids] = layout["legs"]
        self.speed[ids] = layout["speed"]
        for buf in (self.index, self.progress, self.elapsed, self.wait, self.goal_hold, self.replanned, self.finished,
                    self.active, self.entered, self.passed, self.recovery):
            buf[ids] = 0
        k = layout["order"].shape[1]
        self.points[ids, 1:k+1] = layout["end"]
        self.center[ids, :k] = layout["centers"]
        self.axis[ids, :k] = course.direction(layout["yaw"])
        self.length[ids, :k] = layout["length"]
        self.clearance[ids, :k] = layout["clear"]
        self.active[ids, :k] = layout["active"]
        self.pause_at[ids] = 100.
        if level == 4:
            # Schedule some stops under the first plate using travelled distance.
            stop = torch.rand(n, device=self.device) < .35
            first = layout["centers"][:, 0].norm(dim=1)
            self.pause_at[ids] = torch.where(stop, first, 100.)
        origins = self._env.scene.env_origins[ids]
        pose = self.robot.data.default_root_state[ids, :7].clone()
        pose[:, :2] = 0.
        pose[:, :3] += origins
        pose[:, 3:7] = 0.
        pose[:, 3] = (layout["spawn_yaw"]*.5).cos()
        pose[:, 6] = (layout["spawn_yaw"]*.5).sin()
        self.robot.write_root_pose_to_sim(pose, env_ids=ids)
        # Unused bank members are parked below the ground.
        for b, sizes in enumerate(course.BANKS):
            for slot in range(len(sizes)):
                loc = torch.zeros(n, 7, device=self.device)
                loc[:, 2], loc[:, 3] = -8., 1.
                if b == max(0, level - 1):
                    j = (layout["order"] == slot).long().argmax(1)
                    idx = (self.rows[:n], j)
                    loc[:, :2] = layout["centers"][idx]
                    z = layout["clear"][idx] + .5 * sizes[slot][1]
                    loc[:, 2] = torch.where(layout["active"][idx], z, -8.)
                    half = layout["yaw"][idx] * .5
                    loc[:, 3], loc[:, 6] = half.cos(), half.sin()
                loc[:, :3] += origins
                self._env.scene[f"plate_{b}_{slot}"].write_root_pose_to_sim(loc, env_ids=ids)
        if self.crossing is not None:
            self.crossing.reset(ids, -(self.center[ids] * self.axis[ids]).sum(-1))
        self.sample_basic(ids)
        self.update_scan(ids, 0.)

    def update_scan(self, ids, dt):
        p = self.robot.data.root_pos_w[ids, :2] - self._env.scene.env_origins[ids, :2]
        yaw = self.robot.data.heading_w[ids]
        leg = self.index[ids]
        start = self.points[ids, leg]
        goal = self.points[ids, leg+1]
        scan = self.kind[ids] >= course.OPEN
        trigger = scan & (leg == 0) & (self.progress[ids] >= self.pause_at[ids]) & ~self.replanned[ids]
        self.wait[ids] = torch.where(trigger, .8, (self.wait[ids]-dt).clamp_min(0.))
        self.replanned[ids] |= trigger
        # Restart the timed reference from the measured position like a new path.
        start = torch.where(trigger[:, None], p, start)
        self.points[ids, leg] = start
        self.progress[ids] = torch.where(trigger, 0., self.progress[ids])
        pause = self.wait[ids] > 0
        cmd, progress, reached, error = course.scan_velocity(
            p, yaw, start, goal, self.speed[ids], self.progress[ids], dt, pause)
        self.heading_error[ids] = error.abs()
        rel, segment = p - start, goal - start
        self.cross_track[ids] = (rel[:, 0]*segment[:, 1] - rel[:, 1]*segment[:, 0]).abs() / segment.norm(dim=1).clamp_min(.01)
        reached &= scan & ~self.finished[ids]
        self.finished[ids] |= reached & (leg+1 == self.legs[ids])
        self.progress[ids] = torch.where(reached, 0., progress)
        self.index[ids] += (reached & ~self.finished[ids]).long()
        self.goal_hold[ids] += self.finished[ids].float() * dt
        cmd[self.finished[ids]] = 0.
        self.cmd[ids] = torch.where(scan[:, None], cmd, self.cmd[ids])

    def _update_command(self):
        dt = self._env.step_dt
        self.elapsed += dt
        self.timer -= dt
        ids = ((self.kind < course.OPEN) & (self.timer <= 0)).nonzero().flatten()
        if len(ids):
            self.sample_basic(ids)
        self.update_scan(self.rows, dt)
        # Keep straight-line crawl rehearsal on its lane, with the DAgger yaw hold.
        lane = (self.kind == course.SINGLE) | (self.kind == course.DOUBLE)
        self.cmd[:, 2] = torch.where(lane, (-self.robot.data.heading_w).clamp(-.5, .5), self.cmd[:, 2])

    def local_geometry(self):
        pos = self.robot.data.root_pos_w[:, :2] - self._env.scene.env_origins[:, :2]
        delta = pos[:, None] - self.center
        x = (self.axis * delta).sum(-1)
        y = self.axis[..., 0]*delta[..., 1] - self.axis[..., 1]*delta[..., 0]
        return x, y

    def privileged(self):
        x, y = self.local_geometry()
        forward = course.direction(self.robot.data.heading_w)[:, None]
        c = (self.axis * forward).sum(-1, keepdim=True)
        s = (self.axis[..., 0]*forward[..., 1] - self.axis[..., 1]*forward[..., 0])[..., None]
        gx, gy = self.grid.unbind(1)
        inside = ((x[..., None]+c*gx-s*gy).abs() <= self.length[..., None]/2) & (
            (y[..., None]+s*gx+c*gy).abs() <= course.WIDTH/2) & self.active[..., None]
        clearance = torch.where(inside, self.clearance[..., None], 1.).amin(1)
        forces = self._env.scene["contact_forces"].data.net_forces_w
        contact = (forces[:, self.foot_ids + self.base_ids].norm(dim=-1) > 1.).float()
        return torch.cat((clearance, contact), 1)

    def add(self, name, values, mask):
        # Aggregate event counts instead of averaging per-iteration percentages.
        mask = mask & (self.level == self.next_level).view(-1, *([1] * (mask.ndim-1)))
        item = torch.stack(((values.float()*mask).sum(), mask.sum().float()))
        self.stats[name] = self.stats.get(name, 0.) + item

    def update_crossing(self):
        # RewardManager runs before automatic resets and before _update_metrics.
        # Compute once, regardless of the order in which reward terms are called.
        env = self._env
        if self.crossing_step == env.common_step_counter:
            return
        self.crossing_step = env.common_step_counter
        x, y = self.local_geometry()
        forward = course.direction(self.robot.data.heading_w)
        left = torch.stack((-forward[:, 1], forward[:, 0]), dim=1)
        velocity = self.cmd[:, :1] * forward + self.cmd[:, 1:2] * left
        requested = (velocity[:, None] * self.axis).sum(-1)
        self.restricted, self.event, self.progress_rate = self.crossing.step(
            x, y, self.length / 2, course.WIDTH / 2, self.active, self.clearance,
            self.entered, self.passed, env.reset_terminated, requested, env.step_dt)
        self.record_outcomes(self.event)
        self.recovery.masked_fill_(self.event, 1.5)

    def record_outcomes(self, resolved):
        # Resolve each target once: at clearance or as a miss on episode end.
        scan = (self.kind >= course.OPEN)[:, None]
        self.add("pass", self.passed, resolved)
        self.add("basic_pass", self.passed, resolved & ~scan)
        self.add("scan_pass", self.passed, resolved & scan)
        self.add("approach_rate", self.crossing.approached, resolved)
        self.add("enter_rate", self.entered, resolved)
        self.add("pass_given_enter", self.passed, resolved & self.entered)

    def finish(self, ids, terminated):
        done = torch.zeros_like(self.finished)
        done[ids] = True
        valid = done & (self.elapsed > 0)
        self.add("failure", terminated, valid)
        self.add("path", self.finished, valid & (self.kind >= course.OPEN))
        missed = valid[:, None] & self.active & ~self.passed
        if self.crossing is None:
            self.add("pass", self.passed, missed)
            return
        self.record_outcomes(missed)
        failures = valid & terminated
        for name in ("base_contact", "bad_orientation", "base_height_below_min"):
            self.add("failure/" + name, self._env.termination_manager.get_term(name), failures)
        x, y = self.local_geometry()
        under = (self.active & (x.abs() <= self.length/2) & (y.abs() < course.WIDTH/2)).any(1)
        has_plate = self.active.any(1)
        # Unlike failure/open (share of all failures), these divide by ended
        # episodes of the same type, including successful timeouts.
        self.add("failure_rate/no_plate", terminated, valid & ~has_plate)
        self.add("failure_rate/plate", terminated, valid & has_plate)
        tilted = self._env.termination_manager.get_term("bad_orientation")
        for mode, name in enumerate(("mix", "turn", "start", "single", "double",
                                     "scan_open", "scan_one", "scan_line", "scan_bends")):
            group = valid & (self.kind == mode)
            self.add("failure_rate/" + name, terminated, group)
            self.add("tilt_rate/" + name, tilted, group)
        cleared = (self.passed | ~self.active).all(1)
        for name, flag in (("under_plate", under), ("before_plate", ~under & has_plate & ~cleared),
                           ("after_plate", ~under & has_plate & cleared), ("open", ~has_plate)):
            self.add("failure/" + name, flag, failures)

    def _update_metrics(self):
        valid = self.elapsed > 0
        data = self.robot.data
        speed = data.root_lin_vel_b[:, :2]
        turn = (self.cmd[:, :2].norm(dim=1) < .05) & (self.cmd[:, 2].abs() > .2)
        scan = self.kind >= course.OPEN
        moving = valid & scan & ~self.finished & ~turn
        self.add("scan_heading_rad", self.heading_error, moving)
        self.add("scan_cross_track_m", self.cross_track, moving)
        for label, mask in (("basic", ~scan), ("scan", scan)):
            self.add(label+"_yaw", (self.cmd[:, 2]-data.root_ang_vel_b[:, 2]).abs(), valid & turn & mask)
            self.add(label+"_drift", speed.norm(dim=1), valid & turn & mask)
            self.add(label+"_vel", (self.cmd[:, :2]-speed).norm(dim=1), valid & ~turn & mask)
        x, y = self.local_geometry()
        half = self.length / 2
        in_lane = y.abs() < course.WIDTH / 2
        if self.crossing is None:
            self.entered |= self.active & in_lane & (x <= 0.) & (x >= -half)
            just_passed = self.entered & in_lane & (x > half + .35) & ~self.passed
            self.passed |= just_passed
            self.add("pass", self.passed, just_passed)
            self.recovery.masked_fill_(just_passed, 1.5)
        # Do not ask for a rise when another plate is close or when stopped under it.
        near = (self.active & in_lane & (x > -half-1.1) & (x < half+.35)).any(1)
        self.recovery.masked_fill_(near[:, None], 0.)
        due = (self.recovery > 0) & (self.recovery <= self._env.step_dt)
        self.add("rise", data.root_pos_w[:, 2:3] > .32, due)
        self.recovery.sub_(self._env.step_dt).clamp_min_(0.)


@configclass
class HybridCfg(CommandTermCfg):
    class_type = HybridScanVelocityCommand


@configclass
class Commands:
    base_velocity = HybridCfg(resampling_time_range=(10000., 10000.), debug_vis=False)


def privileged(env):
    return env.command_manager.get_term("base_velocity").privileged()


@configclass
class Critic(EndToEndPrivilegedObservationsCfg.StudentCfg):
    geometry = ObservationTermCfg(func=privileged)

    def __post_init__(self):
        super().__post_init__()
        self.enable_corruption = False


@configclass
class Observations:
    student = EndToEndPrivilegedObservationsCfg.StudentCfg()
    depth = AERDistillObservationsCfg.DepthCfg()
    critic = Critic()


def goal_hold_complete(env):
    # Limit stationary tail after goal arrival so short paths still get enough practice.
    return env.command_manager.get_term("base_velocity").goal_hold >= 1.5


def free_height(env):
    command = env.command_manager.get_term("base_velocity")
    command.update_crossing()
    return mdp.track_base_height_target_exp(env, target=.35, std=.1) * ~command.restricted


def crawl_bonus(env):
    command = env.command_manager.get_term("base_velocity")
    command.update_crossing()
    return command.event.sum(1).float()


def crawl_progress(env):
    command = env.command_manager.get_term("base_velocity")
    command.update_crossing()
    return command.progress_rate


def drift(env):
    cmd = env.command_manager.get_command("base_velocity")
    turning = (cmd[:, :2].norm(dim=1) < .05) & (cmd[:, 2].abs() > .2)
    return env.scene["robot"].data.root_lin_vel_b[:, :2].square().sum(1) * turning


def stand(env):
    stopped = env.command_manager.get_command("base_velocity").norm(dim=1) < .05
    data = env.scene["robot"].data
    return (data.joint_pos - data.default_joint_pos).abs().mean(1) * stopped


def turn_tracking(env):
    cmd = env.command_manager.get_command("base_velocity")
    turn = (cmd[:, :2].norm(dim=1) < .05) & (cmd[:, 2].abs() > .2)
    return torch.exp(-((cmd[:, 2] - env.scene["robot"].data.root_ang_vel_b[:, 2])/.3).square()) * turn


@configclass
class ScanEnvCfg(GO2RobotDemoEnv):
    crawl_v2: bool = False

    def enable_v2(self):
        self.crawl_v2 = True
        self.rewards.track_base_height = RewardTermCfg(func=free_height, weight=.3)
        self.rewards.crawl_bonus = RewardTermCfg(func=crawl_bonus, weight=.8/(self.decimation*self.sim.dt))
        self.rewards.crawl_progress = RewardTermCfg(func=crawl_progress, weight=.2)

    scene: CrawlNoWallSceneCfg = CrawlNoWallSceneCfg(num_envs=128, env_spacing=64.)
    observations: Observations = Observations()
    commands: Commands = Commands()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 40.
        self.terminations.goal_hold = TerminationTermCfg(func=goal_hold_complete, time_out=True)
        self.scene.crawl_plate = None
        self.scene.height_scanner = None
        self.scene.contact_forces.debug_vis = False
        self.scene.replicate_physics = True
        for bank, sizes in enumerate(course.BANKS):
            for slot, (length, thickness) in enumerate(sizes):
                plate = RigidObjectCfg(
                    prim_path=f"{{ENV_REGEX_NS}}/Plate_{bank}_{slot}",
                    spawn=sim.CuboidCfg(
                        size=(length, course.WIDTH, thickness),
                        rigid_props=sim.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                        collision_props=sim.CollisionPropertiesCfg(),
                        visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.2,.2,.8))),
                    init_state=RigidObjectCfg.InitialStateCfg(pos=(0., 0., -8.)))
                setattr(self.scene, f"plate_{bank}_{slot}", plate)
        r = self.rewards
        r.track_lin_vel_xy.weight = 2.
        r.track_ang_vel_z.weight = 1.5
        r.track_base_height = RewardTermCfg(func=mdp.track_base_height_target_exp, weight=.3,
                                             params={"target": .35, "std": .1})
        r.energy_new_actual.weight = .3
        r.base_linear_velocity.weight = -.5
        r.base_angular_velocity.weight = -.05
        r.turn_drift = RewardTermCfg(func=drift, weight=-2.)
        r.turn_tracking = RewardTermCfg(func=turn_tracking, weight=.5)
        r.stand = RewardTermCfg(func=stand, weight=-.5)
        r.failure = RewardTermCfg(func=mdp.is_terminated, weight=-10.)


class ScanEnv(ManagerBasedRLEnv):
    """Cache pre-reset critic state for GAE time-limit bootstrapping."""
    def _reset_idx(self, env_ids):
        if hasattr(self, "terminal_critic") and hasattr(self, "reset_terminated"):
            self.command_manager.get_term("base_velocity").finish(env_ids, self.reset_terminated)
            self.terminal_critic[env_ids] = self.observation_manager.compute_group("critic")[env_ids]
        super()._reset_idx(env_ids)
