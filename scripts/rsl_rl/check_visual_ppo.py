"""Offline SCAN sampler, GRU replay and GAE checks. Run with Isaac Sim's python.sh."""
import sys
from pathlib import Path

import torch

TASK = Path(__file__).resolve().parents[2] / "source/go2_demo/go2_demo/tasks/manager_based/go2_demo"
sys.path.insert(0, str(TASK / 'mdp'))
sys.path.insert(0, str(TASK))
import scan_course as course
from scan_v2 import Crossing
from agents.visual_ppo import VisualGRUStudent, gae, replay


def test_sampler():
    for level, weights in enumerate(course.MIXTURE):
        data = course.generate(10000, level, "cpu")
        actual = data["kind"].bincount(minlength=9) / 10000
        torch.testing.assert_close(actual, torch.tensor(weights)/100, atol=.02, rtol=0.)
        end = data["end"]
        segments = torch.diff(end, dim=1, prepend=torch.zeros_like(end[:, :1]))
        heading = torch.atan2(segments[..., 1], segments[..., 0])
        tilt = data["yaw"] - heading
        starts = end - segments
        rel = data["centers"] - starts
        assert ((segments[..., 0] * rel[..., 1] - segments[..., 1] * rel[..., 0]).abs() < .001).all()
        assert (tilt.tan().abs() * data["length"] <= course.WIDTH - .89).all()
        # Separating axis for every pair of active plates (oriented rectangles).
        u = course.direction(data["yaw"])
        v = torch.stack((-u[..., 1], u[..., 0]), -1)
        for i in range(end.shape[1]):
            for j in range(i):
                delta = data["centers"][:, i] - data["centers"][:, j]
                separate = ~data["active"][:, i]
                for axis in (u[:, i], u[:, j], v[:, i], v[:, j]):
                    def span(slot):
                        return ((axis*u[:,slot]).sum(1).abs()*data["length"][:,slot]
                                + (axis*v[:,slot]).sum(1).abs()*course.WIDTH) / 2
                    separate |= (axis*delta).sum(1).abs() > span(i) + span(j)
                assert separate.all(), (level, i, j, (~separate).sum())


def test_controller():
    p = torch.zeros(5, 2)
    yaw = torch.tensor([-2., 1., .75, .1, 0.])
    cmd, progress, _, _ = course.scan_velocity(
        p, yaw, p, p+torch.tensor([2.,0.]), torch.ones(5), torch.zeros(5), .02,
        torch.tensor([False, False, False, False, True]))
    torch.testing.assert_close(cmd[:2], torch.tensor([[0.,0.,.6], [0.,0.,-.6]]))
    torch.testing.assert_close(progress, torch.tensor([0.,0.,.02,.02,0.]))
    assert cmd[2,0] > 0 and cmd[2,1].abs() <= .35 and not cmd[-1].any()


def test_sequence():
    net = VisualGRUStudent()
    p, d = torch.randn(10, 3, 61), torch.rand(10, 3, 1, 48, 64)
    h = torch.randn(1, 3, 256)
    done = torch.rand(10, 3) < .3
    net.hidden = h.clone()
    out = []
    for x, y, mask in zip(p, d, done):
        out.append(net.act_inference(x, y))
        net.reset(mask)
    torch.testing.assert_close(replay(net,p,d,h,done), torch.stack(out), atol=1e-5, rtol=1e-5)
    r = torch.ones(3,1)
    adv = gae(r,torch.tensor([[False],[True],[False]]),r*0,torch.tensor([4.]),1.,1.)
    torch.testing.assert_close(adv,torch.tensor([[2.],[1.],[5.]]))


def test_crossing():
    active = torch.ones(5, 1, dtype=torch.bool)
    entered, passed = ~active, ~active
    half = torch.full((5,1), .6)
    clear = torch.tensor([.34, .34, .34, .34, .5])[:, None]
    tracker = Crossing(active)
    tracker.reset(slice(None), torch.full_like(half, -2.))
    def step(x, lateral=False, failure=False):
        y = torch.zeros_like(half)
        if lateral:
            y[1, 0] = 1.6
        return tracker.step(torch.full_like(half, x), y, half, 1.5, active, clear, entered, passed,
                            torch.tensor([0,0,failure,0,0], dtype=torch.bool),
                            torch.tensor([.6,.6,.6,0.,.6])[:,None], .02)

    assert not step(-1.9)[0].any()
    mask, _, progress = step(-1.2)
    assert mask.tolist() == [True,True,True,True,False]
    torch.testing.assert_close(progress, torch.tensor([.6,.6,.6,0.,0.]))
    step(-.5)
    step(-.1, lateral=True)
    step(-.3)
    assert not step(-.1)[2].any()
    assert not step(.94)[1].any()
    assert step(.96, failure=True)[1].flatten().tolist() == [True,False,False,True,True]
    assert not step(1.1)[0].any()
    assert not step(1.2)[1].any()
    assert passed.flatten().tolist() == [True,False,True,True,True]
    # Only the previously uncredited lane can earn a payout on a fresh full crossing.
    step(-1.)
    step(-.5)
    assert step(1.1)[1].flatten().tolist() == [False,True,False,False,False]


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(42)
    test_sampler()
    test_controller()
    test_sequence()
    test_crossing()
    print("SCAN sampling, non-overlap, command thresholds, GRU replay GAE and V2 crossings OK")
