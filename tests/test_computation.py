"""The computation that gauss reports (`train.computation`, counted from the layer shapes) must agree exactly with a
second, independent count: PyTorch's FLOP counter run on the real policy, and the parameters of the real actor.
This is the cross-check that the shared effect-study definitions ask for (gal PR #18, section 3.2; gauss #66).
Written by an AI assistant."""
import pytest

torch = pytest.importorskip("torch")
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

from gauss import train  # noqa: E402
from gauss import arm  # noqa: E402
from gauss.env import LEG_OBS, N_LEGS  # noqa: E402

CRITIC_DIM = 61  # erg's robot with foot contact; the critic is not part of the policy as run on the robot
ARM_CRITIC_DIM = 27  # the arm's central observation (gauss.arm)
CRITIC_HIDDEN = [256, 128, 64]
CASES = [("central", [256, 128, 64], "erg"), ("central", [512, 256, 128], "erg"), ("split", [16, 16], "erg"),
         ("split", [32, 32], "erg"), ("split", [64, 64], "erg"),
         ("central", [256, 128, 64], "ur5e"), ("split", [64, 64], "ur5e")]


def _sizes(form, robot):
    """(observation, action, critic observation) sizes."""
    if robot == arm.ROBOT:
        if form == "split":
            return ARM_CRITIC_DIM + arm.N_JOINTS * arm.JOINT_OBS, arm.N_JOINTS * arm.JOINT_ACT, ARM_CRITIC_DIM
        return ARM_CRITIC_DIM, arm.N_JOINTS, ARM_CRITIC_DIM
    if form == "split":
        return CRITIC_DIM + N_LEGS * LEG_OBS, N_LEGS * train.LEG_ACT, CRITIC_DIM
    return CRITIC_DIM, 12, CRITIC_DIM


@pytest.mark.parametrize("form,hidden,robot", CASES)
def test_counts_agree_with_torch(form, hidden, robot):
    obs_dim, act_dim, critic_dim = _sizes(form, robot)
    model = train.make_model(form, obs_dim, act_dim, critic_dim, hidden, CRITIC_HIDDEN, 1.0, robot=robot)
    c = train.computation(form, obs_dim, act_dim, critic_dim, hidden, CRITIC_HIDDEN, robot=robot)

    # Multiply-adds of one control step of the whole robot: PyTorch counts 2 FLOPs per multiply-add of a
    # matrix product and does not count the bias additions or the activations (nor does `computation`).
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            model.mean(torch.zeros(1, obs_dim))
    assert fc.get_total_flops() == 2 * c["robot"]["macs"]

    # Parameters of one controller: the actor's weights and biases (the critic and the standard deviations are
    # used only in training).
    assert sum(p.numel() for p in model.actor.parameters()) == c["per_controller"]["params"]
    assert c["robot"]["params"] == c["controllers"] * c["per_controller"]["params"]

    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            model.value(torch.zeros(1, obs_dim))
    assert fc.get_total_flops() == 2 * c["critic_training_only"]["macs"]


@pytest.mark.parametrize("form,hidden,robot", CASES)
def test_training_count_agrees_with_torch(form, hidden, robot):
    """One minibatch of PPO learning (forward and backward of policy and critic) and the rollout's forward passes,
    counted by PyTorch, against train.training_macs."""
    obs_dim, act_dim, critic_dim = _sizes(form, robot)
    model = train.make_model(form, obs_dim, act_dim, critic_dim, hidden, CRITIC_HIDDEN, 1.0, robot=robot)
    hp = {"num_envs": 3, "steps_per_env": 2, "epochs": 1}
    n = train.training_macs(form, obs_dim, act_dim, critic_dim, hidden, CRITIC_HIDDEN, hp, robot=robot)
    B = 6
    obs = torch.randn(B, obs_dim)
    with FlopCounterMode(display=False) as fc:
        d = model.dist(obs)
        loss = d.log_prob(d.mean.detach() + 0.1).sum(-1).mean() + model.value(obs).pow(2).mean()
        loss.backward()
    assert fc.get_total_flops() == 2 * n["learning"]
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            model.dist(obs)
            model.value(obs)
            model.value(torch.randn(3, obs_dim))  # the last value, once per env
    assert fc.get_total_flops() == 2 * n["rollout"]
