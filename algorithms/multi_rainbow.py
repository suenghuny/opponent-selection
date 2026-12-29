"""PFRL data-efficient Rainbow for the 12-feature SlimeVolley environment."""
from collections import deque
from copy import deepcopy
from functools import partial
from hashlib import sha256

import numpy as np
import pfrl
import torch
from torch import nn

from games.sb3_slime import Native

REVISION = "3578e33e4284b582c58da9b3e7e0ec5e37c29c3f"
BUDGET = 2_000_000


def settings(smoke):
    return dict(hidden=512, actions=8, atoms=51, vmax=1., sigma=.1, lr=1e-4, eps=1.5e-4,
                capacity=10**6, alpha=.5, beta0=.4, betasteps=BUDGET, n_step=3,
                gamma=.98, batch=32, warmup=40 if smoke else 1600,
                sync=64 if smoke else 2000, update=1, max_grad_norm=10)


def buttons(index):
    return np.array([(int(index) >> i) & 1 for i in range(3)], dtype=np.int8)


def phi(obs):
    return np.asarray(obs, dtype=np.float32)


class Dueling(nn.Module):
    """Split features and center action logits as in examples/slimevolley/train_rainbow.py."""
    def __init__(self, cfg):
        super().__init__()
        self.actions, self.atoms = cfg["actions"], cfg["atoms"]
        self.register_buffer("z_values", torch.linspace(-cfg["vmax"], cfg["vmax"], self.atoms))
        self.a_stream = nn.Linear(cfg["hidden"] // 2, self.actions * self.atoms)
        self.v_stream = nn.Linear(cfg["hidden"] // 2, self.atoms)

    def forward(self, features):
        a, v = features.chunk(2, dim=1)
        logits = self.a_stream(a).reshape(-1, self.actions, self.atoms)
        logits = logits - logits.mean(dim=1, keepdim=True) + self.v_stream(v)[:, None]
        return pfrl.action_value.DistributionalDiscreteActionValue(logits.softmax(2), self.z_values)


def network(cfg):
    size = cfg["hidden"]
    q = nn.Sequential(nn.Linear(12, size), nn.ReLU(), nn.Linear(size, size), nn.ReLU(), Dueling(cfg))
    pfrl.nn.to_factorized_noisy(q, sigma_scale=cfg["sigma"])
    return q


def create(cfg):
    q = network(cfg)
    optimizer = torch.optim.Adam(q.parameters(), lr=cfg["lr"], eps=cfg["eps"])
    replay = pfrl.replay_buffers.PrioritizedReplayBuffer(
        cfg["capacity"], alpha=cfg["alpha"], beta0=cfg["beta0"], betasteps=cfg["betasteps"],
        num_steps=cfg["n_step"], normalize_by_max="memory")
    # Replace the upstream local lambda with the equivalent picklable factory.
    replay.last_n_transitions.default_factory = partial(deque, maxlen=cfg["n_step"])
    return pfrl.agents.CategoricalDoubleDQN(
        q, optimizer, replay, gpu=-1, gamma=cfg["gamma"], explorer=pfrl.explorers.Greedy(),
        minibatch_size=cfg["batch"], replay_start_size=cfg["warmup"],
        target_update_interval=cfg["sync"], update_interval=cfg["update"],
        batch_accumulator="mean", phi=phi, max_grad_norm=cfg["max_grad_norm"])


class RainbowPolicy:
    def __init__(self, model):
        self.noisy = deepcopy(model).cpu().eval().requires_grad_(False)
        h = sha256(b"pfrl-slime-rainbow-v1")
        for key, value in sorted(self.noisy.state_dict().items()):
            if not torch.isfinite(value).all():
                raise FloatingPointError(key)
            h.update(key.encode())
            h.update(value.numpy().tobytes())
        self.policy_hash = h.hexdigest()
        # PFRL samples noise even in eval mode. Use mean weights for the
        # pipeline's deterministic matches and retain all weights for noisy play.
        self.mean = deepcopy(self.noisy)
        for name, layer in list(self.mean.named_modules()):
            if isinstance(layer, pfrl.nn.FactorizedNoisyLinear):
                self.mean.set_submodule(name, layer.mu)
        self.reset(0)

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)

    @torch.inference_mode()
    def act(self, observation, deterministic=True, rng=None):
        x = torch.as_tensor(phi(observation)).reshape(1, 12)
        if deterministic:
            return buttons(self.mean(x).greedy_actions.item())
        with torch.random.fork_rng(devices=[]):
            rng = self.rng if rng is None else rng
            torch.random.default_generator.manual_seed(int(rng.integers(2**63-1)))
            return buttons(self.noisy(x).greedy_actions.item())


def load(path):
    with torch.random.fork_rng(devices=[]):
        q = network(settings(False))
        q.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return RainbowPolicy(q)


def learn(run, stop):
    from experiments.multi_run import reset_rng, rng_state

    cfg, state = run.cfg, run.state
    if run.payload:
        agent, env, obs, rng = run.payload
        if agent.t != state["steps"]:
            raise ValueError("Rainbow step mismatch")
        reset_rng(rng)
    else:
        agent = create(cfg["rainbow"])
        env = Native()
        env.seed(cfg["seed"])
        obs = env.reset()
    while True:
        action = agent.act(obs)
        obs, reward, done, _ = env.step(buttons(action))
        agent.observe(obs, reward, done, reset=False)
        if done:
            state["games"] += 1
            obs = env.reset()
        n = agent.t
        pause = run.paused or n == stop
        monitor = n % cfg["interval"] == 0
        if not (pause or monitor or str(n) in cfg["markers"] or n == 1 or n % 100000 == 0):
            continue
        state.update(unit=n, steps=n, updates=agent.optim_t, replay_size=len(agent.replay_buffer),
                     beta=agent.replay_buffer.beta)
        actor = RainbowPolicy(agent.model)
        path = run.root / "checkpoints" / f"{n:010d}.pt"
        tmp = path.with_suffix(".pending")
        torch.save(agent.model.state_dict(), tmp)
        tmp.replace(path)
        run.log_policy(actor, path, eligible=agent.optim_t > 0)
        rng = rng_state()
        if monitor:
            run.monitor(actor, None)
            reset_rng(rng)
        state["status"] = "complete" if n == cfg["budget"] else "paused" if pause else "running"
        run.commit((agent, env, obs, rng))
        if pause:
            return
