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


class ReplayRows:
    """Chunked FIFO for PFRL's overlapping SlimeVolley n-step windows."""
    block = 4096

    def __init__(self, capacity, n):
        self.capacity = capacity
        self.dtype = np.dtype([("states", "f4", (n+1, 12)), ("actions", "u1", n),
                               ("rewards", "f8", n), ("terminal", "?"), ("length", "u1")])
        self.blocks = []
        self.start = self.size = 0

    def __len__(self):
        return self.size

    def append(self, window):
        block, offset = divmod((self.start + self.size) % self.capacity, self.block)
        if block == len(self.blocks):
            self.blocks.append(np.zeros(min(self.block, self.capacity - block*self.block), self.dtype))
        row = self.blocks[block][offset]
        # Native observations are contiguous within each window. phi already
        # converts them to float32 before the network sees them.
        row["length"] = len(window)
        row["terminal"] = window[-1]["is_state_terminal"]
        row["states"][0] = window[0]["state"]
        for i, item in enumerate(window):
            row["states"][i+1] = item["next_state"]
            row["actions"][i] = item["action"]
            row["rewards"][i] = item["reward"]
        self.size += 1

    def __getitem__(self, index):
        if not 0 <= index < self.size:
            raise IndexError(index)
        block, offset = divmod((self.start + index) % self.capacity, self.block)
        row = self.blocks[block][offset]
        states, n = row["states"], int(row["length"])
        # The sampler attaches importance weights only to this temporary batch.
        return [dict(state=states[i], next_state=states[i+1], action=int(row["actions"][i]),
                     reward=float(row["rewards"][i]), next_action=None,
                     is_state_terminal=i == n-1 and bool(row["terminal"])) for i in range(n)]

    def popleft(self):
        first = self[0]
        self.start = (self.start + 1) % self.capacity
        self.size -= 1
        return first


class ReplayMemory(pfrl.collections.prioritized.PrioritizedBuffer):
    """Keep PFRL's trees and sampling. Serialize shared leaf priorities once."""
    def __getstate__(self):
        state = vars(self).copy()
        sums = state.pop("priority_sums")
        state.pop("priority_mins")
        if self.flag_wait_priority:
            raise RuntimeError("Cannot save during a replay update")
        if len(self):
            # NumPy scalar promotion affects tree sums and thus future draws.
            values = np.empty(len(self), dtype=[("value", "f8"), ("kind", "u1")])
            def visit(node, lo, hi):
                if not node:
                    return
                if hi-lo == 1:
                    value = node[2]
                    values[lo] = value, (float, np.float32, np.float64).index(type(value))
                    return
                mid = (lo+hi)//2
                visit(node[0], lo, mid)
                visit(node[1], mid, hi)
            visit(sums.root, *sums.bounds)
            state["leaves"] = sums.bounds, values
        return state

    def __setstate__(self, state):
        from pfrl.collections.prioritized import _reduce
        self.__init__(state["capacity"])
        leaves = state.pop("leaves", None)
        vars(self).update(state)
        if leaves is None:
            return
        bounds, values = leaves
        def rebuild(lo, hi):
            if hi <= 0 or lo >= len(values):
                return [], []
            if hi-lo == 1:
                raw, kind = values[lo]
                value = (float, np.float32, np.float64)[kind](raw)
                return [None, None, value], [None, None, value]
            mid = (lo+hi)//2
            ls, lm = rebuild(lo, mid)
            rs, rm = rebuild(mid, hi)
            sums, mins = [ls, rs, None], [lm, rm, None]
            _reduce(sums, sum)
            _reduce(mins, min)
            return sums, mins
        self.priority_sums.root, self.priority_mins.root = rebuild(*bounds)
        for tree in (self.priority_sums, self.priority_mins):
            tree.bounds, tree.length = bounds, len(values)


def compact(replay):
    old = replay.memory
    if isinstance(old, ReplayMemory):
        return
    memory = ReplayMemory(replay.capacity)
    vars(memory).update(vars(old))
    memory.data = ReplayRows(replay.capacity, replay.num_steps)
    while old.data:
        memory.data.append(old.data.popleft())
    replay.memory = memory


def create(cfg):
    q = network(cfg)
    optimizer = torch.optim.Adam(q.parameters(), lr=cfg["lr"], eps=cfg["eps"])
    replay = pfrl.replay_buffers.PrioritizedReplayBuffer(
        cfg["capacity"], alpha=cfg["alpha"], beta0=cfg["beta0"], betasteps=cfg["betasteps"],
        num_steps=cfg["n_step"], normalize_by_max="memory")
    compact(replay)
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


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda" or (name.startswith("cuda:") and name[5:].isdigit()):
        index = 0 if name == "cuda" else int(name[5:])
        if torch.cuda.is_available() and index < torch.cuda.device_count():
            return torch.device("cuda", index)
        raise ValueError(f"CUDA device unavailable: {name}")
    raise ValueError("Expected cpu, auto, cuda or cuda:N")


def move_agent(agent, device):
    if agent.device == device:
        return
    # Module.to can replace parameters. Rebind Adam and let PyTorch migrate
    # its moments, keeping the non-capturable step counters on the CPU.
    optimizer = agent.optimizer.state_dict()
    agent.model.to(device)
    agent.target_model.to(device)
    agent.optimizer = torch.optim.Adam(agent.model.parameters())
    agent.optimizer.load_state_dict(optimizer)
    agent.device = device
    agent.gpu = -1 if device.type == "cpu" else device.index


def report(run, agent, env, event, speed, profile):
    import json
    import resource
    import sys
    import psutil

    process = psutil.Process()
    mib = 1024**2
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    replay = agent.replay_buffer
    row = dict(event=event, step=agent.t, device=str(agent.device),
               rss_mib=round(process.memory_info().rss / mib, 2),
               peak_rss_mib=round(peak / (mib if sys.platform == "darwin" else 1024), 2),
               replay=len(replay), replay_rows_mib=round(sum(
                   block.nbytes for block in replay.memory.data.blocks) / mib, 2),
               steps_per_second=round(speed, 2))
    if sys.platform.startswith("linux") and event in ("train", "saved"):
        # glibc can hold freed CPU tensor buffers in its arenas. Report the
        # difference separately so allocator retention is observable on WSL.
        import ctypes
        trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if trim is not None:
            trim(ctypes.c_size_t(0))
            row["rss_after_trim_mib"] = round(process.memory_info().rss / mib, 2)
    if agent.device.type == "cuda":
        row.update(cuda_mib=torch.cuda.memory_allocated(agent.device) / mib,
                   cuda_reserved_mib=torch.cuda.memory_reserved(agent.device) / mib)
    if event == "saved":
        path = run.root / "resume" / run.state["restart"]
        row.update(checkpoint_bytes=path.stat().st_size)
    if profile:
        import gc
        import pickle
        objects = gc.get_objects()
        tensors = [x for x in objects if issubclass(type(x), torch.Tensor)]
        row.update(threads=process.num_threads(), tensors=len(tensors), grad_fn=sum(t.grad_fn is not None for t in tensors),
                   tensor_bytes=sum(t.numel()*t.element_size() for t in tensors),
                   environments=sum(type(x) is Native for x in objects),
                   env_bytes=len(pickle.dumps(env, protocol=5)))
        del objects, tensors
    line = json.dumps(row)
    print("rainbow", line, flush=True)
    with (run.root / "memory.jsonl").open("a") as stream:
        print(line, file=stream)


def learn(run, stop, device=torch.device("cpu"), log_every=5000, profile=False):
    from time import monotonic
    from experiments.multi_run import reset_rng, rng_state

    cfg, state = run.cfg, run.state
    if run.payload:
        agent, env, obs, rng = run.payload
        if agent.t != state["steps"]:
            raise ValueError("Rainbow step mismatch")
        run.payload = None
        compact(agent.replay_buffer)
        reset_rng(rng[:3])
        if device.type == "cuda" and len(rng) > 3:
            torch.cuda.set_rng_state(rng[3], device)
    else:
        agent = create(cfg["rainbow"])
        env = Native()
        env.seed(cfg["seed"])
        obs = env.reset()
    move_agent(agent, device)
    report(run, agent, env, "start", 0, profile)
    last, tick = agent.t, monotonic()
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
        save = pause or monitor or str(n) in cfg["markers"] or n == 1 or n % 100000 == 0
        if save or n % log_every == 0:
            speed = (n-last) / max(monotonic()-tick, 1e-9)
            report(run, agent, env, "before_save" if save else "train", speed, profile)
            last, tick = n, monotonic()
        if not save:
            continue
        state.update(unit=n, steps=n, updates=agent.optim_t, replay_size=len(agent.replay_buffer),
                     beta=agent.replay_buffer.beta)
        # Portable snapshots never pickle CUDA storages.
        if device.type == "cuda":
            agent.optimizer.zero_grad(set_to_none=True)
            move_agent(agent, torch.device("cpu"))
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
        del actor
        if device.type == "cuda":
            rng += (torch.cuda.get_rng_state(device),)
        state["status"] = "complete" if n == cfg["budget"] else "paused" if pause else "running"
        run.commit((agent, env, obs, rng))
        move_agent(agent, device)
        report(run, agent, env, "saved", speed, profile)
        if pause:
            return
        tick = monotonic()
