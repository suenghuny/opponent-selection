"""Two independent NFSP players. Only the supervised average policies are exported."""
import numpy as np


def train(game, cfg, seed, episodes):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ids = {key: i for i, key in enumerate(game.keys)}
    x = torch.tensor([s.information_state_tensor() for s in game.states], dtype=torch.float32)
    mask = torch.from_numpy(game.mask)
    batch = cfg["batch"]

    def network():
        layers = []
        width = x.shape[1]
        for units in cfg["hidden"]:
            layers.extend([nn.Linear(width, units), nn.ReLU()])
            width = units
        return nn.Sequential(*layers, nn.Linear(width, 3))

    class Agent:
        def __init__(self):
            self.q, self.target, self.avg = network(), network(), network()
            self.target.load_state_dict(self.q.state_dict())
            self.rl = torch.optim.Adam(self.q.parameters(), lr=cfg["lr_q"])
            self.sl = torch.optim.Adam(self.avg.parameters(), lr=cfg["lr_average"])
            self.replay = np.empty((cfg["replay"], 4), dtype=np.int64)
            self.memory = np.empty((cfg["reservoir"], 2), dtype=np.int64)
            self.steps = self.seen = self.updates = self.sl_updates = 0

        @torch.no_grad()
        def act(self, i, br, epsilon):
            if not br:
                logits = self.avg(x[i]).masked_fill(~mask[i], -torch.inf)
                return int(torch.multinomial(logits.softmax(0), 1).item())
            if rng.random() < epsilon:
                action = int(rng.choice(np.flatnonzero(game.mask[i])))
            else:
                action = int(self.q(x[i]).masked_fill(~mask[i], -torch.inf).argmax())
            # Uniform reservoir over decisions taken in approximate BR mode.
            slot = self.seen if self.seen < len(self.memory) else rng.integers(self.seen+1)
            self.seen += 1
            if slot < len(self.memory):
                self.memory[slot] = i, action
            return action

        def observe(self, i, a, reward, nxt):
            self.replay[self.steps % len(self.replay)] = i, a, reward, nxt
            self.steps += 1
            if self.steps % cfg["learn_every_decisions"] or self.steps < cfg["warmup"]:
                return
            draws = rng.integers(min(self.steps, len(self.replay)), size=batch)
            s, act, r, ns = torch.from_numpy(self.replay[draws].T)
            with torch.no_grad():
                values = self.target(x[ns]).masked_fill(~mask[ns], -torch.inf).amax(1)
                y = r.float() + cfg["discount"]*values.masked_fill(ns < 0, 0.)
            prediction = self.q(x[s]).gather(1, act[:, None]).flatten()
            self.rl.zero_grad()
            F.smooth_l1_loss(prediction, y).backward()
            self.rl.step()
            self.updates += 1
            if self.updates % cfg["target_every_updates"] == 0:
                self.target.load_state_dict(self.q.state_dict())
            if self.seen >= cfg["warmup"]:
                draws = rng.integers(min(self.seen, len(self.memory)), size=batch)
                s, act = torch.from_numpy(self.memory[draws].T)
                logits = self.avg(x[s]).masked_fill(~mask[s], -torch.inf)
                self.sl.zero_grad()
                F.cross_entropy(logits, act).backward()
                self.sl.step()
                self.sl_updates += 1

    agents = [Agent(), Agent()]
    for episode in range(episodes):
        br = rng.random(2) < cfg["anticipatory"]
        progress = min(1., episode/cfg["epsilon_decay_episodes"])
        epsilon = (1-progress)*cfg["epsilon_start"] + progress*cfg["epsilon_end"]
        state = game.game.new_initial_state()
        pending = [None, None]
        while not state.is_terminal():
            if state.is_chance_node():
                choices, probs = zip(*state.chance_outcomes())
                state.apply_action(int(rng.choice(choices, p=probs)))
                continue
            role = state.current_player()
            i = ids[state.information_state_string()]
            if pending[role] is not None:
                agents[role].observe(*pending[role], 0, i)
            action = agents[role].act(i, br[role], epsilon)
            pending[role] = i, action
            state.apply_action(action)
        for role, chips in enumerate(state.returns()):
            if pending[role] is not None:
                agents[role].observe(*pending[role], int(chips), -1)

    table = np.empty_like(game.uniform)
    with torch.no_grad():
        for role, agent in enumerate(agents):
            if not agent.sl_updates:
                raise ValueError("NFSP average network received no updates")
            rows = game.roles == role
            logits = agent.avg(x[rows]).double().masked_fill(~mask[rows], -torch.inf)
            table[rows] = logits.softmax(1).numpy()
    game.validate(table)
    return table, [dict(q_updates=a.updates, average_updates=a.sl_updates, br_decisions=a.seen)
                   for a in agents]
