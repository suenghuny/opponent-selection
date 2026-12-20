"""Optional native two-player simulators. No optional imports at CLI startup."""
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np

SLIME_REV = "8ac22434fc5a587a3395311f7854aeda17d10303"
SLIME_SHA = "09c398e913cdad00d9a4d17a11faf4fcbf00a412e42baa725ef0e354fe6a8fcd"
SUMO_REV = "b2e081a192429913b7d21a89525901d59c85e7f3"
class Blocked(RuntimeError):
    pass


@dataclass(frozen=True)
class ActionSpec:
    kind: str
    size: int
    lower: float
    upper: float

    def validate(self, action):
        a = np.asarray(action)
        if (a.shape != (self.size,) or not np.isfinite(a).all()
                or np.any(a < self.lower) or np.any(a > self.upper)
                or (self.kind == "binary" and not np.isin(a, [0, 1]).all())):
            raise ValueError("Illegal native action")


@dataclass(frozen=True)
class Transition:
    observations: tuple
    rewards: tuple
    terminated: bool
    truncated: bool

    @property
    def done(self):
        return self.terminated or self.truncated


class TwoPlayer:
    def ordered(self, pair):
        return tuple(pair) if self.role == 0 else tuple(reversed(pair))

    def validate(self, actions):
        if self.done or len(actions) != 2:
            raise ValueError("Reset first and supply both simultaneous actions")
        for action in actions:
            self.actions.validate(action)


class SlimeVolley(TwoPlayer):
    actions = ActionSpec("binary", 3, 0, 1)
    features = 12

    def __init__(self):
        try:
            with np.printoptions():
                import slimevolleygym.slimevolley as upstream
        except ImportError as exc:
            raise Blocked(f"Install the pinned SlimeVolley dependencies from DEEP_RL.md: {exc}") from exc
        source = sha256(Path(upstream.__file__).read_bytes()).hexdigest()
        if source != SLIME_SHA:
            raise Blocked("Unexpected SlimeVolley implementation. Check the pinned Git revision.")
        self.native = upstream.SlimeVolleyEnv()
        self.metadata = dict(revision=SLIME_REV, source_sha256=source, package=version("slimevolleygym"),
                             gym=version("gym"), horizon=self.native.t_limit, observations=self.features,
                             actions=vars(self.actions), native_order=["right","left"])
        if (self.native.action_space.shape != (3,) or self.native.observation_space.shape != (12,)
                or self.native.survival_bonus or not self.native.multiagent or self.native.t_limit != 3000):
            raise Blocked("Unsupported SlimeVolley variant")
        self.done = True

    def reset(self, seed, role=0):
        if role not in (0, 1):
            raise ValueError("Role must be 0 (right) or 1 (left)")
        self.role, self.done = role, False
        self.native.seed(int(seed))
        right = self.native.reset()
        self.lives = (self.native.game.agent_right.life, self.native.game.agent_left.life)
        return self.ordered((right, self.native.game.agent_left.getObservation()))

    def step(self, actions):
        self.validate(actions)
        right_action, left_action = self.ordered(actions)
        right, reward, done, info = self.native.step(right_action, otherAction=left_action)
        lives = (info["ale.lives"], info["ale.otherLives"])
        # A point costs the losing player exactly one life.
        if reward != (lives[0]-self.lives[0])-(lives[1]-self.lives[1]):
            raise RuntimeError("Unexpected point reward")
        self.lives = lives
        terminal = min(lives) <= 0
        limit = self.native.t >= self.native.t_limit
        if bool(done) != (terminal or limit):
            raise RuntimeError("Unexpected termination")
        self.done = bool(done)
        return Transition(self.ordered((right, info["otherObs"])), self.ordered((reward, -reward)),
                          terminal, limit and not terminal)


def make(game):
    if game == "slimevolley":
        return SlimeVolley()
    if game == "sumo-ants":
        from games.sumo_ants import SumoAnts
        return SumoAnts()
    raise ValueError(game)
