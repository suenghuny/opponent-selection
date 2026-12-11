"""Two-player OpenSpiel games with a player-local policy interface."""

from dataclasses import dataclass
import re
from typing import Protocol

import numpy as np
import pyspiel


@dataclass(frozen=True)
class Decision:
    features: np.ndarray
    legal_mask: np.ndarray
    private_rank: int | None = None
    public_rank: int | None = None
    prize_index: int | None = None


class Actor(Protocol):
    def __call__(self, decision: Decision, rng: np.random.Generator) -> int: ...


@dataclass(frozen=True)
class Episode:
    raw: tuple[float, float]
    normalized: tuple[float, float]
    transitions: int
    decision_steps: tuple[int, int]


class SpielGame:
    def __init__(self, name: str, *, num_cards: int = 4, points_order: str = "random",
                 imp_info: bool = True):
        self.name = name
        if name == "leduc_poker":
            self.parameters = dict(players=2, action_mapping=False,
                                   suit_isomorphism=False, starting_player=0)
            self.payoff_bound = 13
        elif name == "goofspiel":
            if type(num_cards) is not int or num_cards < 2 or imp_info is not True:
                raise ValueError("This adapter requires at least two cards and private bids")
            if points_order not in ("random", "descending", "ascending"):
                raise ValueError("Invalid Goofspiel prize order")
            self.parameters = dict(players=2, num_cards=num_cards, num_turns=num_cards,
                                   imp_info=imp_info, egocentric=True,
                                   points_order=points_order, returns_type="point_difference")
            self.payoff_bound = num_cards * (num_cards + 1) // 2
        else:
            raise ValueError(f"Unsupported game: {name}")
        self.game = pyspiel.load_game(name, self.parameters)
        if (self.game.num_players() != 2
                or self.game.get_type().utility != pyspiel.GameType.Utility.ZERO_SUM
                or self.game.get_type().reward_model != pyspiel.GameType.RewardModel.TERMINAL):
            raise RuntimeError("Expected a two-player, zero-sum, terminal-reward game")
        self.action_count = self.game.num_distinct_actions()
        self.feature_count = self.game.information_state_tensor_size()

    def decision(self, state, player: int) -> Decision:
        legal = np.zeros(self.action_count, dtype=bool)
        legal[state.legal_actions(player)] = True
        features = np.asarray(state.information_state_tensor(player), dtype=np.float32)
        if features.shape != (self.feature_count,) or not legal.any():
            raise RuntimeError("Unexpected OpenSpiel information state or legal actions")
        if self.name == "leduc_poker":
            private, public = features[2:8], features[8:14]
            return Decision(features, legal, private_rank=int(private.argmax()) // 2,
                            public_rank=int(public.argmax()) // 2 if public.any() else None)
        info = state.information_state_string(player)
        match = re.search(r"^Point card sequence: ([0-9 ]+)$", info, re.MULTILINE)
        if match is None:
            raise RuntimeError("Missing public prize sequence in Goofspiel information state")
        return Decision(features, legal, prize_index=int(match[1].split()[-1]) - 1)

    def terminal_payoffs(self, state) -> tuple[float, float]:
        if not state.is_terminal():
            raise ValueError("Payoffs require a terminal state")
        first, second = map(float, state.returns())
        if self.name == "goofspiel":
            # OpenSpiel subtracts the mean score. With two players that is half the margin.
            first, second = 2 * first, 2 * second
        if not np.isfinite([first, second]).all() or not np.isclose(first, -second):
            raise RuntimeError("Expected finite zero-sum returns")
        if max(abs(first), abs(second)) > self.payoff_bound:
            raise RuntimeError("Return exceeds the fixed payoff bound")
        return first, second

    def play(self, actors: tuple[Actor, Actor], chance_rng: np.random.Generator,
             action_rngs: tuple[np.random.Generator, np.random.Generator]) -> Episode:
        state = self.game.new_initial_state()
        steps = [0, 0]
        transitions = 0
        while not state.is_terminal():
            if state.is_chance_node():
                actions, probabilities = zip(*state.chance_outcomes())
                state.apply_action(int(chance_rng.choice(actions, p=probabilities)))
            else:
                simultaneous = state.is_simultaneous_node()
                players = (0, 1) if simultaneous else (state.current_player(),)
                actions = []
                for player in players:
                    decision = self.decision(state, player)
                    action = actors[player](decision, action_rngs[player])
                    if not 0 <= action < self.action_count or not decision.legal_mask[action]:
                        raise ValueError(f"Illegal action {action} for player {player}")
                    actions.append(action)
                    steps[player] += 1
                if simultaneous:
                    state.apply_actions(actions)
                else:
                    state.apply_action(actions[0])
            transitions += 1
        first, second = self.terminal_payoffs(state)
        return Episode((first, second), (first / self.payoff_bound, second / self.payoff_bound),
                       transitions, (steps[0], steps[1]))
