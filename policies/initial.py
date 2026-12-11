"""Static pilot opponents with explicit legal-action probabilities."""

from dataclasses import dataclass

import numpy as np

from games.spiel import Decision


INITIAL_IDS = {
    "leduc_poker": ("random", "aggressive", "conservative", "card_strength", "bluff"),
    "goofspiel": ("random", "high_card", "low_card", "prize_match", "reverse_match"),
}


@dataclass(frozen=True)
class InitialPolicy:
    game: str
    policy_id: str

    def __post_init__(self):
        if self.policy_id not in INITIAL_IDS[self.game]:
            raise ValueError(f"Unknown {self.game} policy: {self.policy_id}")

    def probabilities(self, decision: Decision) -> np.ndarray:
        legal = np.flatnonzero(decision.legal_mask)
        weights = np.zeros(len(decision.legal_mask))
        if self.policy_id == "random":
            weights[legal] = 1
        elif self.game == "leduc_poker":
            rank = decision.private_rank
            paired = rank == decision.public_rank
            if self.policy_id == "aggressive":
                heuristic = (0.02, 0.18, 0.80)
            elif self.policy_id == "conservative":
                heuristic = (0.55, 0.40, 0.05)
            elif self.policy_id == "card_strength":
                heuristic = ((0.02, 0.23, 0.75) if paired or rank == 2 else
                             (0.20, 0.65, 0.15) if rank == 1 else (0.65, 0.30, 0.05))
            else:
                heuristic = ((0.12, 0.23, 0.65) if not paired and rank == 0 else
                             (0.08, 0.72, 0.20))
            weights[legal] = np.asarray(heuristic)[legal]
        else:
            if self.policy_id == "high_card":
                action = legal[-1]
            elif self.policy_id == "low_card":
                action = legal[0]
            else:
                target = decision.prize_index
                if self.policy_id == "reverse_match":
                    target = len(weights) - 1 - target
                action = legal[np.argmin(np.abs(legal - target))]
            weights[action] = 1
        return weights / weights.sum()

    def __call__(self, decision: Decision, rng: np.random.Generator) -> int:
        return int(rng.choice(len(decision.legal_mask), p=self.probabilities(decision)))
