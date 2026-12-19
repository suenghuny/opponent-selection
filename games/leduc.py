"""Sequence-form Leduc evaluator. Probabilities are indexed by information set."""
from functools import lru_cache

import numpy as np
import pyspiel

from games.spiel import SpielGame


ACTIONS = ("Fold", "Call", "Raise")
FEATURES = ("private", "public", "visible", "pair", "round", "pot", "to_call", "raises",
            "last_none", "last_fold", "last_call", "last_raise", "role", "fold", "call", "raise")


def features(state):
    role = state.current_player()
    private = state.private_card(role) // 2
    public = state.public_card()
    rank = public // 2 if public >= 0 else -1
    rounds = [state.round1(), state.round2()]
    previous = [a for actions in rounds for a in actions[1-role::2]]
    last = previous[-1] if previous else -1
    return (private / 2, rank / 2 if rank >= 0 else -1, public >= 0, private == rank,
            state.round()-1, state.pot()/26, abs(np.diff(state.money())[0])/4,
            rounds[state.round()-1].count(2)/2, *(last == a for a in (-1, 0, 1, 2)),
            role, *state.legal_actions_mask())


class Leduc:
    def __init__(self):
        self.game = SpielGame("leduc_poker").game
        self.keys, self.states = [], []
        index, rows, parents, leaves = {}, [], [], []

        def visit(state, chance, seq):
            if state.is_terminal():
                utility = state.returns()[0]
                leaves.append((*seq, chance * utility, chance, utility))
                return
            if state.is_chance_node():
                for a, prob in state.chance_outcomes():
                    visit(state.child(a), chance*prob, seq)
                return
            role = state.current_player()
            key = state.information_state_string()
            row = features(state)
            if key not in index:
                index[key] = len(rows)
                self.keys.append(key)
                self.states.append(state)
                rows.append(row)
                parents.append(seq[role])
            i = index[key]
            if rows[i] != row or seq[role] != parents[i]:
                raise ValueError("Features or own history depend on hidden information")
            for a in state.legal_actions():
                if state.action_to_string(a) != ACTIONS[a]:
                    raise ValueError("Unexpected Leduc action mapping")
                child = seq.copy()
                child[role] = 3*i + a
                visit(state.child(a), chance, child)

        visit(self.game.new_initial_state(), 1., [-1, -1])
        self.x = np.asarray(rows, dtype=float).T
        self.mask = self.x[-3:].T.astype(bool)
        self.uniform = self.mask / self.mask.sum(axis=1, keepdims=True)
        self.parent = np.array(parents)
        self.roles = self.x[12].astype(int)
        self.left, self.right, self.reward, self.chance, self.utility = np.array(leaves).T
        self.left, self.right = self.left.astype(int), self.right.astype(int)
        depth = np.zeros(len(rows), dtype=int)
        for i, parent in enumerate(parents):
            if parent >= 0:
                depth[i] = 1 + depth[parent//3]
        self.levels = [np.flatnonzero(depth == k) for k in range(depth.max()+1)]

    def validate(self, table):
        if (table.shape != self.mask.shape or not np.isfinite(table).all() or table.min() < 0
                or table[~self.mask].any() or np.max(abs(table.sum(axis=1)-1)) > 1e-10):
            raise ValueError("Invalid legal action table")

    def policy(self, table):
        return pyspiel.TabularPolicy({key: [(int(a), float(row[a])) for a in np.flatnonzero(mask)]
                                      for key, row, mask in zip(self.keys, table, self.mask)})

    def realization(self, table):
        """Each sequence weight is the product of this player's own probabilities."""
        self.validate(table)
        reach = np.ones(3*len(table)+1)
        actions = reach[:-1].reshape(-1, 3)
        for ids in self.levels:
            actions[ids] = table[ids] * reach[self.parent[ids], None]
        return reach

    def outcomes(self, candidate, opponents, tol=1e-9):
        """Return [opponent, candidate role, win/draw/loss/chips] from realization weights."""
        candidate, opponents = np.asarray(candidate), np.asarray(opponents)
        size = 3*len(self.keys)+1
        if (candidate.shape != (size,) or opponents.ndim != 2 or opponents.shape[1] != size
                or not len(opponents) or not np.isfinite(candidate).all() or not np.isfinite(opponents).all()
                or candidate.min() < 0 or opponents.min() < 0):
            raise ValueError("Invalid sequence weights")
        result = np.empty((len(opponents), 2, 4))
        for role, (own, other) in enumerate(((self.left, self.right), (self.right, self.left))):
            mass = (self.chance * candidate[own]) * opponents[:, other]
            if not np.allclose(mass.sum(axis=1), 1., atol=tol, rtol=0):
                raise ValueError(f"Terminal probabilities do not sum to one for role {role}")
            utility = self.utility if role == 0 else -self.utility
            for i, mask in enumerate((utility > 0, utility == 0, utility < 0)):
                result[:, role, i] = mass[:, mask].sum(axis=1)
            result[:, role, 3] = np.einsum("ij,j->i", mass, utility)
        return result

    def coefficients(self, tables):
        # Sum chance times opponent realization times terminal utility, for each own sequence.
        reaches = np.array([self.realization(t) for t in tables])
        size = reaches.shape[1]
        values = np.zeros_like(reaches)
        for i, reach in enumerate(reaches):
            np.add.at(values[i], self.left, self.reward*reach[self.right])
            np.add.at(values[i], self.right, -self.reward*reach[self.left])
        return reaches, values.T / 2

    def win_coefficients(self, tables):
        """Role-averaged positive terminal returns. Each sequence belongs to one seat."""
        reaches = np.array([self.realization(t) for t in tables])
        values = np.zeros_like(reaches)
        for own, other, won in ((self.left, self.right, self.utility > 0),
                                (self.right, self.left, self.utility < 0)):
            for row, reach in zip(values, reaches):
                np.add.at(row, own[won], self.chance[won] * reach[other[won]])
        return reaches, values.T / 2

    def best_response(self, tables, q):
        """Backward induction over own sequences with mixture counterfactual weights."""
        reaches, coeff = self.coefficients(tables)
        totals = np.einsum("ij,j->i", coeff, q)
        # A player acts at least once before any terminal in this Leduc game.
        if np.any(self.left < 0) or np.any(self.right < 0):
            raise ValueError("Unexpected empty terminal sequence")
        scores = totals[:-1].reshape(-1, 3)
        result = np.zeros(2)
        for ids in reversed(self.levels):
            best = np.where(self.mask[ids], scores[ids], -np.inf).max(axis=1)
            parent = self.parent[ids]
            roots = parent < 0
            np.add.at(result, self.roles[ids[roots]], 2*best[roots])
            np.add.at(totals, parent[~roots], best[~roots])

        # Independently solve against the realization-equivalent behavioral policy.
        reach = np.einsum("ij,i->j", reaches, q)
        denom = reach[self.parent, None]
        mixture = np.divide(reach[:-1].reshape(-1, 3), denom, out=self.uniform.copy(), where=denom > 0)
        self.validate(mixture)
        opponent = self.policy(mixture)
        reference = [pyspiel.TabularBestResponse(self.game, r, opponent).value("") for r in (0, 1)]
        if not np.allclose(reference, result, atol=1e-9, rtol=0):
            raise ValueError(f"Best response mismatch {result} vs {reference}")
        return result


@lru_cache(maxsize=1)
def leduc():
    return Leduc()
