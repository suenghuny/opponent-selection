"""Independent history-tree check of positive-return responses in Leduc."""
from collections import defaultdict

import numpy as np


class WinTree:
    def __init__(self, game):
        # Rebuild the tree from OpenSpiel states without sequence coefficients.
        index = {key: i for i, key in enumerate(game.keys)}
        edges = defaultdict(list)
        terminal = []
        depths = {}
        self.size = 0

        def visit(state, depth):
            node = self.size
            self.size += 1
            if state.is_terminal():
                terminal.append((node, *state.returns()))
            else:
                chance = state.is_chance_node()
                info = -1 if chance else index[state.information_state_string()]
                if not chance and depths.setdefault(info, depth) != depth:
                    raise ValueError("Inconsistent information-set depths")
                actions = state.chance_outcomes() if chance else [(a, 1.) for a in state.legal_actions()]
                for action, prob in actions:
                    child = visit(state.child(action), depth+1)
                    edges[depth].append((node, child, info, action, prob))
            return node

        visit(game.game.new_initial_state(), 0)
        leaves, left, right = zip(*terminal)
        self.leaves = np.array(leaves)
        self.wins = np.array([left, right]) > 0
        self.levels = []
        self.game = game
        for depth in sorted(edges):
            self.levels.append(tuple(np.array(column) for column in zip(*edges[depth])))

    def value(self, tables, weights, seat, fixed=None):
        # Propagate a separate reach for each hidden opponent identity. Exclude
        # own actions so that histories can be summed at each information set.
        active = np.flatnonzero(weights)
        mass = np.zeros((self.size, len(active)))
        mass[0] = weights[active]
        opponents = tables[active]
        choices = []
        for parent, child, info, action, chance in self.levels:
            other = (info >= 0) & (self.game.roles[info] != seat)
            own = (info >= 0) & ~other
            mass[child] = mass[parent] * chance[:, None]
            mass[child[other]] *= opponents[:, info[other], action[other]].T
            choices.append(own)
        values = np.zeros(self.size)
        values[self.leaves] = mass[self.leaves].sum(axis=1)*self.wins[seat]
        for level, own in zip(reversed(self.levels), reversed(choices)):
            parent, child, info, action, _ = level
            scores = values[child]
            ids, moves = info[own], action[own]
            if fixed is None:
                totals = np.zeros_like(self.game.uniform)
                np.add.at(totals, (ids, moves), scores[own])
                best = np.where(self.game.mask, totals, -np.inf).argmax(axis=1)
                scores[own] *= best[ids] == moves
            else:
                scores[own] *= fixed[ids, moves]
            np.add.at(values, parent, scores)
        return values[0]
