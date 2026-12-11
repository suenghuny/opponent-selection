import unittest

import numpy as np
import torch

from algorithms.ppo import ActorCritic, terminal_gae
from evaluation.pilot_report import plateau
from games.spiel import SpielGame
from policies.initial import INITIAL_IDS, InitialPolicy
from population.pilot import play_batch


def game(name):
    return SpielGame(name, num_cards=4, points_order="random", imp_info=True)


class SpielTests(unittest.TestCase):
    def test_leduc_hidden_card_and_public_card(self):
        adapter = game("leduc_poker")
        states = [adapter.game.new_initial_state(), adapter.game.new_initial_state()]
        for state, opponent_card in zip(states, (0, 5)):
            state.apply_action(2)
            state.apply_action(opponent_card)
        decisions = [adapter.decision(state, 0) for state in states]
        np.testing.assert_array_equal(decisions[0].features, decisions[1].features)
        np.testing.assert_array_equal(decisions[0].legal_mask, [False, True, True])
        self.assertEqual(decisions[0].private_rank, 1)
        self.assertIsNone(decisions[0].public_rank)
        for state in states:
            state.apply_action(1)
            state.apply_action(1)
            state.apply_action(3)
            self.assertEqual(adapter.decision(state, 0).public_rank, 1)

    def test_goofspiel_hidden_bid_and_point_difference(self):
        adapter = game("goofspiel")
        states = [adapter.game.new_initial_state(), adapter.game.new_initial_state()]
        for state, hidden_bid in zip(states, (0, 1)):
            state.apply_action(3)
            state.apply_actions([2, hidden_bid])
            state.apply_action(0)
        left, right = [adapter.decision(state, 0) for state in states]
        np.testing.assert_array_equal(left.features, right.features)
        np.testing.assert_array_equal(left.legal_mask, [True, True, False, True])
        self.assertEqual(left.prize_index, 0)

        state = adapter.game.new_initial_state()
        for prize, actions in [(3, [3, 0]), (2, [2, 1]), (1, [1, 2]), (0, [0, 3])]:
            if state.is_terminal():
                break
            self.assertTrue(state.is_chance_node())
            state.apply_action(prize)
            if not state.is_terminal():
                self.assertTrue(state.is_simultaneous_node())
                state.apply_actions(actions)
        self.assertTrue(state.is_terminal())
        self.assertEqual(state.returns(), [2.0, -2.0])
        self.assertEqual(adapter.terminal_payoffs(state), (4.0, -4.0))

    def test_legal_probabilities_zero_sum_normalization_and_roles(self):
        for name in INITIAL_IDS:
            adapter = game(name)
            model = ActorCritic(adapter.feature_count, adapter.action_count, (8, 8))
            for policy_id in INITIAL_IDS[name]:
                policy = InitialPolicy(name, policy_id)

                def checked_policy(decision, rng):
                    probabilities = policy.probabilities(decision)
                    self.assertAlmostEqual(probabilities.sum(), 1)
                    self.assertTrue((probabilities[~decision.legal_mask] == 0).all())
                    self.assertTrue((probabilities >= 0).all())
                    with torch.no_grad():
                        dist, _ = model(torch.from_numpy(decision.features),
                                        torch.from_numpy(decision.legal_mask))
                    self.assertTrue((dist.probs.numpy()[~decision.legal_mask] == 0).all())
                    return policy(decision, rng)

                rngs = tuple(np.random.default_rng(seed) for seed in range(3))
                episode = adapter.play((checked_policy, checked_policy), rngs[0], rngs[1:])
                self.assertEqual(episode.raw[0], -episode.raw[1])
                self.assertEqual(episode.normalized[0], episode.raw[0] / adapter.payoff_bound)
                self.assertLessEqual(abs(episode.normalized[0]), 1)
            rows, trajectories = play_batch(adapter, model, policy, 4,
                                            np.random.SeedSequence(4), collect=True)
            self.assertEqual([row["role"] for row in rows], [0, 1, 0, 1])
            for row, (steps, payoff) in zip(rows, trajectories):
                self.assertEqual(len(steps), row["learner_decisions"])
                self.assertEqual(payoff, row["normalized"])

    def test_role_average_is_antisymmetric_on_swapped_games(self):
        adapter = game("goofspiel")
        first = InitialPolicy(adapter.name, "high_card")
        second = InitialPolicy(adapter.name, "low_card")

        def play(actors):
            rngs = tuple(np.random.default_rng(seed) for seed in range(3))
            return adapter.play(actors, rngs[0], rngs[1:]).normalized

        forward, reverse = play((first, second)), play((second, first))
        first_mean = (forward[0] + reverse[1]) / 2
        second_mean = (forward[1] + reverse[0]) / 2
        self.assertEqual(first_mean, -second_mean)


class PilotTests(unittest.TestCase):
    def test_terminal_after_opponent_fold_reaches_last_learner_decision(self):
        class RaiseFirst:
            def sample(self, decision, rng):
                return 2, 0.0, 0.0

        def fold_if_legal(decision, rng):
            return 0 if decision.legal_mask[0] else 2

        rows, trajectories = play_batch(game("leduc_poker"), RaiseFirst(), fold_if_legal, 2,
                                        np.random.SeedSequence(22), collect=True)
        first_role, (steps, payoff) = rows[0], trajectories[0]
        self.assertEqual(first_role["decision_steps"], 2)
        self.assertEqual(len(steps), 1)
        self.assertEqual(first_role["raw"], 1.0)
        np.testing.assert_allclose(terminal_gae([steps[0].value], payoff, 0.9, 0.95),
                                   [1 / 13])

    def test_terminal_reward_discounts_by_learner_decision(self):
        np.testing.assert_allclose(terminal_gae([0, 0, 0], 1.0, 0.5, 1.0), [0.25, 0.5, 1.0])
        np.testing.assert_allclose(terminal_gae([0.2], -1.0, 0.9, 0.95), [-1.2])
        self.assertEqual(len(terminal_gae([], 1.0, 0.9, 0.95)), 0)

    def test_plateau_resets_on_improvement(self):
        rows = [dict(iteration=i, counters=dict(interactions=i * 10),
                     validation=dict(metrics=dict(mean_payoff=payoff)))
                for i, payoff in enumerate((0, 0, 0.3, 0.31, 0.31))]
        self.assertEqual(plateau(rows, window=1, min_improvement=0.05, patience=2),
                         dict(iteration=4, interactions=40))
        self.assertIsNone(plateau(rows, window=1, min_improvement=0.05, patience=3))
