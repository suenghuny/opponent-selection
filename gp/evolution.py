"""Matched soft-policy evolution. Diagnostics have a separate random stream."""
from hashlib import sha256
import random
from time import perf_counter

import numpy as np

from gp.policy import probabilities
from gp.trees import depth, grow, offspring, paths


def initialize(seed, cfg):
    rng = random.Random(seed)
    result = []
    for i in range(cfg["population"]):
        limit = 2 + (i//2) % 3
        result.append(tuple(grow(rng, limit, full=i % 2 == 0, minimum=2) for _ in range(3)))
    rng.shuffle(result)
    return result


def winner(indices, scores):
    return max(indices, key=lambda i: (scores[i], -i))


def breed(population, fitness, cfg, rng):
    order = sorted(range(len(population)), key=lambda i: (-fitness[i], i))
    children = [population[i] for i in order[:cfg["elites"]]]

    def tournament():
        ids = rng.sample(range(len(population)), cfg["tournament"])
        return population[winner(ids, fitness)]

    while len(children) < len(population):
        parent = tournament()
        mate = tournament() if rng.random() < cfg["crossover"] else None
        children.append(offspring(rng, parent, mate, cfg["max_depth"]))
    return children


def diagnostics(train, target, cfg, seed):
    i, j = np.triu_indices(len(train), 1)
    a, b = train[i]-train[j], target[i]-target[j]
    x = np.where(abs(a) <= 1e-9, 0, np.sign(a))
    y = np.where(abs(b) <= 1e-9, 0, np.sign(b))
    denom = np.sqrt(np.count_nonzero(x)*np.count_nonzero(y))
    rng = random.Random(seed)
    draws = [rng.sample(range(len(train)), cfg["tournament"]) for _ in range(100)]
    return dict(rank_agreement=float(np.mean(x[y != 0] == y[y != 0])) if y.any() else None,
                kendall_tau_b=float(np.sum(x*y)/denom) if denom else None,
                mean_gap_error=float(abs(a-b).mean()), max_gap_error=float(abs(a-b).max()),
                tournament_agreement=sum(winner(d, train) == winner(d, target) for d in draws)/len(draws))


def evolve(game, coeff, weights, seed, cfg, optimum, state=None, checkpoint=None):
    """State is checkpointed after scoring each generation, before breeding."""
    support = np.flatnonzero(weights)
    active = coeff[:, support]
    p = weights[support]

    def payoffs(individual, matrix, hard=False):
        reach = game.realization(probabilities(individual, game, hard))
        return np.einsum("i,ij->j", reach, matrix)

    started = perf_counter()
    if state is None:
        population = initialize(seed, cfg)
        state = dict(population=population, cache={}, history=[], training_seconds=0.,
                     diagnostic_seconds=0., diagnostic_payoff_evals=0, champions=[],
                     initial_hash=sha256(repr(population).encode()).hexdigest())
    cache = state["cache"]
    for gen in range(len(state["history"]), cfg["generations"]+1):
        population = state["population"]
        if gen:
            population = breed(population, state["fitness"], cfg, random.Random((seed << 32)+gen))
        for ind in population:
            if ind not in cache:
                cache[ind] = float(payoffs(ind, active) @ p)
        fitness = np.array([cache[ind] for ind in population])
        top = population[int(fitness.argmax())]
        if not gen or cache[top] > cache[state["champion"]]:
            state["champion"] = top
        champion = state["champion"]
        state.update(population=population, fitness=fitness.tolist())
        state["champions"].append(champion)
        state["training_seconds"] += perf_counter()-started
        started = perf_counter()
        row = dict(generation=gen, train_fitness=cache[champion], mean_fitness=float(fitness.mean()),
                   cache_misses=len(cache), training_payoff_evals=len(cache)*len(support),
                   training_seconds=state["training_seconds"])
        if gen % cfg["diagnostic_interval"] == 0 or gen == cfg["generations"]:
            target = np.array([payoffs(ind, coeff).mean() for ind in population])
            row.update(diagnostics(fitness, target, cfg, seed*1000003+gen))
            row["champion_target"] = float(target[population.index(champion)])
            state["diagnostic_payoff_evals"] += len(population)*len(weights)
        else:
            row["champion_target"] = float(payoffs(champion, coeff).mean())
            state["diagnostic_payoff_evals"] += len(weights)
        state["diagnostic_seconds"] += perf_counter()-started
        row.update(diagnostic_seconds=state["diagnostic_seconds"],
                   diagnostic_payoff_evals=state["diagnostic_payoff_evals"])
        state["history"].append(row)
        if checkpoint:
            checkpoint(state)
        started = perf_counter()
    champion = state["champion"]
    result = dict(state["history"][-1], initial_hash=state["initial_hash"],
                  tree_sizes=[sum(1 for _ in paths(t)) for t in champion],
                  tree_depths=[depth(t) for t in champion], final_payoff_evals=2*len(weights))
    for mode in ("soft", "hard"):
        target = float(payoffs(champion, coeff, mode == "hard").mean())
        if target > optimum+1e-9:
            raise ValueError("Champion exceeds validated best response")
        result["target_payoff_"+mode] = target
        result["target_regret_"+mode] = max(0., optimum-target)
    result["final_seconds"] = perf_counter()-started
    return result, state
