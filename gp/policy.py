import numpy as np

from gp.trees import score


def probabilities(individual, game, hard=False):
    logits = np.empty(game.mask.shape)
    for i, tree in enumerate(individual):
        logits[:, i] = score(tree, game.x)
    logits[~game.mask] = -np.inf
    if hard:
        return np.eye(3)[logits.argmax(axis=1)]
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)
