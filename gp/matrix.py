"""Batched tree GP for stateless mixed strategies, one search per selection."""
import numpy as np

CONFIG = dict(population=32, generations=32, tournament=3, mutation=0.25)


def policies(trees):
    # Complete depth-two expression trees in heap order. Each terminal is
    # a vector constant with one entry per action. Internal nodes use one op.
    nodes = list(np.moveaxis(trees, -2, 0))
    for i in (2, 1, 0):
        op = nodes[i][..., :1]
        a, b = nodes[2*i+1:2*i+3]
        nodes[i] = np.where(op == 0, a+b, np.where(op == 1, a-b, a*b))
    logits = nodes[0]
    weights = np.exp(logits-logits.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


def evolve(action_values, seed):
    """Rows are B @ P @ p for each training distribution. No test inputs."""
    rng = np.random.default_rng(seed)
    runs, actions = action_values.shape
    size = CONFIG["population"]
    rows = np.arange(runs)[:, None]

    def random_trees(count):
        trees = rng.uniform(-2, 2, (count, 7, actions))
        trees[:, :3] = rng.integers(3, size=(count, 3, 1))
        return trees

    # Match initialization and variation draws across training distributions.
    population = np.broadcast_to(random_trees(size), (runs, size, 7, actions))
    subtrees = ((1, 3, 4), (2, 5, 6), (3,), (4,), (5,), (6,))
    for generation in range(CONFIG["generations"]+1):
        mixed = policies(population)
        fitness = np.einsum("rsa,ra->rs", mixed, action_values)
        best = fitness.argmax(axis=1)
        if generation == CONFIG["generations"]:
            return population[np.arange(runs), best]

        def tournament():
            draw = rng.integers(size, size=(size, CONFIG["tournament"]))
            winners = fitness[:, draw].argmax(axis=-1)
            return population[rows, draw[np.arange(size), winners]]

        children, donors = tournament(), tournament()
        mutate = rng.random(size) < CONFIG["mutation"]
        donors[:, mutate] = random_trees(mutate.sum())
        cuts = rng.integers(len(subtrees), size=size)
        for i, subtree in enumerate(subtrees):
            mask = cuts == i
            for node in subtree:
                children[:, mask, node] = donors[:, mask, node]
        children[:, 0] = population[np.arange(runs), best]
        population = children
