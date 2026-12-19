"""Immutable trees with root depth zero, serialized as nested JSON arrays."""
import numpy as np

from games.leduc import FEATURES


def divide(a, b):
    return a / np.where(np.abs(b) < 1e-8, 1., b)


OPS = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": divide,
       "min": np.minimum, "max": np.maximum, "neg": np.negative}


def grow(rng, depth, full=False, minimum=0):
    if depth == 0 or (not full and minimum <= 0 and rng.random() < .45):
        name = rng.choice((*FEATURES, None))
        return name if name else rng.uniform(-1, 1)
    op = rng.choice(tuple(OPS))
    return (op, *(grow(rng, depth-1, full, minimum-1) for _ in range(1 if op == "neg" else 2)))


def paths(tree, path=()):
    yield path
    if isinstance(tree, tuple):
        for i in range(1, len(tree)):
            yield from paths(tree[i], path+(i,))


def depth(tree):
    return max(map(len, paths(tree)))


def replace(tree, path, branch):
    if not path:
        return branch
    i = path[0]
    return tree[:i] + (replace(tree[i], path[1:], branch),) + tree[i+1:]


def offspring(rng, parent, mate, limit):
    for _ in range(8):
        action = rng.randrange(3)
        tree = parent[action]
        path = rng.choice(list(paths(tree)))
        if mate is None:
            branch = grow(rng, rng.randint(0, 3))
        else:
            branch = mate[action]
            for index in rng.choice(list(paths(branch))):
                branch = branch[index]
        changed = replace(tree, path, branch)
        if depth(changed) <= limit:
            return parent[:action] + (changed,) + parent[action+1:]
    return parent


def score(tree, x):
    if isinstance(tree, str):
        return x[FEATURES.index(tree)]
    if isinstance(tree, tuple):
        value = OPS[tree[0]](*(score(t, x) for t in tree[1:]))
    else:
        value = float(tree)
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite tree value")
    return np.clip(value, -100, 100)
