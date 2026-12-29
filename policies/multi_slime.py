"""Frozen CPU actors. No training algorithms or TensorFlow in inference."""
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from slimevolleygym.slimevolley import BaselinePolicy, SlimeVolleyEnv

METHODS = ("ppo", "cma", "ga-selfplay", "cma-selfplay", "ppo-selfplay")
ZOO = {
    "cma": "cmaes/slimevolley.cma.64.96.best.json",
    "ga-selfplay": "ga_sp/ga.json",
    "cma-selfplay": "cmaes_sp/slimevolley.cma.16.384.best.json",
    "ppo": "ppo/best_model.zip",
    "ppo-selfplay": "ppo_sp/history_00000144.zip",
}


class Actor:
    def __init__(self, kind, layers=()):
        self.kind = kind
        self.layers = []
        h = hashlib.sha256(kind.encode())
        for w, b in layers:
            if not np.isfinite(w).all() or not np.isfinite(b).all():
                raise ValueError("Nonfinite actor")
            pair = []
            for x in (w, b):
                value = np.frombuffer(x.tobytes(), dtype=x.dtype).reshape(x.shape)
                h.update(str((value.dtype, value.shape)).encode())
                h.update(value.tobytes())
                pair.append(value)
            self.layers.append(tuple(pair))
        self.layers = tuple(self.layers)
        self.policy_hash = h.hexdigest()
        self.reset(0)

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)
        if self.kind == "rnn":
            self.rnn = BaselinePolicy()

    def output(self, observation):
        x = np.asarray(observation, dtype=self.layers[0][0].dtype)
        for i, (w, b) in enumerate(self.layers):
            if self.kind == "bernoulli":
                # Avoid spurious Accelerate float32 GEMV flags on macOS.
                x = np.einsum("i,ij->j", x, w) + b
                if not np.isfinite(x).all():
                    raise FloatingPointError("Invalid actor activation")
            else:
                x = x @ w + b
            if self.kind == "tanh" or i < 2:
                x = np.tanh(x)
        return x if self.kind == "tanh" else 1 / (1 + np.exp(-np.clip(x, -80, 80)))

    def act(self, observation, deterministic=True, rng=None):
        rng = self.rng if rng is None else rng
        if self.kind == "rnn":
            return np.asarray(self.rnn.predict(observation), dtype=np.int8)
        if self.kind == "random":
            return np.asarray(SlimeVolleyEnv.action_table[rng.integers(6)], dtype=np.int8)
        if self.kind == "bits":
            return rng.integers(2, size=3, dtype=np.int8)
        x = self.output(observation)
        if self.kind == "tanh":
            return (x > 0).astype(np.int8)
        return (x > (.5 if deterministic else rng.random(3))).astype(np.int8)


def mlp(params, method):
    width = 10 if method == "ga-selfplay" else 20
    params = np.asarray(params, dtype=np.float64)
    layers = []
    for a, b in ((12, width), (width, width), (width, 3)):
        layers.append((params[:a*b].reshape(a, b), params[a*b:(a+1)*b]))
        params = params[(a+1)*b:]
        if layers[-1][1].shape != (b,):
            raise ValueError("Missing bias")
    if params.size:
        raise ValueError("Wrong MLP parameter count")
    return Actor("tanh", layers)


def frozen(model):
    state = model.policy.state_dict()
    names = ("mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net")
    return Actor("bernoulli", [(state[k+".weight"].cpu().numpy().T, state[k+".bias"].cpu().numpy())
                               for k in names])


def load_policy(path, algorithm, metadata=None):
    path = Path(path)
    if algorithm == "rainbow":
        from algorithms.multi_rainbow import load
        actor = load(path)
    elif algorithm not in METHODS:
        raise ValueError(algorithm)
    elif not algorithm.startswith("ppo"):
        actor = mlp(json.loads(path.read_text())[0], algorithm)
    elif (metadata or {}).get("format") == "ppo1":
        with zipfile.ZipFile(path) as z, np.load(io.BytesIO(z.read("parameters"))) as p:
            actor = Actor("bernoulli", [(p[f"model/{k}/w:0"], p[f"model/{k}/b:0"])
                                        for k in ("pi_fc0", "pi_fc1", "pi")])
    else:
        from algorithms.sb3_ppo import SlimePPO
        actor = frozen(SlimePPO.load(path, device="cpu"))
    if (metadata or {}).get("policy_hash", actor.policy_hash) != actor.policy_hash:
        raise ValueError(f"Actor hash mismatch: {path}")
    return actor


PUBLIC_HASHES = {
    "ppo": "a1aed108d545892d5f3faccaec1e6a37badc4b801f97f789e0f04394160ffbf8",
    "ppo-selfplay": "ed4e277cfad052eec4f18a5b2351458d02daae353760ee3439f53306ac889009",
    "cma": "3523cca6459ea6a979b98b19de8466eba8d5d1318ce6fa71f8f7cd084f38ce9b",
    "cma-selfplay": "4a14eb3ccd8bd32b9103883f98544763c922ea20a66ee898be01b0c6b36216b9",
    "ga-selfplay": "b8e35984df5b93236fae7c68a793efb13d13f33d9a8be1d28ba15c41eb35807c",
}


def public(upstream, method):
    path = Path(upstream) / "zoo" / ZOO[method]
    if hashlib.sha256(path.read_bytes()).hexdigest() != PUBLIC_HASHES[method]:
        raise ValueError("Unexpected public model")
    return load_policy(path, method, {"format": "ppo1"})
