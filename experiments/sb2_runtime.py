"""Import unmodified Stable-Baselines 2.10.2 in a dedicated Python process."""
import sys
from types import ModuleType
from unittest.mock import patch

import gym
import tensorflow as tensorflow


def load_backend():
    if gym.__version__ != "0.19.0":
        raise RuntimeError("Use Gym 0.19.0 in the isolated PPO1 environment")
    if tensorflow.__version__.startswith("1.15."):
        import stable_baselines as sb
    elif tensorflow.__version__ == "2.15.0":
        import tf_slim
        tf = tensorflow.compat.v1
        tf.disable_v2_behavior()
        # DQN and DDPG import contrib at package initialization. PPO1/MlpPolicy
        # uses only TF1 operations. Leave the installed wheel untouched.
        contrib = ModuleType("tensorflow.contrib")
        contrib.layers = tf_slim
        aliases = {"tensorflow": tf, "tensorflow.contrib": contrib,
                   "tensorflow.contrib.layers": tf_slim}
        previous = {k: sys.modules.get(k) for k in aliases}
        try:
            sys.modules.update(aliases)
            with patch.object(tf, "contrib", contrib, create=True):
                import stable_baselines as sb
        finally:
            for key, module in previous.items():
                if module is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = module
    else:
        raise RuntimeError("Expected TensorFlow 1.15.x or 2.15.0 (compat.v1)")
    if sb.__version__ != "2.10.2" or not hasattr(sb, "PPO1"):
        raise RuntimeError("Stable-Baselines 2.10.2 with MPI required")
    return sb
