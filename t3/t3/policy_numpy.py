"""Инференс политики на чистом numpy (без torch): веса лежат в .npz."""
import numpy as np


class NumpyPolicy:
    def __init__(self, path):
        z = np.load(path)
        self.mean = z["obs_mean"].astype(np.float64)
        self.var = z["obs_var"].astype(np.float64)
        n = int(z["n_layers"])
        self.W = [z[f"W{i}"].astype(np.float64) for i in range(n)]
        self.b = [z[f"b{i}"].astype(np.float64) for i in range(n)]

    def __call__(self, obs):
        x = np.clip((np.asarray(obs, dtype=np.float64) - self.mean) / np.sqrt(self.var + 1e-8), -10.0, 10.0)
        for i in range(len(self.W) - 1):
            x = self.W[i] @ x + self.b[i]
            x = np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0)))   # ELU
        return self.W[-1] @ x + self.b[-1]
