"""Shared 32-direction row basis V plus each worker's coefficients; reports what is lost."""

import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

d, out = sys.argv[1:]
w = [np.load(f"{d}/deltas_w{i}.npy", mmap_mode="r") for i in range(4)]


def layer(li):
    x = [np.asarray(a[li]) for a in w]
    y = x[0] @ np.random.default_rng(li).standard_normal((12288, 64)).astype(np.float32)
    u, _ = np.linalg.qr(x[0] @ (x[0].T @ y))
    v = np.linalg.svd(u.T @ x[0], full_matrices=False)[2][:32]
    c = [a @ v.T for a in x]
    err = [float(np.linalg.norm(a - b @ v) / np.linalg.norm(a)) for a, b in zip(x, c)]
    return v, np.stack(c), err


with ThreadPoolExecutor(4) as p:
    r = list(p.map(layer, range(36)))
e = np.array([x[2] for x in r])
print("largest relative loss per worker", e.max(0))
np.savez(out, v=np.stack([x[0] for x in r]), c=np.stack([x[1] for x in r]))
