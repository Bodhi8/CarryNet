"""Finite-difference gradient check for nanograd."""
import numpy as np
from nanograd import T, Param

rng = np.random.default_rng(0)


def loss_fn(W1, W2, b, x):
    h = (x.mm(W1) + b).tanh()
    o = h.mm(W2).softplus()
    s = (o * o).mean() + (o.exp().col(0)).sum() * 1e-3 + T.cat([h, o]).sq().mean()
    return s


W1 = Param(rng.normal(0, 0.5, (4, 5)))
W2 = Param(rng.normal(0, 0.5, (5, 3)))
b = Param(rng.normal(0, 0.5, (1, 5)))
x = T(rng.normal(0, 1, (7, 4)))

L = loss_fn(W1, W2, b, x)
L.backward()

ok = True
for P in (W1, W2, b):
    num = np.zeros_like(P.v)
    eps = 1e-6
    it = np.nditer(P.v, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        old = P.v[idx]
        P.v[idx] = old + eps
        lp = loss_fn(W1, W2, b, x).v.item()
        P.v[idx] = old - eps
        lm = loss_fn(W1, W2, b, x).v.item()
        P.v[idx] = old
        num[idx] = (lp - lm) / (2 * eps)
        it.iternext()
    err = np.abs(num - P.g).max() / (np.abs(num).max() + 1e-9)
    print(f"max rel err {err:.2e}")
    ok = ok and err < 1e-5
print("GRADCHECK", "PASS" if ok else "FAIL")
