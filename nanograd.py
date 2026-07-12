"""
nanograd.py — a minimal, vectorized reverse-mode automatic differentiation
engine in pure NumPy. Written to support the CARRY-Net reference
implementation without any deep-learning framework dependency.

All tensors are 2-D float64 arrays of shape (batch, dim). Scalars are (1,1).
"""
from __future__ import annotations
import numpy as np


def _sts(grad: np.ndarray, shape: tuple) -> np.ndarray:
    """Sum gradient down to `shape` (undo NumPy broadcasting)."""
    if grad.shape == shape:
        return grad
    # sum leading extra axes
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for ax, (g, s) in enumerate(zip(grad.shape, shape)):
        if s == 1 and g != 1:
            grad = grad.sum(axis=ax, keepdims=True)
    return grad


class T:
    """A node in the computation graph."""
    __slots__ = ("v", "g", "rg", "_prev", "_bw")

    def __init__(self, v, rg=False, _prev=(), _bw=None):
        self.v = np.asarray(v, dtype=np.float64)
        if self.v.ndim == 0:
            self.v = self.v.reshape(1, 1)
        elif self.v.ndim == 1:
            self.v = self.v.reshape(1, -1)
        self.g = None
        self.rg = rg            # requires grad
        self._prev = _prev      # parent nodes
        self._bw = _bw          # backward closure

    # ---------------- basic arithmetic ----------------
    def __add__(self, o):
        o = o if isinstance(o, T) else T(o)
        out = T(self.v + o.v, rg=self.rg or o.rg, _prev=(self, o))
        def bw():
            if self.rg: self.g += _sts(out.g, self.v.shape)
            if o.rg:    o.g += _sts(out.g, o.v.shape)
        out._bw = bw
        return out

    def __mul__(self, o):
        o = o if isinstance(o, T) else T(o)
        out = T(self.v * o.v, rg=self.rg or o.rg, _prev=(self, o))
        def bw():
            if self.rg: self.g += _sts(out.g * o.v, self.v.shape)
            if o.rg:    o.g += _sts(out.g * self.v, o.v.shape)
        out._bw = bw
        return out

    def __neg__(self):
        return self * (-1.0)

    def __sub__(self, o):
        o = o if isinstance(o, T) else T(o)
        return self + (-o)

    def __rsub__(self, o):
        return T(o) + (-self)

    __radd__ = __add__
    __rmul__ = __mul__

    def pow(self, p: float):
        out = T(self.v ** p, rg=self.rg, _prev=(self,))
        def bw():
            if self.rg: self.g += _sts(out.g * p * (self.v ** (p - 1)), self.v.shape)
        out._bw = bw
        return out

    def sq(self):
        return self.pow(2.0)

    def mm(self, o: "T"):
        out = T(self.v @ o.v, rg=self.rg or o.rg, _prev=(self, o))
        def bw():
            if self.rg: self.g += out.g @ o.v.T
            if o.rg:    o.g += self.v.T @ out.g
        out._bw = bw
        return out

    # ---------------- nonlinearities ----------------
    def tanh(self):
        t = np.tanh(self.v)
        out = T(t, rg=self.rg, _prev=(self,))
        def bw():
            if self.rg: self.g += out.g * (1.0 - t * t)
        out._bw = bw
        return out

    def sigmoid(self):
        s = 1.0 / (1.0 + np.exp(-np.clip(self.v, -35, 35)))
        out = T(s, rg=self.rg, _prev=(self,))
        def bw():
            if self.rg: self.g += out.g * s * (1.0 - s)
        out._bw = bw
        return out

    def softplus(self):
        x = self.v
        sp = np.where(x > 30, x, np.log1p(np.exp(np.minimum(x, 30))))
        out = T(sp, rg=self.rg, _prev=(self,))
        def bw():
            if self.rg:
                sig = 1.0 / (1.0 + np.exp(-np.clip(x, -35, 35)))
                self.g += out.g * sig
        out._bw = bw
        return out

    def exp(self):
        e = np.exp(np.clip(self.v, -60, 60))
        out = T(e, rg=self.rg, _prev=(self,))
        def bw():
            if self.rg: self.g += out.g * e
        out._bw = bw
        return out

    def log(self):
        out = T(np.log(np.maximum(self.v, 1e-12)), rg=self.rg, _prev=(self,))
        def bw():
            if self.rg: self.g += out.g / np.maximum(self.v, 1e-12)
        out._bw = bw
        return out

    def relu(self):
        m = (self.v > 0).astype(np.float64)
        out = T(self.v * m, rg=self.rg, _prev=(self,))
        def bw():
            if self.rg: self.g += out.g * m
        out._bw = bw
        return out

    # ---------------- reductions & shaping ----------------
    def sum(self):
        out = T(self.v.sum().reshape(1, 1), rg=self.rg, _prev=(self,))
        def bw():
            if self.rg: self.g += out.g * np.ones_like(self.v)
        out._bw = bw
        return out

    def mean(self):
        n = self.v.size
        return self.sum() * (1.0 / n)

    @staticmethod
    def cat(ts, axis=1):
        ts = [t if isinstance(t, T) else T(t) for t in ts]
        vals = [t.v for t in ts]
        out = T(np.concatenate(vals, axis=axis), rg=any(t.rg for t in ts), _prev=tuple(ts))
        sizes = [v.shape[axis] for v in vals]
        def bw():
            idx = 0
            for t, s in zip(ts, sizes):
                if t.rg:
                    sl = [slice(None), slice(None)]
                    sl[axis] = slice(idx, idx + s)
                    t.g += out.g[tuple(sl)]
                idx += s
        out._bw = bw
        return out

    def col(self, j):
        """Select a single column j -> shape (B,1)."""
        out = T(self.v[:, j:j + 1], rg=self.rg, _prev=(self,))
        def bw():
            if self.rg:
                gg = np.zeros_like(self.v)
                gg[:, j:j + 1] = out.g
                self.g += gg
        out._bw = bw
        return out

    def row(self, j):
        """Select a single row j -> shape (1,D)."""
        out = T(self.v[j:j + 1, :], rg=self.rg, _prev=(self,))
        def bw():
            if self.rg:
                gg = np.zeros_like(self.v)
                gg[j:j + 1, :] = out.g
                self.g += gg
        out._bw = bw
        return out

    # ---------------- autodiff driver ----------------
    def backward(self):
        topo, seen = [], set()
        def build(n):
            if id(n) in seen or not (n.rg or n._prev):
                return
            seen.add(id(n))
            for p in n._prev:
                build(p)
            topo.append(n)
        build(self)
        for n in topo:
            n.g = np.zeros_like(n.v)
        self.g = np.ones_like(self.v)
        for n in reversed(topo):
            if n._bw is not None:
                n._bw()


# ---------------- parameters, layers, optimizer ----------------
class Param(T):
    def __init__(self, v):
        super().__init__(v, rg=True)


def linear_init(rng, din, dout, scale=1.0):
    return Param(rng.normal(0, scale * np.sqrt(2.0 / (din + dout)), size=(din, dout)))


class Linear:
    def __init__(self, rng, din, dout, scale=1.0):
        self.W = linear_init(rng, din, dout, scale)
        self.b = Param(np.zeros((1, dout)))

    def __call__(self, x: T) -> T:
        return x.mm(self.W) + self.b

    def params(self):
        return [self.W, self.b]


class MLP:
    def __init__(self, rng, dims, scale=1.0):
        self.layers = [Linear(rng, a, b, scale) for a, b in zip(dims[:-1], dims[1:])]

    def __call__(self, x: T) -> T:
        for i, l in enumerate(self.layers):
            x = l(x)
            if i < len(self.layers) - 1:
                x = x.tanh()
        return x

    def params(self):
        return [p for l in self.layers for p in l.params()]


class Adam:
    def __init__(self, params, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8, clip=5.0):
        self.p = params
        self.lr, self.b1, self.b2, self.eps, self.clip = lr, b1, b2, eps, clip
        self.m = [np.zeros_like(q.v) for q in params]
        self.u = [np.zeros_like(q.v) for q in params]
        self.t = 0

    def step(self):
        self.t += 1
        # global grad-norm clip
        gn = np.sqrt(sum((q.g ** 2).sum() for q in self.p)) + 1e-12
        sc = min(1.0, self.clip / gn)
        for i, q in enumerate(self.p):
            g = q.g * sc
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.u[i] = self.b2 * self.u[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            uh = self.u[i] / (1 - self.b2 ** self.t)
            q.v -= self.lr * mh / (np.sqrt(uh) + self.eps)

    def zero(self):
        for q in self.p:
            q.g = np.zeros_like(q.v)
