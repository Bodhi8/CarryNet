"""
carry2.py — CARRY-Net, two-stage estimator.

Stage A ("invert the pricing map"): per-day weighted least squares through the
  arbitrage-consistent carry decoder. Given global (kappa, gamma), the states
  (s_t, delta_t) enter the smooth curve LINEARLY, so each day is a 2-parameter
  OLS; full-carry-clipped tenors are masked (they are uninformative about
  delta beyond an inequality). Global (kappa, gamma) are re-estimated from
  stacked residuals; alternate to convergence.

Stage B ("structure-constrained neural dynamics"): a deterministic GRU-style
  filter over latent inventory i_t and context u_t, with the Working layer
  delta = g_theta(i) (architecturally monotone-decreasing convex) and a spot
  drift head. Trained by direct multi-horizon forecasting: teacher-forced
  filtering over a window, then a 20-step self-fed rollout, MSE on (s, delta)
  paths + an anchoring loss (g(i_t) - delta_t)^2.

Forecast: roll dynamics -> (s_hat, delta_hat) at t+h -> decode the curve with
  the carry map + full-carry projection (admissible BY CONSTRUCTION).
"""
import time
import numpy as np

from nanograd import T, Param, Linear, MLP, Adam
from datagen import simulate, fourier_feats, TAUS, R, W_STORE

M = len(TAUS)
TAU = TAUS.copy()
CBAR = R + W_STORE          # net carry treated as observed (r, w known)


def b_load(tau, kappa):
    return (1.0 - np.exp(-kappa * tau)) / kappa


# ======================================================================
#  Stage A — invert the arbitrage-consistent pricing map
# ======================================================================
def _fit_states_vec(y, dphi, gamma, kappa, mask):
    """Vectorized per-day 2-parameter OLS (s_t, delta_t) on masked tenors."""
    B = b_load(TAU, kappa)
    tgt = y - CBAR * TAU[None, :] - dphi @ gamma        # (T,M)
    mk = mask.astype(float)
    nb = -B[None, :]
    A11 = mk.sum(1)
    A12 = (mk * nb).sum(1)
    A22 = (mk * nb * nb).sum(1)
    b1 = (mk * tgt).sum(1)
    b2 = (mk * nb * tgt).sum(1)
    det = A11 * A22 - A12 ** 2
    det = np.where(np.abs(det) < 1e-9, 1e-9, det)
    s = (A22 * b1 - A12 * b2) / det
    d = (A11 * b2 - A12 * b1) / det
    return s, d


def _concentrated_gamma(y, dphi, kappa, mask):
    """Frisch-Waugh: eliminate per-day states exactly, solve gamma in closed
    form. For fixed kappa the problem is jointly linear in (s_t, d_t, gamma);
    concentrating out the per-day states gives
        min_gamma  sum_t || M_t (y*_t - D_t gamma) ||^2,
    where M_t = I - X_t (X_t'X_t)^{-1} X_t' with X_t = [1, -B] on the day's
    unclipped tenors. Exact -- no alternation stall."""
    B = b_load(TAU, kappa)
    A = np.zeros((4, 4)); rhs = np.zeros(4); sse_base = 0.0
    for t in range(len(y)):
        mk = mask[t]
        if mk.sum() < 2:
            continue
        X = np.column_stack([np.ones(int(mk.sum())), -B[mk]])
        Q, _ = np.linalg.qr(X)
        D = dphi[t, mk]                       # (m,4)
        ystar = y[t, mk] - CBAR * TAU[mk]
        MD = D - Q @ (Q.T @ D)
        My = ystar - Q @ (Q.T @ ystar)
        A += MD.T @ MD
        rhs += MD.T @ My
        sse_base += My @ My
    gamma = np.linalg.solve(A + 1e-10 * np.eye(4), rhs)
    sse = sse_base - rhs @ gamma              # concentrated SSE at optimum
    return gamma, float(sse)


def stage_a(y, dphi):
    """Exact two-block estimator. Returns s, delta, kappa, gamma, rmse, mask."""
    Tn = len(y)
    spread = np.diff(y, axis=1)
    capd = CBAR * np.diff(TAU)
    at_cap = spread > (capd[None, :] - 0.012)   # conservative: 3-sigma of
    mask = np.ones((Tn, M), dtype=bool)          # spread noise; masking an
    mask[:, 1:] &= ~at_cap                       # unclipped point is harmless
    thin = mask.sum(1) < 2
    # profile kappa on the concentrated SSE (coarse then fine grid)
    ks = np.linspace(0.6, 2.6, 21)
    sses = [_concentrated_gamma(y, dphi, k, mask)[1] for k in ks]
    k0 = ks[int(np.argmin(sses))]
    ks2 = np.linspace(max(0.4, k0 - 0.12), k0 + 0.12, 13)
    sses2 = [_concentrated_gamma(y, dphi, k, mask)[1] for k in ks2]
    kappa = float(ks2[int(np.argmin(sses2))])
    gamma, _ = _concentrated_gamma(y, dphi, kappa, mask)
    s, d = _fit_states_vec(y, dphi, gamma, kappa, mask)
    # thin (fully-clipped) days: delta unidentified from the curve; carry it
    # over by interpolation from adjacent identified days, refit s from the
    # (never-clipped) front tenor
    if thin.any():
        idx = np.arange(Tn)
        d[thin] = np.minimum(np.interp(idx[thin], idx[~thin], d[~thin]),
                             0.02)   # carry-bound imputation: full carry
                                     # implies delta near its lower range
        B0 = b_load(TAU[0], kappa)
        s[thin] = (y[thin, 0] - CBAR * TAU[0] + d[thin] * B0
                   - dphi[thin, 0] @ gamma)
    B = b_load(TAU, kappa)
    fit = s[:, None] + CBAR * TAU[None, :] - np.outer(d, B) + dphi @ gamma
    fit = project_full_carry_np(fit)
    rmse = float(np.sqrt(((fit - y) ** 2).mean()))
    return s, d, kappa, gamma, rmse, mask


def project_full_carry_np(logF):
    out = logF.copy()
    for j in range(1, M):
        cap = out[:, j - 1] + (CBAR + 0.002) * (TAU[j] - TAU[j - 1])
        out[:, j] = np.minimum(out[:, j], cap)
    return out


def decode_curve_np(s, d, kappa, gamma, dphi_t):
    """Numpy decoder + full-carry projection for a single day."""
    raw = s + CBAR * TAU - d * b_load(TAU, kappa) + dphi_t @ gamma
    out = raw.copy()
    for j in range(1, M):
        cap = out[j - 1] + (CBAR + 0.002) * (TAU[j] - TAU[j - 1])
        out[j] = min(out[j], cap)
    return out


# ======================================================================
#  Working layer (unchanged: architecturally decreasing & convex)
# ======================================================================
class WorkingLayer:
    def __init__(self, rng, K=4):
        self.K = K
        self.rw = Param(rng.normal(-0.7, 0.3, (1, K)))
        self.rb = Param(rng.normal(0.0, 0.3, (1, K)))
        self.h = Param(rng.normal(0.0, 0.5, (1, K)))
        self.th0 = Param(np.array([[-0.02]]))

    def __call__(self, i: T) -> T:
        w = self.rw.softplus() * (1.0 / self.K)
        b = self.rb.softplus()
        z = (-(i * b) + self.h).softplus()
        return (z * w).mm(T(np.ones((self.K, 1)))) + self.th0

    def np_eval(self, i):
        sp = lambda x: np.log1p(np.exp(np.minimum(x, 30)))
        w = sp(self.rw.v) / self.K
        b = sp(self.rb.v)
        z = sp(-(np.asarray(i).reshape(-1, 1) * b) + self.h.v)
        return (z * w).sum(1) + self.th0.v.item()

    def params(self):
        return [self.rw, self.rb, self.h, self.th0]


# ======================================================================
#  Stage B — structure-constrained neural dynamics on (s, delta)
# ======================================================================
class CarryDyn:
    """Filter state (i_t, u_t) driven by observations o_t = [ds_t, delta_t, x_t].

    Rollout dynamics (the forecasting model) are STRUCTURED:
        delta_{h+1} = delta_h + kappa_p * DT * (g(i_h) - delta_h)
                      + 0.01 * tanh(m_d(u, x))          [OU pull to Working curve]
        i_{h+1}     = i_h + 0.1 * tanh(m_i(i, u, x))     [inventory flow]
        s_{h+1}     = s_h + 0.01 * tanh(m_s(delta, u, x))[risk-premium drift]
    with g the architecturally monotone-decreasing convex Working layer.
    delta rollouts START at the observed curve-implied delta_t, so short-
    horizon forecasts inherit the measurement, and revert toward g(i) --
    exactly the theory-of-storage mechanism."""
    I_DIM, U_DIM = 1, 6
    Z = I_DIM + U_DIM
    DT = 1.0 / 252.0

    def __init__(self, seed=0, hidden=32):
        rng = np.random.default_rng(seed)
        F = 4
        din = 2 + F + self.Z          # [ds, delta, x, i, u]
        self.cell = Linear(rng, din, hidden)
        self.head_i = Linear(rng, hidden, 1, 0.2)
        self.head_u = Linear(rng, hidden, self.U_DIM, 0.3)
        self.head_g = Linear(rng, hidden, self.U_DIM, 0.3)
        self.m_i = MLP(rng, [self.Z + 4, hidden, 1], 0.3)     # inventory flow
        self.kp = Param(np.array([[0.0]]))    # sigmoid*3 -> OU pull in (0,3)
        self.a_s = Param(np.array([[0.15]]))  # spot drift intercept (per yr)
        self.b_s = Param(np.array([[-0.8]]))  # spot drift loading on delta
        self.working = WorkingLayer(rng)

    # ---- filtering (teacher-forced on observations) ----
    def step(self, i, u, ds, dlt, x):
        inp = T.cat([T(np.array([[ds, dlt]])), T(x.reshape(1, -1)), i, u])
        h = (inp.mm(self.cell.W) + self.cell.b).tanh()
        i2 = i + self.head_i(h)
        g = self.head_g(h).sigmoid()
        u2 = u * (1.0 - g) + g * self.head_u(h).tanh()
        return i2, u2

    # ---- structured rollout (fully differentiable) ----
    def roll(self, i, u, dlt, s, x):
        """One forecast step. i,u,dlt,s are tensors; x is the (known) future
        calendar feature vector. Returns (i', u, dlt', s')."""
        xt = T(x.reshape(1, -1))
        kpp = self.kp.sigmoid() * 3.0                   # OU pull (per year)
        tgt = self.working(i)                           # Working-curve target
        d2 = dlt + kpp * (tgt - dlt) * self.DT          # theory-of-storage OU
        i2 = i + self.m_i(T.cat([i, u, xt])).tanh() * 0.02  # neural inventory
        # (bounded at +-0.02/day ~ physical inventory-flow scale)
        s2 = s + (self.a_s + self.b_s * dlt) * self.DT  # risk-premium drift,
        return i2, u, d2, s2                            # linear in delta

    def params(self):
        return (self.cell.params() + self.head_i.params()
                + self.head_u.params() + self.head_g.params()
                + self.m_i.params() + [self.kp, self.a_s, self.b_s]
                + self.working.params())


# ======================================================================
#  Schwartz-style linear twin (Stage A states + OU/AR(1) dynamics)
# ======================================================================
def fit_linear_twin(s, d, T_train):
    """AR(1) for delta, drift-from-delta for s (discrete Schwartz-97)."""
    dd = d[:T_train]
    X = np.column_stack([np.ones(T_train - 1), dd[:-1]])
    ar_d, *_ = np.linalg.lstsq(X, dd[1:], rcond=None)
    ds = np.diff(s[:T_train])
    Xs = np.column_stack([np.ones(T_train - 1), dd[:-1]])
    ar_s, *_ = np.linalg.lstsq(Xs, ds, rcond=None)
    return ar_d, ar_s


def forecast_linear_twin(lin, s0, d0, H):
    ar_d, ar_s = lin
    s, d = s0, d0
    for _ in range(H):
        s = s + ar_s[0] + ar_s[1] * d
        d = ar_d[0] + ar_d[1] * d
    return s, d


# ======================================================================
#  GRU-Seq2Seq baseline (unstructured, same training protocol)
# ======================================================================
class GruDirect:
    Z = 8

    def __init__(self, seed=0, hidden=32):
        rng = np.random.default_rng(seed)
        F = 4
        din = M + F + self.Z
        self.cell = Linear(rng, din, hidden)
        self.head_z = Linear(rng, hidden, self.Z, 0.3)
        self.head_g = Linear(rng, hidden, self.Z, 0.3)
        self.dec = MLP(rng, [self.Z + F, hidden, M], 0.4)

    def step(self, z, yobs, x):
        inp = T.cat([T(yobs.reshape(1, -1)), T(x.reshape(1, -1)), z])
        h = (inp.mm(self.cell.W) + self.cell.b).tanh()
        g = self.head_g(h).sigmoid()
        return z * (1.0 - g) + g * self.head_z(h).tanh()

    def decode(self, z, x):
        return self.dec(T.cat([z, T(x.reshape(1, -1))]))

    def params(self):
        return (self.cell.params() + self.head_z.params()
                + self.head_g.params() + self.dec.params())


def train_gru_direct(model, y, phi, T_train, epochs, lr=3e-3, Lf=44, H=20,
                     log=print, ep0=0, total_ep=40):
    ybar = y[:T_train].mean(0)
    opt = Adam(model.params(), lr=lr)
    n_anchor = (T_train - Lf - H) // H
    for ep in range(ep0, ep0 + epochs):
        rng = np.random.default_rng(900 + ep)
        opt.lr = lr if ep < int(0.75 * total_ep) else lr / 3
        t0 = time.time(); tot = 0.0
        starts = rng.integers(0, T_train - Lf - H, size=n_anchor)
        for a in starts:
            z = T(np.zeros((1, model.Z)))
            loss = T(0.0)
            for t in range(a, a + Lf):
                z = model.step(z, y[t] - ybar, phi[t])
            zz = z
            for h in range(1, H + 1):
                t = a + Lf - 1 + h
                yh = model.decode(zz, phi[t]) + T((ybar).reshape(1, -1))
                w = 1.0 if h in (1, 5, 20) else 0.15
                loss = loss + ((yh - T(y[t].reshape(1, -1))).sq().sum()
                               * (w / H))
                zz = model.step(zz, yh.v.ravel() - ybar, phi[t])
            opt.zero(); loss.backward(); opt.step()
            tot += loss.v.item()
        log(f"[gru2] epoch {ep+1}/{total_ep} loss {tot/len(starts):9.4f} "
            f"({time.time()-t0:.1f}s)", flush=True)
    return ybar, opt


def filter_gru_direct(model, y, ybar, phi):
    Tn = len(y)
    Zs = np.zeros((Tn, model.Z))
    z = T(np.zeros((1, model.Z)))
    for t in range(Tn):
        z = model.step(z, y[t] - ybar, phi[t])
        Zs[t] = z.v.ravel()
        z = T(z.v.copy())
    return Zs


def forecast_gru_direct(model, z0, ybar, phi_path, H):
    z = T(z0.reshape(1, -1))
    for h in range(H):
        yh = model.decode(z, phi_path[h]).v.ravel() + ybar
        z = model.step(z, yh - ybar, phi_path[h])
    return yh
