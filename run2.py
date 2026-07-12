"""
run2.py — chunked runner for the two-stage CARRY-Net experiment.
  python3 run2.py dyn 12     # train CarryDyn 12 more epochs
  python3 run2.py gru2 12    # train GRU-Seq2Seq 12 more epochs
  python3 run2.py eval       # full evaluation -> metrics.json etc.
"""
import sys, json, time, pickle
import numpy as np
from nanograd import T, Param, Adam
from datagen import simulate, fourier_feats, TAUS, R, W_STORE
from carry2 import (stage_a, _fit_states_vec, b_load, project_full_carry_np,
                    decode_curve_np, CarryDyn, GruDirect, M, CBAR)
ONE12 = np.ones((1, M))

TOTAL_EP = 40
LR = 3e-3
T_TRAIN = 2200
SEED = 7
LF, HH = 44, 20

data = simulate(T=2750, seed=SEED)
y, doy = data["y"], data["doy"]
phi = fourier_feats(doy)
dphi = np.zeros((len(y), M, 4))
for t in range(len(y)):
    dm = (doy[t] + TAUS * 365.0) % 365.0
    dphi[t] = fourier_feats(dm) - fourier_feats(doy[t])[None, :]

# ---- Stage A on TRAIN ONLY (no leakage), then apply to full series ----
s_tr, d_tr, KAPPA, GAMMA, RMSE_A, _ = stage_a(y[:T_TRAIN], dphi[:T_TRAIN])
spread = np.diff(y, axis=1); capd = CBAR * np.diff(TAUS)
MASK = np.ones((len(y), M), dtype=bool)
MASK[:, 1:] &= ~(spread > (capd[None, :] - 0.012))
S_ALL, D_ALL = _fit_states_vec(y, dphi, GAMMA, KAPPA, MASK)
thin = MASK.sum(1) < 2
if thin.any():
    idx = np.arange(len(y))
    D_ALL[thin] = np.minimum(np.interp(idx[thin], idx[~thin], D_ALL[~thin]),
                             0.02)
    S_ALL[thin] = (y[thin, 0] - CBAR * TAUS[0] + D_ALL[thin]
                   * b_load(TAUS[0], KAPPA) - dphi[thin, 0] @ GAMMA)
DS_ALL = np.diff(S_ALL, prepend=S_ALL[0])
BVEC = b_load(TAUS, KAPPA).reshape(1, M)
SEAS_ALL = dphi @ GAMMA                      # (T, M) seasonal decode term
FIT_ALL = (S_ALL[:, None] + CBAR * TAUS[None, :] - np.outer(D_ALL, BVEC.ravel())
           + SEAS_ALL)                       # unprojected fitted curves


def save_ckpt(name, model, opt, ep):
    with open(f"ckpt2_{name}.pkl", "wb") as f:
        pickle.dump(dict(params=[p.v.copy() for p in model.params()],
                         m=[m.copy() for m in opt.m],
                         u=[u.copy() for u in opt.u], t=opt.t, epoch=ep), f)


def load_ckpt(name, model, opt):
    try:
        c = pickle.load(open(f"ckpt2_{name}.pkl", "rb"))
    except FileNotFoundError:
        return 0
    for p, v in zip(model.params(), c["params"]):
        p.v = v.copy()
    opt.m = [m.copy() for m in c["m"]]
    opt.u = [u.copy() for u in c["u"]]
    opt.t = c["t"]
    return c["epoch"]


def epoch_dyn(model, opt, ep, rng, lam_anchor=8.0):
    opt.lr = LR if ep < int(0.75 * TOTAL_EP) else LR / 3
    n_anchor = (T_TRAIN - LF - HH) // HH
    starts = rng.integers(0, T_TRAIN - LF - HH, size=n_anchor)
    tot = 0.0
    for a in starts:
        i = T(np.zeros((1, 1))); u = T(np.zeros((1, model.U_DIM)))
        loss = T(0.0)
        for t in range(a, a + LF):
            i, u = model.step(i, u, DS_ALL[t], D_ALL[t], phi[t])
            loss = loss + (model.working(i) - D_ALL[t]).sq() \
                   * (lam_anchor / LF)
        ii, uu = i, u
        t0_ = a + LF - 1
        dd = T(np.array([[D_ALL[t0_]]]))
        ss = T(np.array([[S_ALL[t0_]]]))
        for h in range(1, HH + 1):
            t = a + LF - 1 + h
            ii, uu, dd, ss = model.roll(ii, uu, dd, ss, phi[t])
            w = 1.0 if h in (1, 5, 20) else 0.15
            # END-TO-END anchored-curve supervision: the training loss IS the
            # evaluation metric. pred = y_{t0} + fit(z_h, t) - fit(z_{t0}, t0)
            cvec = (y[t0_] - FIT_ALL[t0_] + CBAR * TAUS + SEAS_ALL[t]
                    - y[t])                       # constants (numpy)
            e = ss * T(ONE12) - dd * T(BVEC) + T(cvec.reshape(1, -1))
            loss = loss + e.sq().sum() * (20.0 * w / HH)
        opt.zero(); loss.backward(); opt.step()
        tot += loss.v.item()
    return tot / len(starts)


def epoch_gru2(model, opt, ep, rng, ybar):
    opt.lr = LR if ep < int(0.75 * TOTAL_EP) else LR / 3
    n_anchor = (T_TRAIN - LF - HH) // HH
    starts = rng.integers(0, T_TRAIN - LF - HH, size=n_anchor)
    tot = 0.0
    for a in starts:
        z = T(np.zeros((1, model.Z)))
        loss = T(0.0)
        for t in range(a, a + LF):
            z = model.step(z, y[t] - ybar, phi[t])
        zz = z
        for h in range(1, HH + 1):
            t = a + LF - 1 + h
            yh = model.decode(zz, phi[t]) + T(ybar.reshape(1, -1))
            w = 1.0 if h in (1, 5, 20) else 0.15
            loss = loss + (yh - T(y[t].reshape(1, -1))).sq().sum() * (w / HH)
            zz = model.step(zz, yh.v.ravel() - ybar, phi[t])
        opt.zero(); loss.backward(); opt.step()
        tot += loss.v.item()
    return tot / len(starts)


# ---------------- classical baselines (as before) ----------------
def fit_ar1(y_tr):
    a = np.zeros(M); b = np.zeros(M)
    for j in range(M):
        x, yy = y_tr[:-1, j], y_tr[1:, j]
        X = np.column_stack([np.ones_like(x), x])
        (a[j], b[j]), *_ = np.linalg.lstsq(X, yy, rcond=None)[:1] + (None,)
    return a, b


def fit_ar1_ok(y_tr):
    a = np.zeros(M); b = np.zeros(M)
    for j in range(M):
        x, yy = y_tr[:-1, j], y_tr[1:, j]
        X = np.column_stack([np.ones_like(x), x])
        coef, *_ = np.linalg.lstsq(X, yy, rcond=None)
        a[j], b[j] = coef
    return a, b


def forecast_ar1(ab, yt, H):
    a, b = ab
    f = yt.copy()
    for _ in range(H):
        f = a + b * f
    return f


def fit_dns(y_tr, lam=6.0):
    tau = TAUS
    L2 = (1 - np.exp(-lam * tau)) / (lam * tau)
    X = np.column_stack([np.ones(M), L2, L2 - np.exp(-lam * tau)])
    Bmat = np.linalg.lstsq(X, y_tr.T, rcond=None)[0].T
    ab = []
    for k in range(3):
        x, yy = Bmat[:-1, k], Bmat[1:, k]
        Xk = np.column_stack([np.ones_like(x), x])
        ab.append(np.linalg.lstsq(Xk, yy, rcond=None)[0])
    return X, ab


def forecast_dns(dns, yt, H):
    X, ab = dns
    beta = np.linalg.lstsq(X, yt, rcond=None)[0]
    for _ in range(H):
        beta = np.array([ab[k][0] + ab[k][1] * beta[k] for k in range(3)])
    return X @ beta


def fit_linear_twin():
    dd = D_ALL[:T_TRAIN]
    X = np.column_stack([np.ones(T_TRAIN - 1), dd[:-1]])
    ar_d, *_ = np.linalg.lstsq(X, dd[1:], rcond=None)
    ds = DS_ALL[1:T_TRAIN]
    Xs = np.column_stack([np.ones(T_TRAIN - 1), dd[:-1]])
    ar_s, *_ = np.linalg.lstsq(Xs, ds, rcond=None)
    return ar_d, ar_s


def violation_rate(curves):
    d = np.diff(curves, axis=-1)
    bound = CBAR * np.diff(TAUS) + 0.005
    return float((d > bound).mean())


def main():
    stage = sys.argv[1]
    if stage == "dyn":
        n = int(sys.argv[2])
        model = CarryDyn(seed=0)
        opt = Adam(model.params(), lr=LR)
        ep0 = load_ckpt("dyn", model, opt)
        for ep in range(ep0, min(ep0 + n, TOTAL_EP)):
            rng = np.random.default_rng(500 + ep)
            t0 = time.time()
            l = epoch_dyn(model, opt, ep, rng)
            print(f"[dyn] epoch {ep+1}/{TOTAL_EP} loss {l:9.4f} "
                  f"({time.time()-t0:.1f}s)", flush=True)
            save_ckpt("dyn", model, opt, ep + 1)
    elif stage == "gru2":
        n = int(sys.argv[2])
        model = GruDirect(seed=0)
        opt = Adam(model.params(), lr=LR)
        ybar = y[:T_TRAIN].mean(0)
        ep0 = load_ckpt("gru2", model, opt)
        for ep in range(ep0, min(ep0 + n, TOTAL_EP)):
            rng = np.random.default_rng(900 + ep)
            t0 = time.time()
            l = epoch_gru2(model, opt, ep, rng, ybar)
            print(f"[gru2] epoch {ep+1}/{TOTAL_EP} loss {l:9.4f} "
                  f"({time.time()-t0:.1f}s)", flush=True)
            save_ckpt("gru2", model, opt, ep + 1)
    elif stage == "eval":
        t0 = time.time()
        dyn = CarryDyn(seed=0); od = Adam(dyn.params())
        gru = GruDirect(seed=0); og = Adam(gru.params())
        e1 = load_ckpt("dyn", dyn, od); e2 = load_ckpt("gru2", gru, og)
        print(f"loaded dyn@{e1} gru2@{e2}")
        ybar = y[:T_TRAIN].mean(0)
        # filter states over full series
        I_f = np.zeros(len(y)); U_f = np.zeros((len(y), dyn.U_DIM))
        i = T(np.zeros((1, 1))); u = T(np.zeros((1, dyn.U_DIM)))
        for t in range(len(y)):
            i, u = dyn.step(i, u, DS_ALL[t], D_ALL[t], phi[t])
            I_f[t] = i.v.item(); U_f[t] = u.v.ravel()
            i = T(i.v.copy()); u = T(u.v.copy())
        Zg = np.zeros((len(y), gru.Z))
        z = T(np.zeros((1, gru.Z)))
        for t in range(len(y)):
            z = gru.step(z, y[t] - ybar, phi[t])
            Zg[t] = z.v.ravel(); z = T(z.v.copy())

        ab = fit_ar1_ok(y[:T_TRAIN]); dns = fit_dns(y[:T_TRAIN])
        lin = fit_linear_twin()
        horizons = (1, 5, 20)

        # ---- validation-selected shrinkage of dynamics toward persistence
        # (standard forecast-combination: alpha per horizon on last 280 train
        #  days; guards against overfitting the small predictable component)
        def carry_state_fc(t, h):
            ii = T(np.array([[I_f[t]]])); uu = T(U_f[t].reshape(1, -1))
            dd = T(np.array([[D_ALL[t]]])); ss = T(np.array([[S_ALL[t]]]))
            for hh in range(h):
                ii, uu, dd, ss = dyn.roll(ii, uu, dd, ss, phi[t + 1 + hh])
            return ss.v.item(), dd.v.item()

        val_lo, val_hi = T_TRAIN - 280, T_TRAIN - 20
        ALPHA = {}
        for h in horizons:
            best, besta = None, 0.0
            for aa in (0.0, 0.25, 0.5, 0.75, 1.0):
                errs = []
                for t in range(val_lo, val_hi, 4):
                    sf_d, df_d = carry_state_fc(t, h)
                    sf = S_ALL[t] + aa * (sf_d - S_ALL[t])
                    df = D_ALL[t] + aa * (df_d - D_ALL[t])
                    base = decode_curve_np(S_ALL[t], D_ALL[t], KAPPA, GAMMA,
                                           dphi[t])
                    p = y[t] + decode_curve_np(sf, df, KAPPA, GAMMA,
                                               dphi[t + h]) - base
                    errs.append(np.mean((p - y[t + h]) ** 2))
                m = float(np.mean(errs))
                if best is None or m < best:
                    best, besta = m, aa
            ALPHA[h] = besta
        print("selected shrinkage alpha:", ALPHA)
        names = ["RW", "AR1", "DNS", "SCHW-LIN", "GRU-S2S", "CARRY-Net"]
        res = {n_: {h: [] for h in horizons} for n_ in names}
        fc20 = {n_: [] for n_ in names}
        Hmax = max(horizons)
        for t in range(T_TRAIN, len(y) - Hmax):
            for h in horizons:
                tgt = y[t + h]
                # CARRY-Net structured rollout, ANCHORED to today's curve
                # with validation-selected shrinkage toward persistence.
                base = decode_curve_np(S_ALL[t], D_ALL[t], KAPPA, GAMMA,
                                       dphi[t])
                sf_d, df_d = carry_state_fc(t, h)
                aa = ALPHA[h]
                sf = S_ALL[t] + aa * (sf_d - S_ALL[t])
                df = D_ALL[t] + aa * (df_d - D_ALL[t])
                cn = y[t] + decode_curve_np(sf, df, KAPPA, GAMMA,
                                            dphi[t + h]) - base
                cn = project_full_carry_np(cn.reshape(1, -1)).ravel()
                # Schwartz linear twin
                sl, dl = S_ALL[t], D_ALL[t]
                for _ in range(h):
                    sl = sl + lin[1][0] + lin[1][1] * dl
                    dl = lin[0][0] + lin[0][1] * dl
                sw = y[t] + decode_curve_np(sl, dl, KAPPA, GAMMA,
                                            dphi[t + h]) - base
                sw = project_full_carry_np(sw.reshape(1, -1)).ravel()
                # GRU rollout
                zz = T(Zg[t].reshape(1, -1))
                for hh in range(h):
                    yh = gru.decode(zz, phi[t + 1 + hh]).v.ravel() + ybar
                    zz = gru.step(zz, yh - ybar, phi[t + 1 + hh])
                preds = {"RW": y[t], "AR1": forecast_ar1(ab, y[t], h),
                         "DNS": forecast_dns(dns, y[t], h),
                         "SCHW-LIN": sw, "GRU-S2S": yh, "CARRY-Net": cn}
                for n_ in names:
                    res[n_][h].append(np.mean((preds[n_] - tgt) ** 2))
                    if h == Hmax:
                        fc20[n_].append(preds[n_])
        rmse = {n_: {h: float(np.sqrt(np.mean(res[n_][h]))) for h in horizons}
                for n_ in names}
        viol = {n_: violation_rate(np.array(fc20[n_])) for n_ in names}
        inv_corr = float(np.corrcoef(I_f[T_TRAIN:], data["I"][T_TRAIN:])[0, 1])
        inv_gru = float(max(abs(np.corrcoef(Zg[T_TRAIN:, k],
                                            data["I"][T_TRAIN:])[0, 1])
                            for k in range(gru.Z)))
        d_true_corr = float(np.corrcoef(D_ALL, data["delta"])[0, 1])
        out = dict(rmse=rmse, violation_rate=viol, alpha=ALPHA,
                   inventory_corr_carry=inv_corr,
                   inventory_corr_gru_best=inv_gru,
                   stageA=dict(kappa=KAPPA, recon_rmse=RMSE_A,
                               delta_corr_true=d_true_corr),
                   epochs=dict(dyn=e1, gru2=e2),
                   eval_min=round((time.time() - t0) / 60, 1))
        json.dump(out, open("metrics.json", "w"), indent=2)
        wl = dyn.working
        np.savez("results.npz", I_f=I_f, U_f=U_f, Zg=Zg, S=S_ALL, D=D_ALL,
                 I=data["I"], delta=data["delta"], y=y, doy=doy,
                 T_train=T_TRAIN, kappa=KAPPA, gamma=GAMMA,
                 rw=wl.rw.v, rb=wl.rb.v, h=wl.h.v, th0=wl.th0.v)
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
