"""
datagen.py — synthetic storable-commodity market ("corn-like") with known
ground truth, used to validate CARRY-Net's structure recovery.

Physical layer
--------------
Inventory I_t (standardized units): harvest replenishment pulse each autumn,
smooth consumption, demand noise, and occasional multiplicative "drought"
regimes that cut the harvest — a nonlinear, regime-switching driver.

Theory-of-storage link (ground truth Working curve)
---------------------------------------------------
    delta_t^* = d0 + dmax * exp(-a * I_t)          (decreasing, convex)
Convenience yield delta_t follows an OU pull toward delta_t^*.

Price layer (risk-neutral Schwartz-1997 two-factor with seasonality)
--------------------------------------------------------------------
    d log S = (r - delta_t - 0.5 sigma_s^2) dt + sigma_s dW_s + jumps
    F(t, tau) = exp( logS_t + seas(t+tau) - seas(t)
                     + (r + w) tau - delta_t * B(tau) ),
    B(tau) = (1 - exp(-kappa tau)) / kappa
Observed log futures = model curve + iid measurement noise.
"""
import numpy as np

DT = 1.0 / 252.0
TAUS = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]) / 12.0  # maturities (yrs)

R = 0.03          # risk-free rate
W_STORE = 0.02    # proportional storage cost
KAPPA = 1.5       # convenience-yield mean reversion (per year)

# ground-truth Working curve parameters
D0, DMAX, A_WORK = -0.01, 0.13, 1.0
LAM = 0.18   # physical-measure risk premium on the spot drift


def working_true(I):
    return D0 + DMAX * np.exp(-A_WORK * I)


def seasonal(doy, amp=0.06, phase=160.0):
    """Log-price seasonality: peaks pre-harvest (approx June-July)."""
    x = 2 * np.pi * (doy - phase) / 365.0
    return amp * np.cos(x) + 0.35 * amp * np.cos(2 * x)


def b_load(tau):
    return (1.0 - np.exp(-KAPPA * tau)) / KAPPA


def simulate(T=2750, seed=7, obs_noise=0.004):
    rng = np.random.default_rng(seed)
    doy = (np.arange(T) * (365.0 / 252.0)) % 365.0  # trading-day calendar

    # --- inventory with harvest pulses & droughts ---
    I = np.zeros(T)
    I[0] = 0.4
    drought = np.zeros(T)  # regime indicator per "crop year"
    year_of = (np.arange(T) // 252)
    drought_years = {y: (rng.random() < 0.22) for y in range(int(year_of.max()) + 2)}
    sigma_I = 0.28
    for t in range(1, T):
        d = doy[t]
        harv = 5.2 * np.exp(-0.5 * ((d - 285.0) / 16.0) ** 2)  # autumn pulse
        if drought_years[int(year_of[t])]:
            harv *= 0.55
            drought[t] = 1.0
        cons = 1.32                                              # steady use
        dI = (harv - cons) * DT * 4.0 + sigma_I * np.sqrt(DT) * rng.normal()
        I[t] = I[t - 1] + dI
    I = (I - I.mean()) / I.std()  # standardized inventory

    # --- convenience yield: OU toward Working target ---
    delta = np.zeros(T)
    delta[0] = working_true(I[0])
    sig_d = 0.20
    for t in range(1, T):
        tgt = working_true(I[t])
        delta[t] = delta[t - 1] + KAPPA * (tgt - delta[t - 1]) * DT \
                   + sig_d * np.sqrt(DT) * rng.normal()
    delta = np.clip(delta, -0.05, 0.60)

    # --- deseasonalized log spot ---
    p = np.zeros(T)
    p[0] = np.log(4.5)  # ~$4.50/bu
    sig_s = 0.24
    for t in range(1, T):
        jump = 0.0
        if drought[t] == 1 and drought[t - 1] == 0:  # drought onset shock
            jump = abs(rng.normal(0.06, 0.03))
        p[t] = p[t - 1] + (R + LAM - delta[t - 1] - 0.5 * sig_s ** 2) * DT \
               + sig_s * np.sqrt(DT) * rng.normal() + jump

    # --- futures curve ---
    Tn, M = T, len(TAUS)
    logF = np.zeros((Tn, M))
    for j, tau in enumerate(TAUS):
        doy_mat = (doy + tau * 365.0) % 365.0
        logF[:, j] = (p + seasonal(doy)) + (seasonal(doy_mat) - seasonal(doy)) \
                     + (R + W_STORE) * tau - delta * b_load(tau)
    # Full-carry cap: storage arbitrage bounds every calendar spread,
    #   F(t, tau_{j+1}) <= F(t, tau_j) * exp((r + w) (tau_{j+1} - tau_j)).
    # Seasonal upslopes into the pre-harvest peak are clipped at full carry,
    # producing the kinked "full-carry market" curves seen in real grains.
    for j in range(1, len(TAUS)):
        cap = logF[:, j - 1] + (R + W_STORE) * (TAUS[j] - TAUS[j - 1])
        logF[:, j] = np.minimum(logF[:, j], cap)
    y = logF + obs_noise * rng.normal(size=logF.shape)

    return dict(y=y, logF_clean=logF, I=I, delta=delta, p=p, doy=doy,
                drought=drought, taus=TAUS)


def fourier_feats(doy):
    x = 2 * np.pi * doy / 365.0
    return np.stack([np.sin(x), np.cos(x), np.sin(2 * x), np.cos(2 * x)], axis=-1)


if __name__ == "__main__":
    d = simulate()
    y = d["y"]
    print("shape", y.shape)
    print("price range $", np.exp(y).min().round(2), "-", np.exp(y).max().round(2))
    print("delta range", d["delta"].min().round(3), d["delta"].max().round(3))
    print("frac backwardated (F12<F1):", (y[:, -1] < y[:, 0]).mean().round(3))
    print("corr(delta, I):", np.corrcoef(d["delta"], d["I"])[0, 1].round(3))
