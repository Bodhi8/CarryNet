"""Figures for the CARRY-Net paper (run after run2.py eval)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datagen import working_true, TAUS

plt.rcParams.update({"font.size": 9, "figure.dpi": 150,
                     "axes.spines.top": False, "axes.spines.right": False})

S = np.load("results.npz")
I_f, S_A, D_A = S["I_f"], S["S"], S["D"]
I_true, delta_true, y, doy = S["I"], S["delta"], S["y"], S["doy"]
T_train = int(S["T_train"])
metrics = json.load(open("metrics.json"))


def g_learned(i):
    sp = lambda x: np.log1p(np.exp(np.minimum(x, 30)))
    w = sp(S["rw"]) / S["rw"].size
    b = sp(S["rb"])
    z = sp(-(np.asarray(i).reshape(-1, 1) * b) + S["h"])
    return (z * w).sum(1) + S["th0"].item()


t_yr = np.arange(len(y)) / 252

# ---------- Fig 1: the synthetic market ----------
fig, ax = plt.subplots(3, 1, figsize=(7.2, 6.6))
ax[0].plot(t_yr, np.exp(y[:, 0]), lw=0.7, label="1m futures", color="#1a5276")
ax[0].plot(t_yr, np.exp(y[:, -1]), lw=0.7, label="12m futures", color="#c0392b")
ax[0].axvline(T_train / 252, color="k", ls=":", lw=1)
ax[0].set_ylabel("price ($/bu)"); ax[0].legend(frameon=False, ncol=2)
ax[0].set_title("(a) Synthetic corn-like market (train | test split dotted)")
ax[1].plot(t_yr, delta_true, lw=0.7, color="#7d3c98", label=r"conv. yield $\delta_t$")
ax2 = ax[1].twinx(); ax2.spines.right.set_visible(True)
ax2.plot(t_yr, I_true, lw=0.7, color="#1e8449", alpha=0.7, label="inventory")
ax[1].set_ylabel(r"$\delta_t$", color="#7d3c98")
ax2.set_ylabel("inventory (std.)", color="#1e8449")
ax[1].set_title("(b) Theory of storage at work: scarcity drives convenience yield")
for tt, c in zip([120, 480, 950, 1600], ["#1a5276", "#c0392b", "#1e8449", "#7d3c98"]):
    lab = "backwardation" if y[tt, -1] < y[tt, 0] else "contango"
    ax[2].plot(TAUS * 12, y[tt], "o-", ms=3, lw=1, color=c, label=f"day {tt} ({lab})")
ax[2].set_xlabel("maturity (months)"); ax[2].set_ylabel("log F")
ax[2].legend(frameon=False, fontsize=7.5)
ax[2].set_title("(c) Example curves — note full-carry kinks in contango")
fig.tight_layout(); fig.savefig("fig1_market.png"); plt.close(fig)

# ---------- Fig 2: Stage A measurement ----------
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
sl = slice(T_train, len(y))
ax[0].plot(t_yr[sl], delta_true[sl], lw=0.9, color="#1a5276", label=r"true $\delta_t$")
ax[0].plot(t_yr[sl], D_A[sl], lw=0.9, color="#c0392b", alpha=0.85,
           label=r"curve-implied $\hat\delta_t$ (Stage A)")
ax[0].set_xlabel("years"); ax[0].legend(frameon=False, fontsize=8)
r = np.corrcoef(D_A, delta_true)[0, 1]
ax[0].set_title(f"(a) Convenience-yield measurement (corr = {r:.2f})")
ax[1].scatter(delta_true[::6], D_A[::6], s=3, alpha=0.35, color="#34495e")
lims = [-0.1, 0.75]
ax[1].plot(lims, lims, "k--", lw=1)
ax[1].set_xlabel(r"true $\delta_t$"); ax[1].set_ylabel(r"$\hat\delta_t$")
ax[1].set_title("(b) Full-sample scatter")
fig.tight_layout(); fig.savefig("fig2_measurement.png"); plt.close(fig)

# ---------- Fig 3: Working curve recovery ----------
qs = np.linspace(0.02, 0.98, 60)
gi = np.quantile(I_f, qs); gI = np.quantile(I_true, qs)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
ax[0].plot(qs * 100, g_learned(gi), lw=2, color="#c0392b",
           label=r"learned $\hat g_\theta(\hat\imath)$")
ax[0].plot(qs * 100, working_true(gI), lw=2, ls="--", color="#1a5276",
           label=r"true $g^*(I)$")
ax[0].set_xlabel("inventory percentile"); ax[0].set_ylabel(r"$\delta$")
ax[0].legend(frameon=False); ax[0].set_title("(a) Working curve: learned vs true")
sgn = np.sign(np.corrcoef(I_f[sl], I_true[sl])[0, 1])
zi = sgn * (I_f[sl] - I_f[sl].mean()) / I_f[sl].std()
ax[1].plot(t_yr[sl], (I_true[sl] - I_true[sl].mean()) / I_true[sl].std(),
           lw=0.9, color="#1e8449", label="true inventory (std.)")
ax[1].plot(t_yr[sl], zi, lw=0.9, color="#c0392b", alpha=0.85,
           label=r"latent $\hat\imath_t$ (std.)")
ax[1].set_xlabel("years"); ax[1].legend(frameon=False, fontsize=8)
ic = abs(np.corrcoef(I_f[sl], I_true[sl])[0, 1])
ax[1].set_title(f"(b) Latent inventory, test set (|corr| = {ic:.2f})")
fig.tight_layout(); fig.savefig("fig3_working.png"); plt.close(fig)

# ---------- Fig 4: forecast accuracy + admissibility ----------
rmse = metrics["rmse"]; viol = metrics["violation_rate"]
names = ["RW", "AR1", "DNS", "SCHW-LIN", "GRU-S2S", "CARRY-Net"]
cols = ["#95a5a6", "#7f8c8d", "#5d6d7e", "#8e44ad", "#e67e22", "#c0392b"]
hs = ["1", "5", "20"]
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.0),
                       gridspec_kw={"width_ratios": [2.2, 1]})
x = np.arange(len(hs)); wdt = 0.13
for k, n in enumerate(names):
    vals = [rmse[n][h] * 100 for h in hs]
    ax[0].bar(x + (k - 2.5) * wdt, vals, wdt, label=n, color=cols[k])
ax[0].set_xticks(x); ax[0].set_xticklabels([f"h = {h}d" for h in hs])
ax[0].set_ylabel("curve RMSE (log-price, %)"); ax[0].set_ylim(0, 13.5)
ax[0].legend(frameon=False, ncol=3, fontsize=7)
ax[0].set_title("(a) Out-of-sample forecast error")
vv = [viol[n] * 100 for n in names]
ax[1].bar(range(len(names)), vv, color=cols)
ax[1].set_xticks(range(len(names)))
ax[1].set_xticklabels(names, rotation=45, ha="right", fontsize=7)
ax[1].set_ylabel("violations (%)")
ax[1].set_title("(b) Cash-and-carry violations\n(h=20 forecasts)")
fig.tight_layout(); fig.savefig("fig4_results.png"); plt.close(fig)

print("figures written:",
      "fig1_market.png fig2_measurement.png fig3_working.png fig4_results.png")
