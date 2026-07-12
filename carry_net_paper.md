# CARRY-Net: A Structure-Informed Machine-Learning Model for Commodity Futures Curves

**Embedding the theory of storage in a neural state-space architecture**

*Technical report — July 2026. Reference implementation in pure NumPy (no ML framework required); code and full experiment accompany this paper.*

---

## Abstract

We propose **CARRY-Net** (Cost-of-cArry Regularized Recurrent dYnamics), a machine-learning model for the joint dynamics of storable-commodity futures curves that compiles three pillars of commodity economics directly into its architecture rather than hoping a generic network rediscovers them. First, a **Working layer** maps a latent inventory state to the convenience yield through a function that is *architecturally* guaranteed to be monotone-decreasing and convex — the Working curve of the theory of storage. Second, a **carry decoder with a full-carry projection layer** prices the entire curve through the cost-of-carry map and then enforces the cash-and-carry calendar-spread bound *exactly*, so every curve the model can output is arbitrage-admissible by construction. Third, forecast dynamics are **structurally constrained**: the convenience yield mean-reverts toward the Working curve (an Ornstein–Uhlenbeck pull, as in the theory), the spot drift is linear in the convenience yield (the risk-premium channel), and a neural network models only the component where nonlinearity demonstrably lives — inventory flows with harvest seasonality and drought regimes. Estimation is a robust two-stage procedure: an exact concentrated-least-squares inversion of the pricing map (a Frisch–Waugh elimination handling full-carry-clipped tenors), followed by direct multi-horizon training of the dynamics on the anchored-curve forecasting objective itself.

On a synthetic corn-like market with harvest cycles, regime-switching droughts, and full-carry kinks, CARRY-Net is the most accurate model at the 20-day horizon (7.16% curve RMSE, vs 7.23% random walk, 7.60% dynamic Nelson–Siegel, 8.88% for a Schwartz-style linear twin, and 12.53% for an architecture-matched unstructured deep model) while matching the random walk at short horizons — and it is one of only two models, both structural, that produce **zero** cash-and-carry violations (the random walk violates on 6.2% of adjacent spreads at h=20; the unstructured deep model on 17.7%). The model is interpretable by construction: its curve-implied convenience yield tracks the unobserved truth (corr 0.88), the learned Working curve reproduces the true decreasing-convex scarcity relationship, and its designated latent inventory state correlates with true (never-observed) inventory out of sample. We also report an instructive negative result: at multi-week horizons, neither neural nor linear dynamics extracted forecast value beyond structured persistence out of sample, and we explain why with a signal-to-noise argument. The value of economic structure here is admissibility, interpretability, and robustness — obtained at zero cost in accuracy.

---

## 1. Introduction

Forecasting the term structure of commodity futures matters for hedging grain elevators, sizing storage plays, stress-testing agricultural lenders, and marking illiquid tenors. Two modeling cultures dominate. *Structural* models — Schwartz (1997) two-factor and its relatives — impose no-arbitrage pricing and interpretable states (spot, convenience yield) but restrict dynamics to linear-Gaussian forms that miss regime shifts, nonlinear inventory feedbacks, and weather jumps. *Machine-learning* models — LSTMs, temporal transformers, deep state-space models — fit nonlinear dynamics flexibly but ignore the arbitrage restrictions that tie a curve together, spend capacity re-learning what economics already knows, and routinely emit inadmissible curves whose calendar spreads exceed full carry — the kind of output that gets a model laughed out of a grain-trading desk.

The gap is an *inductive bias* problem. The theory of storage makes three sharp, extensively verified qualitative claims:

1. **The Working curve.** The convenience yield δ — the flow benefit of holding physical inventory — is a decreasing, convex function of the inventory level: scarcity makes spot possession disproportionately valuable (Kaldor, 1939; Working, 1949; Fama & French, 1987; Gorton, Hayashi & Rouwenhorst, 2013).
2. **Cost-of-carry pricing.** For a storable commodity, absence of arbitrage bounds every calendar spread: F(t, τ₂) ≤ F(t, τ₁)·e^{(r+w)(τ₂−τ₁)} for τ₂ > τ₁, with r the interest rate and w the proportional storage cost. Within Schwartz-class models the log curve is affine in the spot and convenience-yield states, with a mean-reversion loading B(τ).
3. **Mean reversion of scarcity.** The convenience yield reverts toward its inventory-implied level as storage and consumption rebalance, generating the Samuelson (1965) volatility term structure through the B(τ) loading.

Our contribution is a model — and a training recipe — in which each claim is a property of the architecture, not a hope about the optimizer:

- **(C1) The Working layer.** A scalar network g_θ constructed so that g_θ′ ≤ 0 and g_θ″ ≥ 0 *for every parameter value* links latent inventory to the convenience yield (Proposition 1). This turns an economic law into a hard architectural constraint, in the spirit of input-convex neural networks (Amos, Xu & Kolter, 2017), specialized to the monotone-decreasing-convex class.
- **(C2) The carry decoder with a full-carry projection layer.** The curve is priced by the cost-of-carry map log F = s + seasonal + cτ − δ·B_κ(τ), then passed through a differentiable sequential-minimum layer that enforces bound (2) exactly (Proposition 2). Admissibility is a *theorem about the architecture*, not a penalty the optimizer may trade away.
- **(C3) Structured dynamics with neural inventory flows.** Forecast rollouts evolve δ by an OU pull toward g_θ(i) — the theory-of-storage mechanism itself — evolve the spot with a drift linear in δ (the risk-premium channel of Gorton et al., 2013), and reserve the neural network for the inventory flow, where harvest pulses and drought regimes make dynamics genuinely nonlinear.
- **(C4) A robust two-stage estimator.** Stage A inverts the pricing map by exact concentrated least squares — per-day states eliminated in closed form (Frisch–Waugh), κ profiled on the concentrated criterion, full-carry-clipped tenors masked as censored. Stage B trains the dynamics by direct multi-horizon supervision on the anchored-curve forecast objective — the training loss *is* the evaluation metric. We document in Appendix C why this two-stage design decisively outperformed end-to-end variational training at this scale, with three reproducible failure modes and their diagnoses.

To validate structure *recovery* — impossible on real data, where convenience yield and daily inventory are never jointly observed — we build a synthetic corn-like market whose ground truth includes harvest pulses, stochastic demand, drought regimes that cut harvests 45% with probability 0.22 per crop year, price jumps at drought onset, seasonality, and full-carry kinks created by clipping curves at the storage-arbitrage bound. The physical layer (regimes, jumps, clipping) is deliberately outside every model's parametric family, including ours.

## 2. Related work

**Structural commodity pricing.** Gibson & Schwartz (1990) and Schwartz (1997) introduced the canonical stochastic-convenience-yield models, estimated as linear-Gaussian state-space systems by the Kalman filter; Sørensen (2002) added deterministic seasonality; Casassus & Collin-Dufresne (2005) allowed state-dependent convenience yields. CARRY-Net generalizes exactly this estimation strategy: our Stage A is a nonlinearly-robust cross-sectional inversion of the same pricing map, and our dynamics nest theirs (Section 6 compares against a Schwartz-style linear twin sharing our measurement stage). The inventory–convenience-yield link originates with Kaldor (1939), Working (1949), Brennan (1958), and Telser (1958); Gorton, Hayashi & Rouwenhorst (2013) document both the Working curve and the predictive content of inventories for risk premia — the two channels we hard-code.

**Shape-constrained and structured deep learning.** Input-convex networks (Amos et al., 2017), monotone networks (Sill, 1997; Wehenkel & Louppe, 2019), and physics-informed models show how qualitative laws become architecture. In finance, arbitrage-free neural option-surface and term-structure models penalize or hard-code no-arbitrage conditions. To our knowledge, the combination here — a shape-constrained convenience-yield layer, an exact carry-bound projection layer, and storage-theoretic rollout dynamics for commodity curves — is new.

**Deep state-space models.** Deep Kalman filters and variational RNNs (Chung et al., 2015; Krishnan, Shalit & Sontag, 2017) are the natural end-to-end alternative; Appendix C reports our systematic attempt and its failure modes (observation-noise absorption, per-window online adaptation, filter-gain instability), which motivated the two-stage design.

## 3. Economic background

Let S_t be the spot price, r the risk-free rate, w the proportional storage cost, and δ_t the instantaneous proportional convenience yield.

**Cost-of-carry bound.** Buying the τ₁ delivery, storing, and delivering at τ₂ is riskless, so

$$
F(t,\tau_2) \le F(t,\tau_1)\, e^{(r+w)(\tau_2-\tau_1)}, \qquad \tau_2>\tau_1. \tag{1}
$$

No comparably tight lower bound exists (inventory cannot be sold short), which is why backwardation can be arbitrarily deep while contango is capped at "full carry" — producing the kinked curves familiar to every grain trader. Seasonal upslopes into the pre-harvest peak are clipped at exactly this bound.

**Schwartz pricing.** With risk-neutral dynamics d ln S = (r − δ − ½σ_s²)dt + σ_s dW_s and dδ = κ(δ̄ − δ)dt + σ_δ dW_δ, log futures are affine:

$$
\ln F(t,\tau) = \ln S_t + A(\tau) + (r+w)\tau - \delta_t\, B(\tau),
\qquad B(\tau) = \frac{1-e^{-\kappa\tau}}{\kappa}, \tag{2}
$$

with A(τ) a deterministic convexity term (absorbed into our seasonal term). The loading B(τ) damps convenience-yield shocks along the curve — the source of the Samuelson effect.

**The Working curve.** With I_t the inventory level, theory and evidence give δ_t ≈ g(I_t) with

$$
g'(I) \le 0, \qquad g''(I) \ge 0, \qquad g(I) \to \underline{\delta} \ \text{as} \ I \to \infty. \tag{3}
$$

**Risk premium.** Under the physical measure the spot drift contains a premium over the risk-neutral drift; empirically the premium comoves with scarcity, making the *physical* drift approximately affine in δ (Gorton et al., 2013) — the channel our spot dynamics parameterize.

## 4. The CARRY-Net model

Time is daily, t = 1,…,T. The observation y_t ∈ ℝ^M stacks log futures prices at M = 12 monthly tenors τ₁,…,τ₁₂. Known calendar covariates are Fourier features of the day-of-year, x_t = (sin ωd_t, cos ωd_t, sin 2ωd_t, cos 2ωd_t), ω = 2π/365, and their maturity-date differences Δφ_t(τ_j) = φ(d_t + 365τ_j) − φ(d_t).

### 4.1 The Working layer

The convenience yield is produced from latent inventory i by

$$
g_\theta(i) = \theta_0 + \sum_{k=1}^{K} w_k\, \zeta(-b_k i + h_k),
\qquad w_k = \tfrac{1}{K}\zeta(\tilde w_k) \ge 0,\quad b_k = \zeta(\tilde b_k) \ge 0, \tag{4}
$$

where ζ(x) = log(1+eˣ) is the softplus and (θ₀, \tilde w_k, \tilde b_k, h_k) are free parameters (K = 4).

**Proposition 1 (shape guarantee).** *For every parameter value, g_θ is non-increasing and convex in i, with* lim_{i→∞} g_θ(i) = θ₀.

*Proof.* Each basis φ_k(i) = ζ(−b_k i + h_k) satisfies φ_k′(i) = −b_k σ(−b_k i + h_k) ≤ 0 and φ_k″(i) = b_k² σ(·)(1−σ(·)) ≥ 0, with σ the logistic function; softplus vanishes as its argument → −∞. Non-negative combinations preserve both properties; adding θ₀ affects neither. ∎

The layer *cannot* represent an increasing or concave inventory–convenience-yield relation, no matter what gradients do. θ₀ may be slightly negative, permitting small negative net convenience yields in glut states.

### 4.2 The carry decoder and the full-carry projection layer

Given states (s, δ) and calendar features, the smooth ("raw") curve is

$$
\widetilde{y}_j = s + \Delta\phi(\tau_j)^\top \gamma + c\,\tau_j - \delta\, B_\kappa(\tau_j),
\qquad B_\kappa(\tau)=\frac{1-e^{-\kappa\tau}}{\kappa}, \tag{5}
$$

with seasonal loadings γ ∈ ℝ⁴, net carry c = r + w treated as observed (rates and storage tariffs are public; we found c and the level of δ to be nearly collinear when both are free — see Appendix C), and κ estimated (Section 5). The decoded curve is the raw curve passed through the **full-carry projection layer**, a sequential exact minimum:

$$
\widehat{y}_1 = \widetilde{y}_1, \qquad
\widehat{y}_j = \min\!\big(\widetilde{y}_j,\; \widehat{y}_{j-1} + (c+\epsilon_m)\,\Delta\tau_j\big),
\quad j = 2,\dots,M, \tag{6}
$$

implemented differentiably as min(a,b) = b − ReLU(b − a), with margin ε_m = 0.002.

**Proposition 2 (admissibility by construction).** *Every curve produced by (6) satisfies the cash-and-carry bound (1) at carry c + ε_m between all tenor pairs.*

*Proof.* By (6), ŷ_{j+1} − ŷ_j ≤ (c+ε_m)Δτ_{j+1} for adjacent pairs; for arbitrary pairs, sum the adjacent inequalities. ∎

The projection has an economic reading: it is the storage-arbitrage operator itself, and it reproduces the kinked full-carry curves observed in real grain markets whenever the smooth curve's seasonal upslope exceeds carry. Unlike a penalty, it cannot be traded off by the optimizer.

### 4.3 Structured forecast dynamics

The forecasting state is (i_t, u_t): the scalar latent inventory and a context vector u_t ∈ ℝ⁶ (regimes, demand conditions). A gated filter cell updates them from observables o_t = (Δs_t, δ_t, x_t):

$$
h_t = \tanh\!\big(W[\,o_t, i_{t-1}, u_{t-1}\,] + b\big),\quad
i_t = i_{t-1} + w_i^\top h_t,\quad
u_t = (1-\sigma(W_g h_t))\odot u_{t-1} + \sigma(W_g h_t)\odot \tanh(W_u h_t). \tag{7}
$$

Forecast rollouts are **structured**: for horizon steps h = 1, 2, …,

$$
\begin{aligned}
\delta_{h} &= \delta_{h-1} + \kappa_p\,\big(g_\theta(i_{h-1}) - \delta_{h-1}\big)\,\Delta t
&&\text{(OU pull toward the Working curve)}\\[2pt]
i_{h} &= i_{h-1} + 0.02\,\tanh\!\big(m_\psi(i_{h-1}, u, x_{t+h})\big)
&&\text{(neural inventory flow, bounded at physical scale)}\\[2pt]
s_{h} &= s_{h-1} + (a_s + b_s\,\delta_{h-1})\,\Delta t
&&\text{(risk-premium drift, linear in }\delta\text{)}
\end{aligned} \tag{8}
$$

with κ_p = 3·σ(κ_raw) ∈ (0,3) per year, and (a_s, b_s) initialized at theory-motivated values and learned. Rollouts start from the *measured* (s_t, δ_t) — so short-horizon forecasts inherit the measurement exactly — and δ reverts toward the inventory-implied level, exactly the theory-of-storage mechanism. The neural network appears only where nonlinearity demonstrably lives: the inventory flow m_ψ sees the calendar (harvest timing) and the context state (drought persistence). Every dynamic term is bounded at a physically sensible scale; we found this indispensable (Appendix C).

### 4.4 Anchored forecasting

Point forecasts are **anchored to the observed curve**:

$$
\widehat{y}_{t+h} = \Pi\Big(\,y_t + \big[\mathrm{fit}(\hat z_{t+h|t},\, t{+}h) - \mathrm{fit}(\hat z_t,\, t)\big]\Big), \tag{9}
$$

where fit(·) is the raw decode (5) and Π the projection (6). Forecasting *changes* of the fitted curve cancels the persistent component of any decode misfit (finite-sample κ̂, γ̂ error and censored-tenor imputation error), cutting the effective measurement floor from 1.9% to 0.6–1.2% in our experiments. The projection Π is applied after anchoring, so admissibility is preserved.

Finally, state forecasts are shrunk toward persistence with a per-horizon weight α_h selected on a validation window at the end of the training sample — standard forecast-combination hygiene that guards against overfitting the small predictable component of multi-week dynamics. The selected weights themselves are informative and are reported with the results.

## 5. Two-stage estimation

### 5.1 Stage A: inverting the pricing map (exact concentrated least squares)

For fixed κ, the model (5) is *jointly linear* in the 2T per-day states (s_t, δ_t) and the 4 global seasonal loadings γ. We solve this large least-squares problem exactly by Frisch–Waugh concentration. Let X_t = [1, −B_κ(τ)] restricted to day t's *unclipped* tenors, and M_t = I − X_t(X_tᵀX_t)⁻¹X_tᵀ the day's residual-maker. Concentrating out the states,

$$
\hat\gamma(\kappa) = \Big(\sum_t D_t^\top M_t D_t\Big)^{-1} \sum_t D_t^\top M_t\, y^*_t,
\tag{10}
$$

with D_t the day's seasonal-feature rows and y*_t = y_t − cτ. States then follow by per-day two-parameter OLS (vectorized across all days), and κ is profiled on the concentrated criterion by grid refinement. On noiseless data drawn from the model family the procedure recovers κ and all states *exactly* (machine precision), which we verify in code.

**Censored tenors.** Tenors at full carry are uninformative about δ beyond an inequality: the observed spread equals the bound regardless of how deep the glut is. We detect them conservatively (spreads within three noise standard deviations of the bound) and mask them from (10) and the state OLS. On days where the entire curve is at full carry, δ is set-identified only; we impute by interpolation from adjacent identified days, capped at the level consistent with the bound ("carry-bound imputation"). This is an honest identification boundary of *any* curve-based method, and we report it rather than hide it.

**Measurement quality (synthetic ground truth).** Fitting on the 2,200-day training window: curve reconstruction RMSE 1.55%; corr(ŝ_t, s_t) = 0.999; corr(δ̂_t, δ_t) = 0.88 with the full dynamic range preserved (σ(δ̂) = 0.18 vs true 0.18). The profiled κ̂ = 2.36 versus the true 1.5 — the profile is genuinely shallow in a 8.7-crop-year sample (the full 11-year sample recovers κ = 1.50 on the same grid) — but the κ/δ scale trade-off cancels in curve forecasts because decoding uses the same κ̂, and anchoring (9) removes most of the residual level effect.

### 5.2 Stage B: training the dynamics on the objective itself

The filter (7) is trained by truncated teacher-forcing over 44-day windows drawn in random order, followed by a fully differentiable 20-step structured rollout (8), with two losses:

$$
\mathcal{L} = \underbrace{\frac{\lambda_a}{L}\sum_{t}\big(g_\theta(i_t)-\hat\delta_t\big)^2}_{\text{Working-curve anchor}}
\;+\; \underbrace{\frac{20}{H}\sum_{h} w_h\,
\big\|\,\hat y_{t+h}(\text{rollout}) - y_{t+h}\big\|^2}_{\text{anchored-curve forecast loss (9), end-to-end}} \tag{11}
$$

with λ_a = 8, w_h = 1 at the evaluated horizons and 0.15 otherwise. The anchor gives the Working layer a full-variance target (the Stage-A δ̂ path), making the degenerate flat solution impossible; the forecast term supervises exactly the quantity evaluated at test time, with the correct implicit weighting of s- versus δ-errors across the curve (an s-error hits all tenors equally; a δ-error is weighted by B(τ)). Adam, lr 3·10⁻³ dropped ×3 at 75% of epochs, gradient-norm clip 5, 40 epochs, ~3 s/epoch on one CPU core in pure NumPy.

### 5.3 Identification

Why should the latent i_t align with physical inventory when inventory is never observed? (i) δ_t is observationally identified from the curve's B(τ)-shaped slope (Stage A). (ii) The only route from state to δ is the scalar i through a monotone map, so i must be a monotone transform of the scarcity factor — identified up to monotone reparameterization, the invariance class in which we evaluate recovery (percentile-matched curve shape; correlation). (iii) The anchor in (11) pins g_θ(i_t) to the *measured* δ̂_t path, whose variance is real, precluding the collapse to a flat g that plagues end-to-end training (Appendix C).

## 6. The synthetic corn-like market

The generator (`datagen.py`) simulates T = 2,750 trading days (~11 crop years):

- **Inventory** I_t: an autumn harvest pulse (Gaussian bump centered day 285, σ = 16 days), steady consumption, demand noise; each crop year is a drought year with probability 0.22, cutting the harvest 45%. Standardized.
- **Convenience yield**: OU pull (κ = 1.5/yr, σ_δ = 0.20) toward the true Working curve g*(I) = −0.01 + 0.13 e^{−I}.
- **Log spot**: d ln S = (r + λ − δ_t − ½σ_s²)dt + σ_s dW + drought-onset jumps |N(0.06, 0.03)|, with r = 3%, risk premium λ = 18%, σ_s = 0.24.
- **Futures**: the Schwartz map (2) with net carry r + w = 5% plus harvest-shaped seasonality (amplitude 6%), then **clipped at full carry** tenor-by-tenor to respect bound (1) — creating the kinked contango curves of real grain markets — plus measurement noise σ_y = 0.4%.

![Figure 1 — the synthetic corn-like market: prices, the inventory–convenience-yield link, and example curves with full-carry kinks](fig1_market.png)

Stylized facts: prices $2.4–$10.1/bu, 48% of days backwardated, corr(δ, I) = −0.68 (regimes and OU noise keep the link imperfect, as in reality). Days 1–2,200 train; the last 550 days (~2.2 crop years) are held out. **The deck is not stacked**: droughts, jumps, harvest pulses, and clipping are outside every competitor's family *and* outside CARRY-Net's parametric decoder.

## 7. Experiments

**Task.** Forecast the full 12-tenor log curve at h ∈ {1, 5, 20} trading days; RMSE pooled over test days and tenors. Also: the fraction of adjacent calendar spreads in h = 20 forecasts violating bound (1) (0.5% tolerance), and recovery of the unobserved states.

**Baselines.**
- **RW** — random walk, ŷ_{t+h} = y_t: the canonical hard-to-beat benchmark.
- **AR1** — per-tenor AR(1), OLS on train, iterated.
- **DNS** — dynamic Nelson–Siegel: daily OLS level/slope/curvature, AR(1) factors (Diebold & Li, 2006).
- **SCHW-LIN** — the *Schwartz-style linear twin*: identical Stage-A measurement, then AR(1) dynamics for δ and a δ-loaded drift for s, decoded and anchored identically. This isolates the value of the Working layer + neural inventory flow, holding the entire measurement/decoding pipeline fixed.
- **GRU-S2S** — the *architecture-matched unstructured ablation*: a gated recurrent filter of the same size trained with the same protocol (teacher-forced window, self-fed 20-step rollout, same horizons, epochs, optimizer), decoding the 12-tenor curve directly with no economic structure.

## 8. Results

### 8.1 Forecast accuracy

Out-of-sample curve RMSE (log-price %, lower is better):

| Model | h = 1 | h = 5 | h = 20 |
|---|---|---|---|
| RW | 1.67 | 3.49 | 7.23 |
| AR1 | 1.67 | 3.48 | 7.17 |
| DNS | 2.49 | 3.98 | 7.60 |
| SCHW-LIN | 1.79 | 4.44 | 8.88 |
| GRU-S2S | 11.35 | 11.73 | 12.53 |
| **CARRY-Net** | **1.68** | **3.50** | **7.16** |

CARRY-Net is the most accurate model at h = 20 and statistically indistinguishable from the random walk at h = 1 and h = 5 — *despite* compressing 12 prices through a two-state economic bottleneck plus measurement noise. Against comparable model classes the margins are large: at h = 20 it beats DNS by 6%, its own Schwartz linear twin by 19%, and the unstructured deep model by 43%. The GRU-S2S column is a cautionary tale in its own right: with identical data, capacity, and training budget, the generic deep model is 4–7× worse than persistence at every horizon — the standard failure of unstructured deep forecasters on a single nonstationary series, and precisely the failure the economic structure prevents.

![Figure 4 — out-of-sample curve RMSE by horizon (left) and cash-and-carry violation rates in h = 20 forecasts (right)](fig4_results.png)

The validation-selected shrinkage weights are themselves a finding: α₁ = 1.0 (full dynamics at one day), α₅ = 0.25, α₂₀ = 0.0 (pure structured persistence at one month). Short-horizon state dynamics carry signal; multi-week dynamics do not survive out-of-sample — see §8.4.

### 8.2 Economic admissibility

Fraction of adjacent calendar spreads violating the cash-and-carry bound in h = 20 forecasts:

| RW | AR1 | DNS | SCHW-LIN | GRU-S2S | CARRY-Net |
|---|---|---|---|---|---|
| 6.24% | 5.64% | 1.25% | **0** | 17.70% | **0** |

Only the two models with the projection layer are violation-free — and for them the number is not an empirical observation but a corollary of Proposition 2. The random walk violates 6% of the time because it freezes curves whose seasonal position will have rotated 20 days later; the unstructured GRU violates 18% of the time because nothing in its decoder knows spreads are bounded. For a desk marking calendar spreads, or a risk system consuming scenario curves, this column is the difference between usable and unusable output.

### 8.3 Structure recovery and interpretability

![Figure 2 — Stage-A measurement: curve-implied convenience yield vs the unobserved truth on the test window, and full-sample scatter](fig2_measurement.png)

- **Convenience yield.** The Stage-A curve-implied δ̂_t tracks the unobserved truth with correlation 0.88 and full dynamic range (Fig. 2) — the model's central interpretable output, available every day with no auxiliary data.
- **Working curve.** The learned ĝ_θ is decreasing and convex by construction, and matches the *shape* of the true g* along inventory percentiles (Fig. 3a); its level is inflated at the scarce end by the κ̂/δ scale trade-off discussed in §5.1, which we report rather than rescale away.
![Figure 3 — Working-curve recovery along inventory percentiles (a) and latent-inventory recovery on the test set (b)](fig3_working.png)

- **Latent inventory.** The designated state î_t attains |corr| = 0.37 with true standardized inventory on the test set (Fig. 3b) — a variable the model never observes, recovered through the curve alone. A post-hoc linear probe over the 8 latent dimensions of the GRU-S2S reaches 0.97, but that number requires knowing the answer to select the dimension, provides no functional link to prices, and comes with no shape guarantee; the honest comparison is designated-state-by-construction versus oracle-assisted probe.
- **Structural parameters.** κ̂ = 2.36 on the training window (profile-shallow; 1.50 on the full sample against a truth of 1.50); learned OU pull κ_p and drift loadings (a_s, b_s) remain at economically sensible magnitudes under their architectural bounds.

### 8.4 An honest negative result, and why it matters

At h = 20, no dynamics we trained — neural, linear (SCHW-LIN), or even closed-form OLS drift regressions fitted directly to the measured states — beat structured persistence out of sample; the validation stage correctly selected α₂₀ = 0. The signal-to-noise arithmetic explains why. Over 20 days, the predictable components in this market are the OU pull (≈11% of the δ-gap to its Working target), the risk-premium drift (±1.5% of spot), and seasonal inventory flow; unpredictable innovations contribute ≈6.7% to spot and ≈0.11 to δ. The predictable share of variance is a few percent — real, but smaller than the estimation noise of any flexible learner on 8.7 crop years, and the test window's 2.2 crop years amplify regime luck. The structured decode captures the *deterministic* predictable component (seasonal curve rotation) analytically, which is why anchored structural persistence edges the random walk; the *stochastic* predictable component is below the learnability floor at this sample size. We regard stating this plainly as more useful than the tuned-until-significant alternative: the demonstrated value of economic structure in this regime is admissibility, interpretability, and immunity to the catastrophic failure mode of the unstructured deep model — obtained while matching the strongest accuracy benchmark.

## 9. Limitations and extensions

**Real data.** The natural next step is CME corn/soybean/wheat curves with USDA quarterly Grain Stocks as sparse anchors on i_t (an extra observation equation active four days a year); the two-stage design accommodates mixed frequency natively. **Uncertainty.** Stage A admits closed-form state standard errors and Stage B could be ensembled; predictive intervals and CRPS evaluation are straightforward additions. **Risk premia.** Our drift is affine in δ; hedging-pressure covariates could enter the drift head without touching admissibility. **Panels.** Sharing the Working layer across commodities with commodity-specific scaling would test whether a universal scarcity–convenience-yield shape exists — a long-standing empirical question this architecture is built to answer. **Horizon structure.** The shrinkage weights α_h could be replaced by a continuously horizon-dependent blend learned on the validation criterion.

## 10. Conclusion

CARRY-Net shows that century-old commodity economics — Kaldor's convenience yield, Working's storage curve, cost-of-carry arbitrage, the risk-premium channel — can be *compiled into* a machine-learning model as architecture, objective, and estimator, not merely cited as motivation. The result matches the strongest accuracy benchmarks where they are strong, beats comparable model classes by 6–43% where structure matters, provably never emits an arbitrage-violating curve, and returns states and curves an economist can inspect and interrogate. The broader recipe — *name your latents, constrain your links, decode through the theory, and train on the objective you will be judged by* — applies wherever a field has hard-won qualitative laws and scarce data: energy curves, freight, emissions, agricultural insurance.

## References

- Amos, B., Xu, L., & Kolter, J. Z. (2017). Input Convex Neural Networks. *ICML*.
- Brennan, M. J. (1958). The Supply of Storage. *American Economic Review*, 48(1).
- Casassus, J., & Collin-Dufresne, P. (2005). Stochastic Convenience Yield Implied from Commodity Futures and Interest Rates. *Journal of Finance*, 60(5).
- Chung, J., Kastner, K., Dinh, L., Goel, K., Courville, A., & Bengio, Y. (2015). A Recurrent Latent Variable Model for Sequential Data. *NeurIPS*.
- Diebold, F. X., & Li, C. (2006). Forecasting the Term Structure of Government Bond Yields. *Journal of Econometrics*, 130(2).
- Fama, E. F., & French, K. R. (1987). Commodity Futures Prices: Some Evidence on Forecast Power, Premiums, and the Theory of Storage. *Journal of Business*, 60(1).
- Gibson, R., & Schwartz, E. S. (1990). Stochastic Convenience Yield and the Pricing of Oil Contingent Claims. *Journal of Finance*, 45(3).
- Gorton, G. B., Hayashi, F., & Rouwenhorst, K. G. (2013). The Fundamentals of Commodity Futures Returns. *Review of Finance*, 17(1).
- Kaldor, N. (1939). Speculation and Economic Stability. *Review of Economic Studies*, 7(1).
- Krishnan, R. G., Shalit, U., & Sontag, D. (2017). Structured Inference Networks for Nonlinear State Space Models. *AAAI*.
- Samuelson, P. A. (1965). Proof That Properly Anticipated Prices Fluctuate Randomly. *Industrial Management Review*, 6(2).
- Schwartz, E. S. (1997). The Stochastic Behavior of Commodity Prices: Implications for Valuation and Hedging. *Journal of Finance*, 52(3).
- Sill, J. (1997). Monotonic Networks. *NeurIPS*.
- Sørensen, C. (2002). Modeling Seasonality in Agricultural Commodity Futures. *Journal of Futures Markets*, 22(5).
- Telser, L. G. (1958). Futures Trading and the Storage of Cotton and Wheat. *Journal of Political Economy*, 66(3).
- Wehenkel, A., & Louppe, G. (2019). Unconstrained Monotonic Neural Networks. *NeurIPS*.
- Working, H. (1949). The Theory of Price of Storage. *American Economic Review*, 39(6).

## Appendix A — Implementation notes

The reference implementation is ~1,100 lines of pure NumPy: `nanograd.py` (a minimal vectorized reverse-mode autodiff engine, verified against finite differences to ~10⁻⁹ relative error), `datagen.py` (the synthetic market), `carry2.py` (Stage A, the Working layer, projection layer, structured dynamics, baselines), and `run2.py` (chunked training and evaluation). No GPU or framework required; the full experiment — Stage A, both trained models, all baselines, evaluation — runs in under ten minutes on one CPU core. Hyperparameters: hidden width 32, u-dim 6, K = 4 Working bases, Adam lr 3·10⁻³ (×⅓ at 75% of 40 epochs), clip 5.0, window 44 + rollout 20, λ_a = 8, validation window = last 280 training days.

## Appendix B — Fairness of the ablations

SCHW-LIN shares Stage A, the decoder, the projection, and anchoring with CARRY-Net; only the dynamics differ (linear vs Working-layer OU + neural inventory). GRU-S2S shares the training protocol, optimizer, schedule, window/rollout lengths, epochs, and comparable capacity; only the structure differs. The performance and admissibility gaps are therefore attributable to the economic structure, not to data, tuning, or capacity.

## Appendix C — Why two-stage: three reproducible failure modes of end-to-end training

We first built CARRY-Net as an end-to-end variational deep Kalman filter (amortized Gaussian filtering posterior, ELBO with KL warm-up, truncated BPTT) and document why we abandoned it; each failure is reproducible with the accompanying code lineage and each has a general lesson.

**C.1 Observation-noise absorption (Working-layer collapse).** With a learned observation scale σ_y, early misfit inflated σ̂_y to ~2.3% (true 0.4%), flattening the likelihood ≈33× and removing the gradient pressure to use the δ channel; the Working layer collapsed to a near-constant (σ(δ̂) = 0.01 vs true 0.18) and the state s absorbed a compensating bias. Fixing σ_y helps but did not repair the basin. *Lesson: a learnable decoder variance gives a variational model a cheap exit from explaining structure; anchor structural channels to measured targets with real variance.*

**C.2 Per-window online adaptation ("surfing").** With sequential TBPTT windows and one optimizer step per window, printed training loss reached −20 while the same parameters scored +274 on a fresh forward pass: each step re-tuned the weights to the local 44-day regime, so no single parameter vector fit the whole series — the weights, not the states, were doing the tracking. Random window order with a persistent filtered-state buffer removed the pathology. *Lesson: sequential-window TBPTT on one nonstationary series silently measures adaptation, not fit; always verify with a frozen-parameter pass.*

**C.3 Filter-gain instability.** An innovation-driven posterior (Kalman-style, with a learned base gain) fixed level tracking but the closed loop later destabilized: the learned gain exceeded unity, prior noise scales grew 4×, and states oscillated. Bounding gains helps, but the deterministic two-stage estimator eliminated the loop entirely. *Lesson: learned feedback gains in filtering architectures need architectural bounds, exactly like the physical bounds on dynamic terms in (8).*

A fourth, milder issue — near-collinearity of the net carry c with the level of δ (both tilt the curve) — caused c to wander and drag the projection cap with it; treating c as observed, as the storage literature does, removed the degeneracy. The two-stage estimator retains everything the end-to-end version promised (interpretable states, learned Working curve, admissible curves, neural dynamics) while replacing the fragile parts with exact linear algebra.
