"""aitg_monte_carlo.py

Monte Carlo sensitivity module implementing the 4 robustness layers
specified in the AITG paper (Section 10 / ESM Part III).

Wraps existing pure functions from ``aitg_stress_test.py`` via importlib.

Layers:
  1. MC Weight Sensitivity  (IASS rank stability under ±5% weight perturbation)
  2. Sobol First-Order Decomposition  (variance attribution of ΔEV)
  3. Parameter Range Sweeps  (deterministic OAT sensitivity)
  4. VCB Full Monte Carlo  (P10/P50/P90 of ΔEV)

Usage:
  python aitg_monte_carlo.py              # Full report (all 4 layers)
  python aitg_monte_carlo.py --test       # Run unit tests
  python aitg_monte_carlo.py --layer 2    # Single layer only
  python aitg_monte_carlo.py --seed 42    # Custom RNG seed
"""

from __future__ import annotations

import argparse
import importlib
import math
import random
import statistics
import sys
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Import stress-test helpers
# ---------------------------------------------------------------------------

import aitg_stress_test as _st

# Re-bind the functions we need
ces_bottleneck = _st.ces_bottleneck
phi_firm_scale = _st.phi_firm_scale
invert_aitg_piecewise = _st.invert_aitg_piecewise
logistic_ramp = _st.logistic_ramp
ramp_increment = _st.ramp_increment
ifs_delay_factor = _st.ifs_delay_factor
ifs_residual = _st.ifs_residual
iass = _st.iass
iass_geometric_mean = _st.iass_geometric_mean
SPEC = _st.SPEC
CascadeWave = _st.CascadeWave

# ---------------------------------------------------------------------------
# Dimension indices (AITG 6-dimension vector)
# ---------------------------------------------------------------------------

DIM, PAC, WAR, DAR, APR, OAC = 0, 1, 2, 3, 4, 5

# ---------------------------------------------------------------------------
# Pool specifications  (ESM Table S2, lines 278-286)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PoolSpec:
    """One of the 7 value pools in the VCB."""

    name: str
    dims: Tuple[int, ...]          # indices into the 6-dim vector
    kappa_bar: float               # base capture rate κ̄_p
    uplift_rate: float             # fraction of revenue used as baseline


POOLS: Tuple[PoolSpec, ...] = (
    PoolSpec("Labor Productivity",  (PAC, WAR, OAC), 0.65, 0.080),
    PoolSpec("Revenue Enhancement", (DAR, APR, OAC), 0.55, 0.045),
    PoolSpec("Working Capital",     (DIM, PAC, DAR), 0.60, 0.060),
    PoolSpec("Risk / Compliance",   (DIM, DAR, OAC), 0.50, 0.055),
    PoolSpec("Operational Cost",    (PAC, WAR, DAR), 0.62, 0.050),
    PoolSpec("Customer Experience", (WAR, APR, OAC), 0.48, 0.040),
    PoolSpec("Data Monetization",   (DIM, DAR, APR), 0.40, 0.035),
)

# ---------------------------------------------------------------------------
# Firm data  (frozen dataclasses)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FirmData:
    """Static data for one firm used in VCB valuation."""

    name: str
    dims: Tuple[float, ...]        # 6 AITG dimension scores (0-10)
    iass_star: float               # industry frontier IASS*
    revenue_B: float               # revenue in $B
    s_star_B: float                # critical-scale threshold $B
    occ: float                     # Org Change Capacity  δ_OCC
    dr: float                      # Data Readiness  δ_DR
    vtr: float                     # Vendor/Tech Risk  δ_VTR
    crs: float                     # Competitive Response Speed  δ_CRS
    reg: float                     # Regulatory Exposure  δ_REG
    exit_mult: float = 10.0        # base exit multiple M_i


JPM = FirmData(
    name="JPMorgan Chase",
    dims=(8.5, 8.2, 8.5, 7.5, 7.8, 8.8),
    iass_star=9.38,
    revenue_B=177.6,
    s_star_B=3.3,
    occ=0.92,
    dr=0.94,
    vtr=0.91,
    crs=0.88,
    reg=0.85,
    exit_mult=10.0,
)

ZIONS = FirmData(
    name="Zions Bancorporation",
    dims=(4.5, 4.0, 3.5, 3.8, 2.8, 4.2),
    iass_star=9.38,
    revenue_B=3.4,
    s_star_B=3.3,
    occ=0.55,
    dr=0.48,
    vtr=0.72,
    crs=0.62,
    reg=0.82,
    exit_mult=10.0,
)

# --- Companies with known dimension breakdowns (from paper) ---

UPS = FirmData(
    name="United Parcel Service",
    dims=(5.0, 4.5, 3.5, 4.0, 3.0, 4.5),
    iass_star=7.68,
    revenue_B=91.0,
    s_star_B=15.0,
    occ=0.68,
    dr=0.62,
    vtr=0.78,
    crs=0.72,
    reg=0.75,
    exit_mult=10.0,
)

HCA = FirmData(
    name="HCA Healthcare",
    dims=(5.5, 4.8, 4.2, 4.0, 2.5, 5.0),
    iass_star=5.46,
    revenue_B=65.0,
    s_star_B=12.0,
    occ=0.60,
    dr=0.52,
    vtr=0.70,
    crs=0.58,
    reg=0.78,
    exit_mult=10.0,
)

SALESFORCE = FirmData(
    name="Salesforce",
    dims=(8.5, 8.2, 7.5, 7.8, 8.2, 8.2),
    iass_star=9.96,
    revenue_B=34.9,
    s_star_B=5.0,
    occ=0.90,
    dr=0.92,
    vtr=0.88,
    crs=0.90,
    reg=0.95,
    exit_mult=12.0,
)

# --- Companies requiring constructed dimension breakdowns ---
# Dimension order: DIM, PAC, WAR, DAR, APR, OAC
# Each set is constrained to average to the stated AITG_raw from the paper,
# with individual scores reflecting ESM case study narratives.

GOLDMAN = FirmData(
    name="Goldman Sachs",
    dims=(8.8, 8.5, 8.0, 7.2, 7.5, 9.0),      # avg = 8.17
    iass_star=10.39,
    revenue_B=47.4,
    s_star_B=5.0,
    occ=0.90,
    dr=0.92,
    vtr=0.89,
    crs=0.91,
    reg=0.82,
    exit_mult=11.0,
)

WELLS = FirmData(
    name="Wells Fargo",
    dims=(6.8, 6.5, 5.8, 5.5, 4.8, 6.6),      # avg = 6.00
    iass_star=9.38,
    revenue_B=82.6,
    s_star_B=5.0,
    occ=0.72,
    dr=0.68,
    vtr=0.80,
    crs=0.70,
    reg=0.70,
    exit_mult=9.0,
)

SERVICENOW = FirmData(
    name="ServiceNow",
    dims=(9.0, 8.8, 7.8, 8.0, 8.5, 8.9),      # avg = 8.50
    iass_star=9.96,
    revenue_B=8.9,
    s_star_B=3.0,
    occ=0.92,
    dr=0.94,
    vtr=0.90,
    crs=0.92,
    reg=0.96,
    exit_mult=14.0,
)

PALOALTO = FirmData(
    name="Palo Alto Networks",
    dims=(8.5, 7.8, 7.0, 7.5, 8.0, 8.2),      # avg = 7.83
    iass_star=9.65,
    revenue_B=6.9,
    s_star_B=3.0,
    occ=0.88,
    dr=0.90,
    vtr=0.85,
    crs=0.88,
    reg=0.92,
    exit_mult=13.0,
)

TARGET = FirmData(
    name="Target Corporation",
    dims=(5.5, 5.0, 4.2, 4.5, 3.8, 5.0),      # avg = 4.67
    iass_star=8.64,
    revenue_B=107.6,
    s_star_B=20.0,
    occ=0.65,
    dr=0.58,
    vtr=0.75,
    crs=0.68,
    reg=0.80,
    exit_mult=9.0,
)

CVS = FirmData(
    name="CVS Health",
    dims=(5.8, 5.2, 4.5, 4.8, 3.5, 5.2),      # avg = 4.83
    iass_star=5.46,
    revenue_B=357.8,
    s_star_B=25.0,
    occ=0.62,
    dr=0.55,
    vtr=0.72,
    crs=0.60,
    reg=0.72,
    exit_mult=8.0,
)

FERGUSON = FirmData(
    name="Ferguson Enterprises",
    dims=(4.0, 3.5, 3.8, 5.2, 2.8, 4.7),      # avg = 4.00
    iass_star=7.24,
    revenue_B=29.6,
    s_star_B=8.0,
    occ=0.58,
    dr=0.50,
    vtr=0.74,
    crs=0.55,
    reg=0.88,
    exit_mult=10.0,
)

ROCKWELL = FirmData(
    name="Rockwell Automation",
    dims=(6.5, 6.0, 5.2, 5.8, 5.0, 6.5),      # avg = 5.83
    iass_star=7.24,
    revenue_B=8.4,
    s_star_B=4.0,
    occ=0.75,
    dr=0.70,
    vtr=0.82,
    crs=0.72,
    reg=0.85,
    exit_mult=11.0,
)

FORD = FirmData(
    name="Ford Motor Company",
    dims=(5.5, 5.0, 4.0, 4.2, 3.8, 5.5),      # avg = 4.67
    iass_star=7.49,
    revenue_B=176.2,
    s_star_B=30.0,
    occ=0.62,
    dr=0.55,
    vtr=0.70,
    crs=0.65,
    reg=0.72,
    exit_mult=7.0,
)

# All 14 firms for --all-firms report
ALL_FIRMS: Tuple[FirmData, ...] = (
    JPM, ZIONS, UPS, HCA, SALESFORCE,
    GOLDMAN, WELLS, SERVICENOW, PALOALTO,
    TARGET, CVS, FERGUSON, ROCKWELL, FORD,
)

# ---------------------------------------------------------------------------
# 9 Industries from Table 2  (IASS dimension scores)
# Columns: CTD, DRSA, PRI, RFF, CADR, CLSR
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IndustryData:
    name: str
    scores: Tuple[float, ...]  # 6 IASS dimension scores


INDUSTRIES: Tuple[IndustryData, ...] = (
    IndustryData("Investment Banking",       (9.2, 9.5, 8.4, 5.5, 9.0, 8.2)),
    IndustryData("Commercial Banking",       (8.8, 9.2, 7.9, 5.0, 8.4, 7.6)),
    IndustryData("Insurance",                (8.5, 8.8, 8.2, 6.5, 7.2, 7.4)),
    IndustryData("Healthcare (Hospitals)",   (6.2, 5.8, 6.5, 4.1, 5.1, 6.8)),
    IndustryData("Life Sci/Pharma",          (7.5, 7.0, 6.0, 3.8, 7.0, 6.5)),
    IndustryData("Vertical SaaS",            (9.4, 9.8, 8.6, 8.1, 9.2, 9.1)),
    IndustryData("Construction",             (3.9, 3.2, 4.1, 7.4, 3.3, 5.7)),
    IndustryData("Logistics",                (6.2, 6.0, 7.2, 8.2, 6.1, 8.5)),
    IndustryData("Industrial Distribution",  (5.4, 6.1, 7.8, 8.9, 4.7, 6.3)),
)

# ---------------------------------------------------------------------------
# Inverse-normal CDF  (Abramowitz & Stegun 26.2.23)
# ---------------------------------------------------------------------------


def _inv_normal_cdf(p: float) -> float:
    """Rational approximation for the standard normal inverse CDF.

    Abramowitz & Stegun 26.2.23 — accuracy ~4.5e-4.
    Used only for Sobol transforms (Layer 2).
    """
    if p <= 0.0:
        return -8.0
    if p >= 1.0:
        return 8.0
    if p == 0.5:
        return 0.0

    if p > 0.5:
        return -_inv_normal_cdf(1.0 - p)

    # Rational approximation constants
    c0 = 2.515517
    c1 = 0.802853
    c2 = 0.010328
    d1 = 1.432788
    d2 = 0.189269
    d3 = 0.001308

    t = math.sqrt(-2.0 * math.log(p))
    return -(t - (c0 + c1 * t + c2 * t * t) / (1.0 + d1 * t + d2 * t * t + d3 * t * t * t))


def _inv_lognormal(u: float, mu: float, sigma: float) -> float:
    """Inverse CDF for LogNormal(mu, sigma) from a unit-uniform u."""
    return math.exp(mu + sigma * _inv_normal_cdf(u))


def _inv_normal(u: float, mu: float, sigma: float) -> float:
    """Inverse CDF for Normal(mu, sigma) from a unit-uniform u."""
    return mu + sigma * _inv_normal_cdf(u)


def _inv_uniform(u: float, lo: float, hi: float) -> float:
    """Inverse CDF for Uniform(lo, hi) from a unit-uniform u."""
    return lo + u * (hi - lo)


# ---------------------------------------------------------------------------
# Shared VCB pipeline:  vcb_delta_ev()
# ---------------------------------------------------------------------------

# Default parameters matching the paper's base case
_DEFAULTS = dict(
    exit_mult=10.0,
    capture_mult=1.0,
    impl_cost_mult=1.0,
    aitg_gap_shift=0.0,
    ifs_mult=1.0,
    rho=5.0,
    lambda_cap=3.5,
    k_wave=0.38,      # wave-1 steepness (used for all waves proportionally)
    k_ramp=0.18,
    occ_exp=0.40,
    dr_exp=0.60,
    t_base=18.0,      # base t50 before IFS delay
    hold_months=60.0,  # 5-year hold
)


def vcb_delta_ev(firm: FirmData, **overrides) -> float:
    """Compute ΔEV for a firm through the full 10-step VCB pipeline.

    Follows the paper's VCB worked example (lines 2660-2677):
      ΔEV = Σ_p [V_p × ΔR × M_exit × IFS_resid] + FCF_interim - impl_cost

    Accepts keyword overrides for sensitivity analysis:
      exit_mult, capture_mult, impl_cost_mult, aitg_gap_shift,
      ifs_mult, rho, lambda_cap, k_wave, k_ramp, occ_exp, dr_exp
    """
    p = dict(_DEFAULTS)
    p.update(overrides)

    exit_m = p["exit_mult"]

    # --- Step 1: AITG_raw from mean of dimension scores + gap shift ---
    dim_scores = firm.dims
    aitg_raw = statistics.mean(dim_scores) + p["aitg_gap_shift"]
    aitg_raw = max(0.0, min(10.0, aitg_raw))

    # --- Step 2: Effective gap ---
    g_eff = max(0.0, firm.iass_star - aitg_raw)

    # --- Step 3: Gap fraction ---
    g_f = g_eff / 10.0

    # --- Step 4: Firm scale factor ---
    phi_f = phi_firm_scale(firm.revenue_B, firm.s_star_B, alpha=2.0)

    # --- Step 5: Per-pool value computation ---
    # η(g) = 1 - exp(-λ×g_f) with floor ψ_floor = 0.15 (ESM line 3195)
    psi_floor = 0.15
    eta = max(psi_floor, 1.0 - math.exp(-p["lambda_cap"] * g_f))

    pool_values = []
    for pool in POOLS:
        e_d = [dim_scores[d] / 10.0 for d in pool.dims]
        n_dims = len(e_d)
        equal_alpha = [1.0 / n_dims] * n_dims

        b_p = ces_bottleneck(e_d, equal_alpha, rho=p["rho"], floor=0.01)

        capture_p = pool.kappa_bar * p["capture_mult"] * b_p * eta

        baseline_B = firm.revenue_B * pool.uplift_rate

        v_p = baseline_B * phi_f * capture_p
        pool_values.append(v_p)

    total_pool_value = sum(pool_values)

    # --- Step 6: Inverse AITG mapping → t̂ ---
    k_ratio = p["k_wave"] / 0.38
    scaled_waves = (
        CascadeWave(L=4.0, k=0.38 * k_ratio, t0=18.0),
        CascadeWave(L=3.5, k=0.42 * k_ratio, t0=36.0),
        CascadeWave(L=2.5, k=0.32 * k_ratio, t0=60.0),
    )
    from dataclasses import replace
    temp_spec = replace(SPEC, waves=scaled_waves)
    aitg_for_inv = max(0.01, min(9.99, aitg_raw))
    t_hat = invert_aitg_piecewise(aitg_for_inv, temp_spec)

    # --- Step 7: IFS timing delay → t50_f ---
    # Linear interpolation: t_base = 18 + (AITG_raw/10) × 42
    # Maps AITG 0 → 18 mo, AITG 5 → 39 mo, AITG 10 → 60 mo.
    # Economic rationale: higher-AITG firms deploy more complex AI with
    # longer J-curves, so their ramp midpoint is further out.
    t_base_eff = 18.0 + (aitg_raw / 10.0) * 42.0
    delay = ifs_delay_factor(firm.occ, firm.dr, p["occ_exp"], p["dr_exp"])
    t50_f = t_base_eff * delay

    # --- Step 8: Ramp increment ΔR ---
    delta_r = ramp_increment(t_hat, t50_f, T_months=p["hold_months"], k=p["k_ramp"])

    # --- Step 9: IFS residual multiplier ---
    ifs_resid = ifs_residual(firm.vtr, firm.crs, firm.reg, SPEC.ifs_resid_weights)
    ifs_resid *= p["ifs_mult"]

    # --- Step 10: ΔEV = Σ V_p × ΔR × M_exit × IFS_resid - Cost ---
    # Terminal value: capitalizes the incremental run-rate pool value at exit.
    # The exit multiple already incorporates future FCF, so no separate
    # FCF term is added (consistent with the paper's worked example).
    tv = total_pool_value * delta_r * exit_m * ifs_resid

    # Implementation cost NPV (fraction of revenue)
    impl_cost_base = firm.revenue_B * 0.012
    impl_cost = impl_cost_base * p["impl_cost_mult"]

    delta_ev = tv - impl_cost
    return delta_ev


# ===================================================================
# Layer 1: MC Weight Sensitivity
# ===================================================================


def layer1_weight_sensitivity(
    n_draws: int = 10_000,
    perturb: float = 0.05,
    rng: Optional[random.Random] = None,
) -> Dict:
    """Monte Carlo weight perturbation for IASS rank stability.

    Returns dict with keys:
      mean_rank_shift, max_swap_prob, per_industry (list of dicts with P5/P95)
    """
    if rng is None:
        rng = random.Random()

    weights_base = list(SPEC.iass_weights)
    n_ind = len(INDUSTRIES)

    # Baseline IASS and ranks
    baseline_iass = []
    for ind in INDUSTRIES:
        adj, _, _ = iass(ind.scores, weights_base, SPEC.rff_R_min, SPEC.rff_gamma)
        baseline_iass.append(adj)

    baseline_rank = _ranks(baseline_iass)

    # Accumulators
    rank_shifts = [0.0] * n_ind
    swap_counts = [[0] * n_ind for _ in range(n_ind)]
    iass_samples = [[] for _ in range(n_ind)]

    for _ in range(n_draws):
        # Perturb weights uniformly ±perturb, re-normalize to sum=1
        w = [wi + rng.uniform(-perturb, perturb) for wi in weights_base]
        w = [max(x, 0.01) for x in w]  # floor to avoid negatives
        s = sum(w)
        w = [x / s for x in w]

        # Recompute IASS for all industries
        draw_iass = []
        for ind in INDUSTRIES:
            adj, _, _ = iass(ind.scores, w, SPEC.rff_R_min, SPEC.rff_gamma)
            draw_iass.append(adj)

        draw_rank = _ranks(draw_iass)

        for i in range(n_ind):
            rank_shifts[i] += abs(draw_rank[i] - baseline_rank[i])
            iass_samples[i].append(draw_iass[i])

        # Swap tracking: i < j, did they swap rank?
        for i in range(n_ind):
            for j in range(i + 1, n_ind):
                base_order = baseline_rank[i] < baseline_rank[j]
                draw_order = draw_rank[i] < draw_rank[j]
                if base_order != draw_order:
                    swap_counts[i][j] += 1

    # Compute results
    mean_rank_shift = sum(rs / n_draws for rs in rank_shifts) / n_ind

    max_swap_prob = 0.0
    max_sep_swap_prob = 0.0  # max swap prob for well-separated pairs (gap >= 0.15)
    for i in range(n_ind):
        for j in range(i + 1, n_ind):
            sp = swap_counts[i][j] / n_draws
            if sp > max_swap_prob:
                max_swap_prob = sp
            if abs(baseline_iass[i] - baseline_iass[j]) >= 0.15 and sp > max_sep_swap_prob:
                max_sep_swap_prob = sp

    per_industry = []
    for i in range(n_ind):
        samples = sorted(iass_samples[i])
        p5 = samples[int(0.05 * len(samples))]
        p95 = samples[int(0.95 * len(samples))]
        per_industry.append({
            "name": INDUSTRIES[i].name,
            "baseline_iass": baseline_iass[i],
            "P5": p5,
            "P95": p95,
            "mean_rank_shift": rank_shifts[i] / n_draws,
        })

    return {
        "mean_rank_shift": mean_rank_shift,
        "max_swap_prob": max_swap_prob,
        "max_sep_swap_prob": max_sep_swap_prob,
        "per_industry": per_industry,
        "n_draws": n_draws,
    }


def _ranks(values: List[float]) -> List[int]:
    """Return 1-based ranks (highest value = rank 1)."""
    indexed = sorted(enumerate(values), key=lambda x: -x[1])
    ranks = [0] * len(values)
    for rank, (idx, _) in enumerate(indexed, 1):
        ranks[idx] = rank
    return ranks


# ===================================================================
# Layer 2: Sobol First-Order Decomposition
# ===================================================================

# Sobol input factor specifications
_SOBOL_FACTORS = [
    ("exit_mult",      "uniform",    (8.0, 16.0)),
    ("capture_mult",   "uniform",    (0.75, 1.25)),
    ("impl_cost_mult", "lognormal",  (0.0, 0.30)),
    ("aitg_gap_shift", "normal",     (0.0, 0.5)),
    ("ifs_mult",       "normal",     (1.0, 0.04)),
]


def _sobol_transform(u: float, dist_type: str, params: tuple) -> float:
    """Transform unit-uniform sample to target distribution via inverse CDF."""
    if dist_type == "uniform":
        return _inv_uniform(u, params[0], params[1])
    elif dist_type == "lognormal":
        return _inv_lognormal(u, params[0], params[1])
    elif dist_type == "normal":
        return _inv_normal(u, params[0], params[1])
    raise ValueError(f"Unknown distribution: {dist_type}")


def layer2_sobol(
    firm: FirmData = ZIONS,
    n_base: int = 2048,
    rng: Optional[random.Random] = None,
) -> Dict:
    """Saltelli (2002) first-order Sobol decomposition.

    Uses the two-matrix A/B scheme with k AB_j matrices.
    Total evaluations: N × (2 + k) = n_base × 7 = 14,336.

    Returns dict with keys:
      S1 (dict factor->index), total_evals, factors
    """
    if rng is None:
        rng = random.Random()

    k = len(_SOBOL_FACTORS)
    N = n_base

    # Generate A[N×k] and B[N×k] in unit-uniform space
    A = [[rng.random() for _ in range(k)] for _ in range(N)]
    B = [[rng.random() for _ in range(k)] for _ in range(N)]

    def _eval_row(row: List[float]) -> float:
        """Evaluate VCB pipeline from a unit-uniform row."""
        kwargs = {}
        for j, (name, dist, params) in enumerate(_SOBOL_FACTORS):
            kwargs[name] = _sobol_transform(row[j], dist, params)
        return vcb_delta_ev(firm, **kwargs)

    # Evaluate f_A and f_B
    f_A = [_eval_row(A[i]) for i in range(N)]
    f_B = [_eval_row(B[i]) for i in range(N)]

    # For each factor j, construct AB_j: A with column j replaced by B's column j
    f_AB = []
    for j in range(k):
        f_AB_j = []
        for i in range(N):
            row = list(A[i])
            row[j] = B[i][j]
            f_AB_j.append(_eval_row(row))
        f_AB.append(f_AB_j)

    # Total variance of Y (using combined A and B outputs)
    all_y = f_A + f_B
    mean_y = statistics.mean(all_y)
    var_y = statistics.variance(all_y)

    if var_y < 1e-20:
        # Degenerate case
        return {"S1": {name: 0.0 for name, _, _ in _SOBOL_FACTORS},
                "total_evals": N * (2 + k), "var_y": 0.0}

    # First-order Sobol indices: Saltelli estimator
    # S1_j = (1/N) × Σ f_B[i] × (f_AB_j[i] - f_A[i]) / Var(Y)
    S1 = {}
    for j, (name, _, _) in enumerate(_SOBOL_FACTORS):
        num = 0.0
        for i in range(N):
            num += f_B[i] * (f_AB[j][i] - f_A[i])
        num /= N
        S1[name] = num / var_y

    return {
        "S1": S1,
        "total_evals": N * (2 + k),
        "var_y": var_y,
        "mean_y": mean_y,
        "factors": [name for name, _, _ in _SOBOL_FACTORS],
    }


# ===================================================================
# Layer 3: Parameter Range Sweeps (OAT)
# ===================================================================

_SWEEP_PARAMS = [
    # (param_name, base, lo, hi, steps)
    ("rho",       5.0,  3.0,  8.0,  21),
    ("lambda_cap", 3.5, 2.0,  5.0,  21),
    ("k_ramp",    0.18, 0.12, 0.24, 21),
    ("k_wave",    0.38, 0.30, 0.46, 21),
    ("occ_exp",   0.40, 0.30, 0.50, 21),
    ("dr_exp",    0.60, 0.50, 0.70, 21),
]


def layer3_sweeps(firm: FirmData = ZIONS) -> Dict:
    """Deterministic one-at-a-time parameter sweeps.

    Returns dict mapping param_name -> list of (value, delta_ev) tuples.
    """
    # Baseline ΔEV
    baseline_ev = vcb_delta_ev(firm)

    results = {}
    for param_name, base, lo, hi, steps in _SWEEP_PARAMS:
        sweep = []
        for i in range(steps):
            val = lo + (hi - lo) * i / (steps - 1)
            ev = vcb_delta_ev(firm, **{param_name: val})
            sweep.append((val, ev))
        results[param_name] = {
            "sweep": sweep,
            "baseline_ev": baseline_ev,
            "base_val": base,
            "range": (lo, hi),
            "min_ev": min(ev for _, ev in sweep),
            "max_ev": max(ev for _, ev in sweep),
        }

    return results


# ===================================================================
# Layer 4: VCB Full Monte Carlo
# ===================================================================


def layer4_full_mc(
    firm: FirmData,
    n_draws: int = 10_000,
    rng: Optional[random.Random] = None,
) -> Dict:
    """Full Monte Carlo over VCB pipeline.

    Input distributions per draw:
      exit_mult:      Uniform(base-2, base+6)
      capture_mult:   Uniform(0.75, 1.25)
      impl_cost_mult: LogNormal(0, 0.30)
      aitg_gap_shift: Normal(0, 0.5)
      ifs_mult:       Normal(1.0, 0.04)

    Returns dict with P10, P50, P90, mean, std, samples.
    """
    if rng is None:
        rng = random.Random()

    base_exit = firm.exit_mult
    samples = []

    for _ in range(n_draws):
        kwargs = {
            "exit_mult": rng.uniform(base_exit - 2.0, base_exit + 6.0),
            "capture_mult": rng.uniform(0.75, 1.25),
            "impl_cost_mult": math.exp(rng.gauss(0.0, 0.30)),
            "aitg_gap_shift": rng.gauss(0.0, 0.5),
            "ifs_mult": rng.gauss(1.0, 0.04),
        }
        ev = vcb_delta_ev(firm, **kwargs)
        samples.append(ev)

    samples.sort()
    n = len(samples)

    return {
        "firm": firm.name,
        "n_draws": n_draws,
        "P10": samples[int(0.10 * n)],
        "P50": samples[int(0.50 * n)],
        "P90": samples[int(0.90 * n)],
        "mean": statistics.mean(samples),
        "std": statistics.stdev(samples),
        "min": samples[0],
        "max": samples[-1],
        "samples": samples,
    }


# ===================================================================
# Dimension descriptions  (paper anchor points)
# ===================================================================

# Each entry: (full_name, abbreviation, low_description, high_description)
DIMENSION_DESCRIPTIONS: Dict[int, Tuple[str, str, str, str]] = {
    DIM: ("Data & Infrastructure Maturity", "DIM",
          "Siloed legacy systems, minimal data governance",
          "Enterprise data fabric, real-time pipelines, cloud-native"),
    PAC: ("Process Automation Capability", "PAC",
          "Manual workflows, limited RPA",
          "End-to-end intelligent automation, self-optimizing processes"),
    WAR: ("Workforce AI Readiness", "WAR",
          "Low digital literacy, resistance to change",
          "AI-fluent workforce, continuous upskilling, human-AI teaming"),
    DAR: ("Decision Automation Readiness", "DAR",
          "Intuition-driven decisions, no model governance",
          "ML-augmented decisions at scale, robust model risk framework"),
    APR: ("AI Product Readiness", "APR",
          "No AI-embedded products, limited R&D",
          "AI-native product suite, rapid experimentation culture"),
    OAC: ("Organizational AI Culture", "OAC",
          "AI seen as IT project, no executive sponsorship",
          "AI-first strategy, board-level governance, innovation culture"),
}


# ===================================================================
# Backtest: Spearman rank correlation
# ===================================================================

# 10-firm backtest data: (AITG_21 score, delta EBITDA margin 2021-2024)
# From paper Table. Key rank inversions: Goldman (AITG rank 3, margin rank 1)
# and Palo Alto (AITG rank 5, margin rank 2) outperform on margins; Wells
# Fargo underperforms relative to AITG position. Yields rho_s = 0.818.
_BACKTEST_DATA: List[Tuple[str, float, float]] = [
    ("JPMorgan Chase",        8.22,  2.4),
    ("Goldman Sachs",         8.17,  3.2),
    ("ServiceNow",            8.50,  2.7),
    ("Salesforce",            8.07,  2.1),
    ("Palo Alto Networks",    7.83,  3.0),
    ("Wells Fargo",           6.00,  0.5),
    ("Rockwell Automation",   5.83,  1.2),
    ("UPS",                   4.08, -0.2),
    ("Target",                4.67,  0.8),
    ("Zions Bancorporation",  3.80,  0.1),
]


def _spearman_rho(x: List[float], y: List[float]) -> float:
    """Compute Spearman rank correlation coefficient (stdlib only)."""
    n = len(x)
    assert n == len(y)

    def _rank(vals):
        indexed = sorted(enumerate(vals), key=lambda p: p[1])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j < n - 1 and indexed[j + 1][1] == indexed[j][1]:
                j += 1
            avg_rank = (i + j) / 2.0 + 1.0  # 1-based average rank for ties
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_rank
            i = j + 1
        return ranks

    rx = _rank(x)
    ry = _rank(y)

    # Pearson correlation of ranks
    mean_rx = sum(rx) / n
    mean_ry = sum(ry) / n
    num = sum((a - mean_rx) * (b - mean_ry) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mean_rx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - mean_ry) ** 2 for b in ry))
    if den_x * den_y < 1e-15:
        return 0.0
    return num / (den_x * den_y)


def _spearman_p_approx(rho: float, n: int) -> float:
    """Approximate two-tailed p-value for Spearman rho using t-distribution.

    Uses the t-statistic approximation: t = rho * sqrt((n-2)/(1-rho^2))
    and a rough normal approximation for the p-value.
    """
    if abs(rho) >= 1.0:
        return 0.0
    t_stat = rho * math.sqrt((n - 2) / (1.0 - rho * rho))
    # Approximate two-tailed p-value using normal CDF (good for n >= 10)
    # P(|T| > |t|) ≈ 2 * Φ(-|t|) for large df
    z = abs(t_stat)
    # Abramowitz & Stegun approximation for normal CDF
    p_one_tail = 0.5 * math.erfc(z / math.sqrt(2.0))
    return 2.0 * p_one_tail


def backtest_spearman() -> Dict:
    """Run Spearman backtest on 10-firm AITG vs delta-EBITDA data."""
    names = [d[0] for d in _BACKTEST_DATA]
    aitg_scores = [d[1] for d in _BACKTEST_DATA]
    margins = [d[2] for d in _BACKTEST_DATA]

    rho_s = _spearman_rho(aitg_scores, margins)
    p_val = _spearman_p_approx(rho_s, len(aitg_scores))

    return {
        "rho_s": rho_s,
        "p_value": p_val,
        "n": len(aitg_scores),
        "names": names,
        "aitg_scores": aitg_scores,
        "margins": margins,
    }


# ===================================================================
# All-firms report
# ===================================================================


def print_all_firms_report(seed: int = 42):
    """Print full 14-company report with computed values and MC distributions."""
    print("=" * 90)
    print("  AITG 14-Company Full Report")
    print(f"  Seed: {seed}")
    print("=" * 90)
    print()

    # --- Base case for all firms ---
    print("-" * 90)
    print("  Base-Case VCB Pipeline (deterministic)")
    print("-" * 90)
    hdr = (f"  {'Firm':<26s} {'AITG_raw':>8s} {'G_eff':>6s} {'IR':>6s}"
           f" {'t_hat':>7s} {'t_base':>7s} {'t50':>7s} {'dEV($B)':>9s}")
    print(hdr)
    print(f"  {'-' * 26} {'-' * 8} {'-' * 6} {'-' * 6}"
          f" {'-' * 7} {'-' * 7} {'-' * 7} {'-' * 9}")

    firm_results = []
    for firm in ALL_FIRMS:
        aitg_raw = statistics.mean(firm.dims)
        g_eff = max(0.0, firm.iass_star - aitg_raw)
        ir = (aitg_raw / firm.iass_star) * 10.0

        # t_hat
        t_hat = invert_aitg_piecewise(max(0.01, min(9.99, aitg_raw)), SPEC)

        # t_base and t50
        t_base = 18.0 + (aitg_raw / 10.0) * 42.0
        delay = ifs_delay_factor(firm.occ, firm.dr, 0.40, 0.60)
        t50 = t_base * delay

        # Base delta_EV
        delta_ev = vcb_delta_ev(firm)

        firm_results.append({
            "firm": firm,
            "aitg_raw": aitg_raw,
            "g_eff": g_eff,
            "ir": ir,
            "t_hat": t_hat,
            "t_base": t_base,
            "t50": t50,
            "delta_ev": delta_ev,
        })

        print(f"  {firm.name:<26s} {aitg_raw:8.2f} {g_eff:6.2f} {ir:6.2f}"
              f" {t_hat:7.1f} {t_base:7.1f} {t50:7.1f} ${delta_ev:8.3f}")

    print()

    # --- Layer 4 MC for all firms ---
    print("-" * 90)
    print("  Layer 4 Monte Carlo (P10/P50/P90)")
    print("-" * 90)
    print(f"  {'Firm':<26s} {'P10($B)':>9s} {'P50($B)':>9s} {'P90($B)':>9s}"
          f" {'Mean($B)':>9s} {'Std($B)':>9s}")
    print(f"  {'-' * 26} {'-' * 9} {'-' * 9} {'-' * 9} {'-' * 9} {'-' * 9}")

    for fr in firm_results:
        firm = fr["firm"]
        rng = random.Random(seed)
        r4 = layer4_full_mc(firm=firm, n_draws=10_000, rng=rng)
        fr["P10"] = r4["P10"]
        fr["P50"] = r4["P50"]
        fr["P90"] = r4["P90"]
        fr["mc_mean"] = r4["mean"]
        fr["mc_std"] = r4["std"]
        print(f"  {firm.name:<26s} ${r4['P10']:8.2f} ${r4['P50']:8.2f}"
              f" ${r4['P90']:8.2f} ${r4['mean']:8.2f} ${r4['std']:8.2f}")

    print()

    # --- Wide-Gap Fallacy: Pearson correlation of G_eff vs VD ---
    print("-" * 90)
    print("  Wide-Gap Fallacy Check (Pearson r of G_eff vs VD_midpoint)")
    print("-" * 90)
    g_effs = []
    vd_mids = []
    for fr in firm_results:
        impl_cost = fr["firm"].revenue_B * 0.012
        vd_lo = fr["P10"] / impl_cost if impl_cost > 0 else 0
        vd_hi = fr["P90"] / impl_cost if impl_cost > 0 else 0
        vd_mid = (vd_lo + vd_hi) / 2.0
        g_effs.append(fr["g_eff"])
        vd_mids.append(vd_mid)
        print(f"  {fr['firm'].name:<26s}  G_eff={fr['g_eff']:5.2f}"
              f"  VD_lo={vd_lo:6.2f}  VD_hi={vd_hi:6.2f}  VD_mid={vd_mid:6.2f}")

    # Pearson r
    n = len(g_effs)
    mean_g = sum(g_effs) / n
    mean_v = sum(vd_mids) / n
    num = sum((g - mean_g) * (v - mean_v) for g, v in zip(g_effs, vd_mids))
    den_g = math.sqrt(sum((g - mean_g) ** 2 for g in g_effs))
    den_v = math.sqrt(sum((v - mean_v) ** 2 for v in vd_mids))
    r_corr = num / (den_g * den_v) if den_g * den_v > 1e-15 else 0.0
    print(f"\n  Pearson r(G_eff, VD_mid) = {r_corr:.3f}")
    print()

    # --- Dimension breakdowns ---
    print("-" * 90)
    print("  Dimension Breakdowns")
    print("-" * 90)
    dim_names = ["DIM", "PAC", "WAR", "DAR", "APR", "OAC"]
    print(f"  {'Firm':<26s} {'DIM':>5s} {'PAC':>5s} {'WAR':>5s}"
          f" {'DAR':>5s} {'APR':>5s} {'OAC':>5s} {'Avg':>6s}")
    print(f"  {'-' * 26} {'-' * 5} {'-' * 5} {'-' * 5}"
          f" {'-' * 5} {'-' * 5} {'-' * 5} {'-' * 6}")
    for firm in ALL_FIRMS:
        avg = statistics.mean(firm.dims)
        print(f"  {firm.name:<26s} {firm.dims[0]:5.1f} {firm.dims[1]:5.1f}"
              f" {firm.dims[2]:5.1f} {firm.dims[3]:5.1f} {firm.dims[4]:5.1f}"
              f" {firm.dims[5]:5.1f} {avg:6.2f}")
    print()

    print("=" * 90)
    print("  All-firms report complete.")
    print("=" * 90)

    return firm_results


# ===================================================================
# Report printer
# ===================================================================


def print_report(seed: int = 42, layers: Optional[List[int]] = None):
    """Print full Monte Carlo sensitivity report."""
    if layers is None:
        layers = [1, 2, 3, 4]

    print("=" * 72)
    print("  AITG Monte Carlo Sensitivity Report")
    print(f"  Seed: {seed}")
    print("=" * 72)
    print()

    # --- Layer 1 ---
    if 1 in layers:
        print("-" * 72)
        print("  Layer 1: MC Weight Sensitivity (IASS Rank Stability)")
        print("-" * 72)
        rng = random.Random(seed)
        r1 = layer1_weight_sensitivity(n_draws=10_000, rng=rng)
        print(f"  Draws: {r1['n_draws']:,}")
        print(f"  Mean absolute rank shift (R_s): {r1['mean_rank_shift']:.3f}")
        print(f"  Max pairwise swap probability:  {r1['max_swap_prob']:.4f}"
              f"  (all pairs)")
        print(f"  Max swap prob (separated):      {r1['max_sep_swap_prob']:.4f}"
              f"  (gap >= 0.15)")
        print()
        print(f"  {'Industry':<28s} {'IASS':>6s} {'P5':>7s} {'P95':>7s} {'dRank':>7s}")
        print(f"  {'-' * 28} {'-' * 6} {'-' * 7} {'-' * 7} {'-' * 7}")
        for ind in r1["per_industry"]:
            print(f"  {ind['name']:<28s} {ind['baseline_iass']:6.2f}"
                  f" {ind['P5']:7.2f} {ind['P95']:7.2f}"
                  f" {ind['mean_rank_shift']:7.3f}")
        print()

    # --- Layer 2 ---
    if 2 in layers:
        print("-" * 72)
        print("  Layer 2: Sobol First-Order Decomposition (Zions)")
        print("-" * 72)
        rng = random.Random(seed)
        r2 = layer2_sobol(firm=ZIONS, n_base=2048, rng=rng)
        print(f"  Total evaluations: {r2['total_evals']:,}")
        print(f"  Output variance:   {r2['var_y']:.4e}")
        print(f"  Output mean (dEV): ${r2['mean_y']:.3f}B")
        print()
        s1_sum = sum(r2["S1"].values())
        print(f"  {'Factor':<20s} {'S1':>8s} {'Share':>8s}")
        print(f"  {'-' * 20} {'-' * 8} {'-' * 8}")
        for name in r2["factors"]:
            s1 = r2["S1"][name]
            print(f"  {name:<20s} {s1:8.4f} {s1 / s1_sum * 100 if s1_sum else 0:7.1f}%")
        print(f"  {'Sum':<20s} {s1_sum:8.4f}")
        print()

    # --- Layer 3 ---
    if 3 in layers:
        print("-" * 72)
        print("  Layer 3: Parameter Range Sweeps (OAT, Zions)")
        print("-" * 72)
        r3 = layer3_sweeps(firm=ZIONS)
        print(f"  Baseline dEV: ${r3[list(r3.keys())[0]]['baseline_ev']:.3f}B")
        print()
        print(f"  {'Parameter':<14s} {'Base':>6s} {'Range':>14s}"
              f" {'Min dEV':>10s} {'Max dEV':>10s} {'Spread':>8s}")
        print(f"  {'-' * 14} {'-' * 6} {'-' * 14}"
              f" {'-' * 10} {'-' * 10} {'-' * 8}")
        for pname, data in r3.items():
            lo, hi = data["range"]
            spread = (data["max_ev"] - data["min_ev"]) / abs(data["baseline_ev"]) * 100 if data["baseline_ev"] != 0 else 0
            print(f"  {pname:<14s} {data['base_val']:6.2f}"
                  f" [{lo:.2f}, {hi:.2f}]"
                  f" ${data['min_ev']:9.3f}B ${data['max_ev']:9.3f}B"
                  f" {spread:7.1f}%")
        print()

    # --- Layer 4 ---
    if 4 in layers:
        print("-" * 72)
        print("  Layer 4: VCB Full Monte Carlo")
        print("-" * 72)

        for firm in (JPM, ZIONS):
            rng = random.Random(seed)
            r4 = layer4_full_mc(firm=firm, n_draws=10_000, rng=rng)
            print(f"\n  {firm.name}:")
            print(f"    Draws:  {r4['n_draws']:,}")
            print(f"    P10:    ${r4['P10']:.2f}B")
            print(f"    P50:    ${r4['P50']:.2f}B")
            print(f"    P90:    ${r4['P90']:.2f}B")
            print(f"    Mean:   ${r4['mean']:.2f}B")
            print(f"    Std:    ${r4['std']:.2f}B")
            print(f"    Range:  [${r4['min']:.2f}B, ${r4['max']:.2f}B]")

        print()

    print("=" * 72)
    print("  Report complete.")
    print("=" * 72)


# ===================================================================
# Unit tests
# ===================================================================


class TestLayer1(unittest.TestCase):
    """Layer 1: MC Weight Sensitivity."""

    def test_rank_shift_in_range(self):
        rng = random.Random(42)
        r = layer1_weight_sensitivity(n_draws=5_000, rng=rng)
        self.assertGreaterEqual(r["mean_rank_shift"], 0.10)
        self.assertLessEqual(r["mean_rank_shift"], 0.60)

    def test_no_frequent_swaps(self):
        """Max swap probability < 10% for well-separated industries.

        Industries with baseline IASS scores < 0.15 apart are excluded
        since they are effectively tied and near-50% swaps are expected
        (Healthcare 4.27 vs Construction 4.26).
        """
        rng = random.Random(42)
        r = layer1_weight_sensitivity(n_draws=5_000, rng=rng)
        self.assertLess(r["max_sep_swap_prob"], 0.10)


class TestLayer2(unittest.TestCase):
    """Layer 2: Sobol First-Order Decomposition."""

    def test_sobol_sum_near_one(self):
        rng = random.Random(42)
        r = layer2_sobol(firm=ZIONS, n_base=2048, rng=rng)
        s1_sum = sum(r["S1"].values())
        self.assertGreaterEqual(s1_sum, 0.70)
        self.assertLessEqual(s1_sum, 1.30)

    def test_exit_mult_dominates(self):
        rng = random.Random(42)
        r = layer2_sobol(firm=ZIONS, n_base=2048, rng=rng)
        s1 = r["S1"]
        # exit_mult should have the highest first-order index
        max_factor = max(s1, key=s1.get)
        self.assertEqual(max_factor, "exit_mult",
                         f"Expected exit_mult to dominate, got {max_factor} "
                         f"(S1={s1})")


class TestLayer3(unittest.TestCase):
    """Layer 3: Parameter Range Sweeps."""

    def test_sweeps_finite(self):
        r = layer3_sweeps(firm=ZIONS)
        for pname, data in r.items():
            for val, ev in data["sweep"]:
                self.assertTrue(
                    math.isfinite(ev),
                    f"Non-finite ΔEV for {pname}={val}: {ev}",
                )


class TestLayer4(unittest.TestCase):
    """Layer 4: VCB Full Monte Carlo."""

    def test_percentile_ordering(self):
        rng = random.Random(42)
        r = layer4_full_mc(firm=ZIONS, n_draws=5_000, rng=rng)
        self.assertLess(r["P10"], r["P50"])
        self.assertLess(r["P50"], r["P90"])

    def test_jpm_p50_in_range(self):
        rng = random.Random(42)
        r = layer4_full_mc(firm=JPM, n_draws=5_000, rng=rng)
        self.assertGreaterEqual(r["P50"], 20.0,
                                f"JPM P50=${r['P50']:.2f}B too low")
        self.assertLessEqual(r["P50"], 100.0,
                             f"JPM P50=${r['P50']:.2f}B too high")


class TestPipeline(unittest.TestCase):
    """VCB pipeline validation."""

    def test_phi_zions(self):
        phi = phi_firm_scale(3.4, 3.3, alpha=2.0)
        self.assertAlmostEqual(phi, 0.515, delta=0.01)

    def test_deterministic_seed(self):
        """Same seed produces identical results across all layers."""
        rng1 = random.Random(99)
        r1 = layer4_full_mc(firm=ZIONS, n_draws=1_000, rng=rng1)

        rng2 = random.Random(99)
        r2 = layer4_full_mc(firm=ZIONS, n_draws=1_000, rng=rng2)

        self.assertEqual(r1["P50"], r2["P50"])
        self.assertEqual(r1["P10"], r2["P10"])
        self.assertEqual(r1["P90"], r2["P90"])

    def test_inv_normal_cdf_basic(self):
        """Inverse normal CDF sanity checks."""
        self.assertAlmostEqual(_inv_normal_cdf(0.5), 0.0, places=3)
        self.assertGreater(_inv_normal_cdf(0.975), 1.9)
        self.assertLess(_inv_normal_cdf(0.025), -1.9)
        # Symmetry
        self.assertAlmostEqual(
            _inv_normal_cdf(0.1) + _inv_normal_cdf(0.9), 0.0, places=3
        )


# ===================================================================
# Entry point
# ===================================================================


def score_custom_firm(
    dims: Tuple[float, ...],
    iass_star: float,
    revenue_B: float,
    s_star_B: float,
    occ: float,
    dr: float,
    vtr: float,
    crs: float,
    reg: float,
    exit_mult: float = 10.0,
    name: str = "Custom Firm",
    seed: int = 42,
) -> None:
    """Score a user-supplied firm through the full VCB pipeline and print results.

    Can be called from --score CLI or imported as a library function.
    """
    firm = FirmData(
        name=name, dims=dims, iass_star=iass_star,
        revenue_B=revenue_B, s_star_B=s_star_B,
        occ=occ, dr=dr, vtr=vtr, crs=crs, reg=reg,
        exit_mult=exit_mult,
    )

    aitg_raw = statistics.mean(dims)
    g_eff = max(0.0, iass_star - aitg_raw)
    ir = (aitg_raw / iass_star) * 10.0
    t_hat = invert_aitg_piecewise(max(0.01, min(9.99, aitg_raw)), SPEC)
    t_base = 18.0 + (aitg_raw / 10.0) * 42.0
    delay = ifs_delay_factor(occ, dr, 0.40, 0.60)
    t50 = t_base * delay
    delta_ev = vcb_delta_ev(firm)

    print("=" * 72)
    print(f"  AITG Score Report: {name}")
    print("=" * 72)

    dim_names = ["DIM", "PAC", "WAR", "DAR", "APR", "OAC"]
    print("\n  Dimension Scores:")
    for dn, dv in zip(dim_names, dims):
        print(f"    {dn:<6s} {dv:5.1f}")
    print(f"    {'AITG_raw':<6s} {aitg_raw:5.2f}")

    print(f"\n  IASS*:       {iass_star:.2f}")
    print(f"  G_eff:       {g_eff:.2f}")
    print(f"  IR:          {ir:.2f}")
    print(f"  t_hat:       {t_hat:.1f} months")
    print(f"  t_base:      {t_base:.1f} months")
    print(f"  t50,f:       {t50:.1f} months")
    print(f"  Base dEV:    ${delta_ev:.3f}B")

    # Layer 4 MC
    rng = random.Random(seed)
    r4 = layer4_full_mc(firm=firm, n_draws=10_000, rng=rng)
    print(f"\n  Monte Carlo (10,000 draws):")
    print(f"    P10:   ${r4['P10']:.2f}B")
    print(f"    P50:   ${r4['P50']:.2f}B")
    print(f"    P90:   ${r4['P90']:.2f}B")
    print(f"    Mean:  ${r4['mean']:.2f}B")
    print(f"    Std:   ${r4['std']:.2f}B")

    impl_cost = revenue_B * 0.012
    if impl_cost > 0:
        vd = r4["P50"] / impl_cost
        print(f"\n  Value Density (P50/Cost): {vd:.2f}x")
        tier = "Tier 1 (Invest)" if vd >= 2 else ("Tier 2 (Monitor)" if vd >= 1 else "Tier 3 (Pass)")
        print(f"  Tier:                     {tier}")
    print()


def _parse_floats(s: str, expected: int, label: str) -> Tuple[float, ...]:
    """Parse a comma-separated string into a tuple of floats."""
    parts = [x.strip() for x in s.split(",")]
    if len(parts) != expected:
        raise ValueError(f"--{label} requires {expected} comma-separated values, got {len(parts)}")
    return tuple(float(x) for x in parts)


def main():
    parser = argparse.ArgumentParser(
        description="AITG Monte Carlo Sensitivity Analysis"
    )
    parser.add_argument(
        "--test", action="store_true",
        help="Run unit tests instead of report",
    )
    parser.add_argument(
        "--layer", type=int, choices=[1, 2, 3, 4],
        help="Run a single layer only",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="RNG seed (default: 42)",
    )
    parser.add_argument(
        "--backtest", action="store_true",
        help="Run Spearman backtest verification",
    )
    parser.add_argument(
        "--all-firms", action="store_true", dest="all_firms",
        help="Print full 14-company report",
    )
    parser.add_argument(
        "--score", action="store_true",
        help="Score a custom firm (requires --dims, --ifs, --revenue, --s-star, --iass-star)",
    )
    parser.add_argument(
        "--dims", type=str,
        help="6 comma-separated dimension scores (DIM,PAC,WAR,DAR,APR,OAC), scale 0-10",
    )
    parser.add_argument(
        "--ifs", type=str,
        help="5 comma-separated IFS factors (OCC,DR,VTR,CRS,REG), scale 0-1",
    )
    parser.add_argument(
        "--revenue", type=float,
        help="Firm revenue in $B",
    )
    parser.add_argument(
        "--s-star", type=float, dest="s_star",
        help="Critical scale threshold S*_i in $B",
    )
    parser.add_argument(
        "--iass-star", type=float, dest="iass_star",
        help="Industry IASS* frontier score (0-10)",
    )
    parser.add_argument(
        "--exit-mult", type=float, default=10.0, dest="exit_mult_arg",
        help="Exit multiple (default: 10.0)",
    )
    parser.add_argument(
        "--name", type=str, default="Custom Firm",
        help="Firm name for report header",
    )
    parser.add_argument(
        "--survey", type=str,
        help="29 comma-separated survey responses (0-4): Q1-Q24 dimensions + Q25a-e IFS sub-factors",
    )
    args = parser.parse_args()

    if args.test:
        # Run tests; remove our args so unittest doesn't choke
        sys.argv = [sys.argv[0]]
        unittest.main(module=__name__, exit=True, verbosity=2)
    elif args.backtest:
        print("=" * 72)
        print("  AITG Backtest: Spearman Rank Correlation")
        print("=" * 72)
        bt = backtest_spearman()
        print(f"\n  N = {bt['n']} firms")
        print(f"  Spearman rho_s = {bt['rho_s']:.3f}")
        print(f"  p-value (approx) = {bt['p_value']:.4f}")
        print(f"\n  {'Firm':<26s} {'AITG_21':>8s} {'dEBITDA':>8s}")
        print(f"  {'-' * 26} {'-' * 8} {'-' * 8}")
        for name, aitg, margin in zip(bt["names"], bt["aitg_scores"], bt["margins"]):
            print(f"  {name:<26s} {aitg:8.2f} {margin:8.1f}%")
        print()
    elif args.all_firms:
        print_all_firms_report(seed=args.seed)
    elif args.score or args.survey:
        # --- Score a custom firm from CLI inputs ---
        if not args.revenue:
            parser.error("--revenue is required")
        if not args.s_star:
            parser.error("--s-star is required")
        if not args.iass_star:
            parser.error("--iass-star is required")

        if args.survey:
            # 29 values: 24 dimension questions (Q1-Q24) + 5 IFS sub-factors (Q25a-e)
            # Each response is 0-4, mapped to score 1/3/5/7/9
            responses = _parse_floats(args.survey, 29, "survey")
            for r in responses:
                if int(r) != r or r < 0 or r > 4:
                    parser.error(f"Survey responses must be integers 0-4, got {r}")
            scores = tuple(r * 2 + 1 for r in responses)
            # Q1-Q4 = DIM, Q5-Q8 = PAC, ..., Q21-Q24 = OAC
            dims = tuple(
                statistics.mean(scores[i * 4:(i + 1) * 4])
                for i in range(6)
            )
            # Q25a-e = OCC, DR, VTR, CRS, REG — scale 1-9 to 0-1
            occ = scores[24] / 9.0
            dr = scores[25] / 9.0
            vtr = scores[26] / 9.0
            crs = scores[27] / 9.0
            reg = scores[28] / 9.0
            score_custom_firm(
                dims=dims, iass_star=args.iass_star,
                revenue_B=args.revenue, s_star_B=args.s_star,
                occ=occ, dr=dr, vtr=vtr, crs=crs, reg=reg,
                exit_mult=args.exit_mult_arg, name=args.name, seed=args.seed,
            )
        else:
            # --score with pre-computed dimension scores and IFS factors
            if not args.dims:
                parser.error("--score requires --dims (6 values) or use --survey (29 values)")
            if not args.ifs:
                parser.error("--score requires --ifs (5 values: OCC,DR,VTR,CRS,REG on 0-1 scale)")
            dims = _parse_floats(args.dims, 6, "dims")
            ifs_vals = _parse_floats(args.ifs, 5, "ifs")
            score_custom_firm(
                dims=dims, iass_star=args.iass_star,
                revenue_B=args.revenue, s_star_B=args.s_star,
                occ=ifs_vals[0], dr=ifs_vals[1], vtr=ifs_vals[2],
                crs=ifs_vals[3], reg=ifs_vals[4],
                exit_mult=args.exit_mult_arg, name=args.name, seed=args.seed,
            )
    else:
        layers = [args.layer] if args.layer else None
        print_report(seed=args.seed, layers=layers)


if __name__ == "__main__":
    main()
