"""aitg_stress_test.py

Drop-in, self-contained verification suite for the AITG / IASS / VCB math.

Design goals
- Deterministic, runnable via:  python aitg_stress_test.py
- Uses only the Python standard library.
- Encodes the *paper's numeric worked examples* as unit tests.

Scope
- IASS (geometric mean + RFF penalty ψ)
- CES bottleneck aggregator (negative-exponent ACMS form)
- Cascading 3-wave logistic AITG(t) and inverse mapping t̂
- IFS timing delay factor and residual multiplier
- Zions worked-example ramp increment ΔR_f
- Firm Scale Factor Φ_f

If you later update parameters in the paper/Excel, update SPEC below and
re-run this file. The tests are intended to fail loudly when math drifts.
"""

from __future__ import annotations

import math
import unittest
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple


# =============================================================================
# Canonical spec (single source of truth for tests)
# =============================================================================


@dataclass(frozen=True)
class CascadeWave:
    """One logistic wave term: L / (1 + exp(-k (t - t0)))."""

    L: float
    k: float
    t0: float


@dataclass(frozen=True)
class Spec:
    """Parameter set used by this stress-test suite.

    IMPORTANT: These values are taken from the paper's worked examples.

    - The cascade steepness values are intentionally *per-month*.
      A common failure mode is an accidental 10× or 12× unit error.
    """

    # IASS weights (Table 2 in main paper)
    iass_weights: Tuple[float, float, float, float, float, float] = (
        0.25,  # CTD
        0.20,  # DRSA
        0.20,  # PRI
        0.15,  # RFF
        0.10,  # CADR
        0.10,  # CLSR
    )

    rff_R_min: float = 5.0
    rff_gamma: float = 1.5

    # Cascading S-curve parameters (incremental wave ceilings sum to 10)
    # NOTE: k_w are per-month. These values are consistent with the paper's
    # Zions inverse-map example t̂≈25.3 for AITG_raw=3.80.
    waves: Tuple[CascadeWave, CascadeWave, CascadeWave] = (
        CascadeWave(L=4.0, k=0.38, t0=18.0),
        CascadeWave(L=3.5, k=0.42, t0=36.0),
        CascadeWave(L=2.5, k=0.32, t0=60.0),
    )

    # Inverse-map piecewise guard
    inverse_eps: float = 0.01

    # CES bottleneck
    ces_rho: float = 5.0

    # Firm scale factor Φ_f
    phi_alpha: float = 2.0

    # IFS timing exponents
    ifs_occ_exp: float = 0.40
    ifs_dr_exp: float = 0.60

    # IFS residual weights
    ifs_resid_weights: Tuple[float, float, float] = (0.35, 0.35, 0.30)

    # Ramp function
    ramp_k: float = 0.18


SPEC = Spec()


# =============================================================================
# Reference implementations (kept minimal, used only by tests)
# =============================================================================


def _validate_positive(name: str, x: float) -> None:
    if not (x > 0.0) or math.isnan(x) or math.isinf(x):
        raise ValueError(f"{name} must be finite and > 0. Got {x!r}.")


def iass_geometric_mean(scores: Sequence[float], weights: Sequence[float]) -> float:
    """Weighted geometric mean on a 0–10 scale.

    IASS_raw = exp(sum_j w_j * ln(score_j)).

    Scores must be strictly positive.
    """

    if len(scores) != 6 or len(weights) != 6:
        raise ValueError("IASS expects 6 scores and 6 weights.")
    if not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"IASS weights must sum to 1. Got sum={sum(weights):.12f}.")

    acc = 0.0
    for s, w in zip(scores, weights):
        _validate_positive("IASS score", s)
        acc += w * math.log(s)
    return math.exp(acc)


def rff_penalty(rff: float, R_min: float, gamma: float) -> float:
    """Regulatory penalty scalar ψ.

    ψ = min(1, (RFF/R_min)^gamma) for RFF < R_min else 1.
    """

    _validate_positive("R_min", R_min)
    _validate_positive("gamma", gamma)
    if rff >= R_min:
        return 1.0
    if rff <= 0:
        return 0.0
    return min(1.0, (rff / R_min) ** gamma)


def iass(scores: Sequence[float], weights: Sequence[float], R_min: float, gamma: float) -> Tuple[float, float, float]:
    """Returns (IASS_adjusted, IASS_raw, ψ)."""

    raw = iass_geometric_mean(scores, weights)
    psi = rff_penalty(scores[3], R_min=R_min, gamma=gamma)  # RFF is index 3
    return raw * psi, raw, psi


def ces_bottleneck(values: Sequence[float], alpha: Sequence[float], rho: float, floor: float = 0.01) -> float:
    """ACMS negative-exponent CES bottleneck aggregator.

    b = (sum_d alpha_d * max(v_d, floor)^(-rho))^(-1/rho)

    - rho > 0. Larger rho => closer to min(v).
    - alpha must sum to 1.
    """

    if len(values) != len(alpha):
        raise ValueError("values and alpha must have same length")
    if len(values) == 0:
        raise ValueError("values cannot be empty")
    _validate_positive("rho", rho)
    _validate_positive("floor", floor)

    s_alpha = sum(alpha)
    if not math.isclose(s_alpha, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"alpha must sum to 1. Got sum={s_alpha:.12f}.")

    acc = 0.0
    for v, a in zip(values, alpha):
        if a < 0:
            raise ValueError("alpha entries must be non-negative")
        v_eff = max(v, floor)
        _validate_positive("value", v_eff)
        acc += a * (v_eff ** (-rho))
    return acc ** (-1.0 / rho)


def aitg_cascade(t_months: float, waves: Sequence[CascadeWave]) -> float:
    """Sum of 3 logistic waves."""

    total = 0.0
    for w in waves:
        total += w.L / (1.0 + math.exp(-w.k * (t_months - w.t0)))
    return total


def aitg_cascade_derivative(t_months: float, waves: Sequence[CascadeWave]) -> float:
    """d/dt of sum of logistic waves."""

    total = 0.0
    for w in waves:
        e = math.exp(-w.k * (t_months - w.t0))
        total += w.L * w.k * e / ((1.0 + e) ** 2)
    return total


def invert_aitg_bisection(
    target: float,
    waves: Sequence[CascadeWave],
    t_lo: float = 0.0,
    t_hi: float = 200.0,
    tol: float = 1e-8,
    max_iter: int = 200,
) -> float:
    """Monotone bisection inverse for AITG(t)."""

    if target < 0:
        raise ValueError("target must be >= 0")
    ceiling = sum(w.L for w in waves)
    if target > ceiling:
        raise ValueError(f"target exceeds ceiling {ceiling:.6f}")

    f_lo = aitg_cascade(t_lo, waves) - target
    f_hi = aitg_cascade(t_hi, waves) - target

    # Expand bracket if needed.
    if f_lo > 0:
        # Already above target at t_lo.
        return t_lo

    it = 0
    while f_hi < 0 and it < 50:
        t_hi *= 1.5
        f_hi = aitg_cascade(t_hi, waves) - target
        it += 1

    if f_hi < 0:
        raise RuntimeError("failed to bracket target within search bounds")

    for _ in range(max_iter):
        mid = 0.5 * (t_lo + t_hi)
        f_mid = aitg_cascade(mid, waves) - target
        if abs(f_mid) <= tol:
            return mid
        if f_mid < 0:
            t_lo = mid
        else:
            t_hi = mid
    return 0.5 * (t_lo + t_hi)


def invert_aitg_newton(
    target: float,
    waves: Sequence[CascadeWave],
    t0: float = 60.0,
    tol: float = 1e-10,
    max_iter: int = 50,
) -> float:
    """Newton-Raphson inverse with bisection fallback for safety."""

    # Newton is fast but can misbehave if badly initialized.
    # We keep it for fidelity to the paper, but always guard with bisection.
    try:
        t = float(t0)
        for _ in range(max_iter):
            f = aitg_cascade(t, waves) - target
            if abs(f) <= tol:
                return t
            df = aitg_cascade_derivative(t, waves)
            if df <= 1e-14:
                break
            t_next = t - f / df
            if abs(t_next - t) <= 1e-8:
                return t_next
            t = t_next
    except Exception:
        # Fall back
        pass

    return invert_aitg_bisection(target, waves)


def invert_aitg_piecewise(target: float, spec: Spec = SPEC) -> float:
    """Paper-aligned 3-branch inverse mapping with NaN guard.

    Branch 1: target < L1 - eps
    Branch 2: L1 + eps < target < L1+L2 - eps
    Branch 3: otherwise Newton/bisection on full cascade
    """

    L1 = spec.waves[0].L
    L2 = spec.waves[1].L
    k1 = spec.waves[0].k
    k2 = spec.waves[1].k
    t01 = spec.waves[0].t0
    t02 = spec.waves[1].t0
    eps = spec.inverse_eps

    if target <= 0:
        return 0.0

    if target < (L1 - eps):
        # Wave-1 dominant closed form
        return t01 - (1.0 / k1) * math.log(L1 / target - 1.0)

    if (L1 + eps) < target < (L1 + L2 - eps):
        # Wave-2 dominant closed form (assumes Wave 1 saturated)
        a2 = target - L1
        return t02 - (1.0 / k2) * math.log(L2 / a2 - 1.0)

    # Mandatory solver for boundary regions and Wave 3
    return invert_aitg_newton(target, spec.waves, t0=60.0)


def phi_firm_scale(R: float, S_star: float, alpha: float) -> float:
    """Firm Scale Factor Φ_f.

    Φ = 1 / (1 + exp(-alpha * ln(R/S*)))
    """

    _validate_positive("R", R)
    _validate_positive("S_star", S_star)
    _validate_positive("alpha", alpha)
    return 1.0 / (1.0 + math.exp(-alpha * math.log(R / S_star)))


def ifs_delay_factor(delta_occ: float, delta_dr: float, occ_exp: float, dr_exp: float) -> float:
    """Delay multiplier: 1 / (occ^a * dr^b)."""

    _validate_positive("delta_occ", delta_occ)
    _validate_positive("delta_dr", delta_dr)
    _validate_positive("occ_exp", occ_exp)
    _validate_positive("dr_exp", dr_exp)
    return 1.0 / ((delta_occ ** occ_exp) * (delta_dr ** dr_exp))


def ifs_residual(delta_vtr: float, delta_crs: float, delta_reg: float, weights: Sequence[float]) -> float:
    """Residual IFS multiplier: Π δ_j^{w_j}."""

    if len(weights) != 3:
        raise ValueError("IFS residual expects 3 weights")
    if not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("IFS residual weights must sum to 1")
    for name, x in ("delta_vtr", delta_vtr), ("delta_crs", delta_crs), ("delta_reg", delta_reg):
        _validate_positive(name, x)
    return (delta_vtr ** weights[0]) * (delta_crs ** weights[1]) * (delta_reg ** weights[2])


def logistic_ramp(t: float, t50: float, k: float) -> float:
    return 1.0 / (1.0 + math.exp(-k * (t - t50)))


def ramp_increment(t_hat: float, t50: float, T_months: float, k: float) -> float:
    """ΔR_f = R(t_hat+T) - R(t_hat)."""

    return logistic_ramp(t_hat + T_months, t50, k) - logistic_ramp(t_hat, t50, k)


# =============================================================================
# Tests
# =============================================================================


class TestIASS(unittest.TestCase):
    def test_weights_sum_to_one(self):
        self.assertAlmostEqual(sum(SPEC.iass_weights), 1.0, places=12)

    def test_rff_penalty_examples(self):
        # Binding example from main paper: Healthcare RFF=4.1 => ψ≈0.743
        psi = rff_penalty(4.1, R_min=SPEC.rff_R_min, gamma=SPEC.rff_gamma)
        self.assertAlmostEqual(psi, 0.743, places=3)

        # If RFF >= 5, penalty is 1.
        self.assertEqual(rff_penalty(6.0, SPEC.rff_R_min, SPEC.rff_gamma), 1.0)

    def test_iass_table2_nine_industry_examples(self):
        # Table 2: reference industries with expected IASS values
        # Columns: CTD, DRSA, PRI, RFF, CADR, CLSR
        examples = {
            "Investment Banking": ([9.2, 9.5, 8.4, 5.5, 9.0, 8.2], 8.30),
            "Commercial Banking": ([8.8, 9.2, 7.9, 5.0, 8.4, 7.6], 7.83),
            "Insurance": ([8.5, 8.8, 8.2, 6.5, 7.2, 7.4], 7.92),
            "Healthcare (Hospitals)": ([6.2, 5.8, 6.5, 4.1, 5.1, 6.8], 4.27),
            "Life Sci/Pharma": ([7.5, 7.0, 6.0, 3.8, 7.0, 6.5], 4.14),
            "Vertical SaaS": ([9.4, 9.8, 8.6, 8.1, 9.2, 9.1], 9.06),
            "Construction": ([3.9, 3.2, 4.1, 7.4, 3.3, 5.7], 4.26),
            "Logistics": ([6.2, 6.0, 7.2, 8.2, 6.1, 8.5], 6.82),
            "Industrial Distribution": ([5.4, 6.1, 7.8, 8.9, 4.7, 6.3], 6.43),
        }

        for name, (scores, expected) in examples.items():
            adj, raw, psi = iass(scores, SPEC.iass_weights, SPEC.rff_R_min, SPEC.rff_gamma)
            self.assertAlmostEqual(adj, expected, places=2, msg=f"IASS mismatch for {name}")
            # Sanity: penalty only binds when RFF<5
            if scores[3] >= 5.0:
                self.assertAlmostEqual(psi, 1.0, places=12)
            else:
                self.assertLess(psi, 1.0)


class TestCESBottleneck(unittest.TestCase):
    def test_ces_matches_zions_worked_example_pool(self):
        # Zions worked example Step 3 uses normalized inputs:
        # e_PAC=0.40, e_WAR=0.35, e_OAC=0.42, rho=5.
        # Paper rounds this to ~0.382. Exact computation with equal weights is ~0.382885.
        e = [0.40, 0.35, 0.42]
        alpha = [1 / 3, 1 / 3, 1 / 3]
        b = ces_bottleneck(e, alpha, rho=SPEC.ces_rho, floor=0.01)
        self.assertAlmostEqual(b, 0.382885, delta=0.0015)

    def test_ces_floor_prevents_div_by_zero(self):
        e = [0.0, 0.2]
        alpha = [0.5, 0.5]
        b = ces_bottleneck(e, alpha, rho=5.0, floor=0.01)
        self.assertTrue(0.0 < b <= 1.0)


class TestCascadeInverse(unittest.TestCase):
    def test_cascade_monotone(self):
        # Strictly increasing over a wide range.
        last = aitg_cascade(0.0, SPEC.waves)
        for t in range(1, 121):
            cur = aitg_cascade(float(t), SPEC.waves)
            self.assertGreater(cur, last)
            last = cur

    def test_inverse_zions_matches_worked_example(self):
        # Worked example Step 6 cites t̂_f ≈ 25.3 months for AITG_raw = 3.80.
        t_hat = invert_aitg_newton(3.80, SPEC.waves, t0=20.0)
        self.assertAlmostEqual(t_hat, 25.3, delta=0.3)

    def test_piecewise_inverse_guard_does_not_nan(self):
        # The unsafe branch would call log(L1/aitg - 1) at aitg>=L1.
        # Ensure our piecewise function returns a finite result for boundary values.
        for target in [4.0, 4.1, 7.5, 8.8]:
            t = invert_aitg_piecewise(target, SPEC)
            self.assertTrue(math.isfinite(t) and t >= 0.0)

    def test_piecewise_inverse_accuracy_in_wave1_domain(self):
        # Wave-1 closed form is very accurate away from the L1 boundary.
        for target in [0.5, 1.0, 2.0, 3.0, 3.5]:
            t_full = invert_aitg_bisection(target, SPEC.waves)
            t_pw = invert_aitg_piecewise(target, SPEC)
            self.assertAlmostEqual(t_pw, t_full, delta=0.35)

        # Near the L1 boundary, higher-wave tails can contribute non-trivially in the ungated sum.
        # We allow a slightly looser tolerance here.
        target = 3.8
        t_full = invert_aitg_bisection(target, SPEC.waves)
        t_pw = invert_aitg_piecewise(target, SPEC)
        self.assertAlmostEqual(t_pw, t_full, delta=0.60)


class TestIFSAndRamp(unittest.TestCase):
    def test_zions_delay_factor(self):
        # From paper: 1/(0.55^0.40 * 0.48^0.60) ≈ 1.97
        delay = ifs_delay_factor(0.55, 0.48, SPEC.ifs_occ_exp, SPEC.ifs_dr_exp)
        self.assertAlmostEqual(delay, 1.97, places=2)

    def test_ifs_residual_multiplier_zions(self):
        # Zions example Step 9: 0.72^0.35 * 0.62^0.35 * 0.82^0.30 ≈ 0.710
        m = ifs_residual(0.72, 0.62, 0.82, SPEC.ifs_resid_weights)
        self.assertAlmostEqual(m, 0.710, places=3)

    def test_zions_ramp_increment(self):
        # Paper worked example Step 8:
        # t̂≈25.3, t_base=34.0 (linear), delay=1.97, t50≈67.0, T=60 => ΔR ≈ 0.963
        t_hat = invert_aitg_newton(3.80, SPEC.waves, t0=20.0)
        t_base = 18.0 + (3.80 / 10.0) * 42.0  # linear interpolation
        delay = ifs_delay_factor(0.55, 0.48, SPEC.ifs_occ_exp, SPEC.ifs_dr_exp)
        t50 = t_base * delay
        delta = ramp_increment(t_hat, t50, T_months=60.0, k=SPEC.ramp_k)
        self.assertAlmostEqual(delta, 0.963, delta=0.01)


class TestPhi(unittest.TestCase):
    def test_phi_zions_step2(self):
        # Zions worked example Step 2 uses R_f=$3.4B, S*=$3.3B, alpha=2.
        phi = phi_firm_scale(3.4, 3.3, SPEC.phi_alpha)
        self.assertAlmostEqual(phi, 0.515, delta=0.01)


# =============================================================================
# Optional: human-readable report (not required for tests)
# =============================================================================


def _print_zions_report() -> None:
    print("Zions worked-example check (paper numbers):")
    aitg_raw = 3.80
    t_hat = invert_aitg_newton(aitg_raw, SPEC.waves, t0=20.0)
    delay = ifs_delay_factor(0.55, 0.48, SPEC.ifs_occ_exp, SPEC.ifs_dr_exp)
    t_base = 18.0 + (aitg_raw / 10.0) * 42.0  # linear interpolation
    t50 = t_base * delay
    deltaR = ramp_increment(t_hat, t50, 60.0, SPEC.ramp_k)
    phi = phi_firm_scale(3.4, 3.3, SPEC.phi_alpha)
    resid = ifs_residual(0.72, 0.62, 0.82, SPEC.ifs_resid_weights)

    print(f"  AITG_raw: {aitg_raw:.2f}")
    print(f"  t_hat:    {t_hat:.2f} months")
    print(f"  delay:    {delay:.3f}x")
    print(f"  t_base:   {t_base:.2f} months (linear: 18 + AITG/10 * 42)")
    print(f"  t50:      {t50:.2f} months")
    print(f"  dR:       {deltaR:.3f}")
    print(f"  Phi_f:    {phi:.3f}")
    print(f"  IFS_res:  {resid:.3f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AITG/IASS math stress tests")
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print a short worked-example report after running tests.",
    )
    args = parser.parse_args()

    runner = unittest.TextTestRunner(verbosity=2)
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
    result = runner.run(suite)

    if args.report:
        print("")
        _print_zions_report()

    # Conventional exit code
    raise SystemExit(0 if result.wasSuccessful() else 1)
