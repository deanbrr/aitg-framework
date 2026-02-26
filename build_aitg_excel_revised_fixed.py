#!/usr/bin/env python3
"""
build_aitg_excel_revised.py

Patch-and-build utility for the AITG Excel Companion workbook.

Builds the AITG companion workbook for two primary audiences:
  - Private Equity investors: due diligence, IC memo preparation, portfolio monitoring
  - Corporate management teams: self-assessment, transformation roadmap, board reporting

Applies formula + parameter corrections aligned to the revised paper:
- Adoption trajectory: k=(0.38,0.42,0.32) mo⁻¹ with t in months; AITG(0)≈0 exactly
- AITG_raw: arithmetic mean of six dimension scores
- IASS weights aligned to paper Table 2 (0.25/0.20/0.20/0.15/0.10/0.10)
- Φ_f: revenue-based R_f/S*_i (not IASS*)
- IFS timing: t50_base=18 months, OCC/DR delay exponents (0.40/0.60)
- ΔR ramp: R(t_hat+T)-R(t_hat) using firm-specific t50,f
- Capture: η(g)×κ per pool with Φ_f scaling
- Net ΔEV = FCF PV + TV − implementation cost

Known simplifications vs. aitg_monte_carlo.py (the authoritative MC code):
  1. t50 always uses t50_base=18 months (Excel IFS CALC sheet); the MC code uses
     linear interpolation: t_base = 18 + (AITG_raw/10) * 42, giving 18-60mo.
  2. Capture rate uses η(g)*κ per pool without the CES bottleneck aggregator
     (negative-exponent ACMS form) that the MC code applies.
  3. FCF + TV structure is simpler: no year-by-year discounting with mid-period
     convention; uses a 5-year PV factor approximation instead.
  4. No Monte Carlo layers — the Excel workbook is deterministic (base case only).
  5. No Sobol sensitivity decomposition or Layer 1 weight perturbation.
  These simplifications are intentional for practitioner usability. For research-grade
  outputs, use aitg_monte_carlo.py with --all-firms or Layer 4 MC draws.

Usage:
    python build_aitg_excel_revised.py \
        --template "AITG_Excel_Companion_v1 (2).xlsx" \
        --out "AITG_Excel_Companion_revised.xlsx"

If you omit args, it will try the default filenames in the current directory.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from typing import List, Tuple

import openpyxl


@dataclass(frozen=True)
class AdoptionParams:
    """Baseline cascading S-curve parameters.

    k is per-month steepness with t measured in months.
    At t=t0, AITG(t) = L/2 for that wave.  k=0.38 with t in months produces a
    realistic wave — consistent with paper eq:cascading and stress-test values.
    """
    L: Tuple[float, float, float] = (4.0, 3.5, 2.5)     # incremental wave asymptotes
    k: Tuple[float, float, float] = (0.38, 0.42, 0.32)  # steepness (mo⁻¹)
    t0: Tuple[float, float, float] = (18.0, 36.0, 60.0) # wave midpoints (months)
    lo: float = -120.0
    hi: float = 240.0


def aitg_from_t(t: float, p: AdoptionParams) -> float:
    """Cascading S-curve: sum_w L_w * sigmoid(k_w*(t - t0_w))."""
    total = 0.0
    for Lw, kw, t0w in zip(p.L, p.k, p.t0):
        total += Lw / (1.0 + math.exp(-kw * (t - t0w)))
    return total


def inv_aitg(target: float, p: AdoptionParams, tol: float = 1e-6, max_iter: int = 250) -> float:
    """
    Monotone bisection inverse of aitg_from_t(t) for target in [0,10].
    Returns t_hat in months.
    """
    lo, hi = p.lo, p.hi
    f_lo = aitg_from_t(lo, p) - target
    f_hi = aitg_from_t(hi, p) - target

    # If target is outside modeled range, clamp.
    if f_lo >= 0:
        return lo
    if f_hi <= 0:
        return hi

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = aitg_from_t(mid, p) - target
        if abs(f_mid) < tol or (hi - lo) * 0.5 < tol:
            return mid
        if f_mid > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def require_sheet(wb: openpyxl.Workbook, name: str) -> openpyxl.worksheet.worksheet.Worksheet:
    if name not in wb.sheetnames:
        raise KeyError(f"Missing required worksheet: {name!r}. Found: {wb.sheetnames}")
    return wb[name]


def patch_iass_weights(ws) -> None:
    # Paper weights: CTD 0.25, DRSA 0.20, PRI 0.20, RFF 0.15, CADR 0.10, CLSR 0.10
    weights = [0.25, 0.20, 0.20, 0.15, 0.10, 0.10]
    for row, w in zip(range(5, 11), weights):
        ws.cell(row=row, column=3).value = w


def patch_company_scorer(ws) -> None:
    # Add Revenue and S* inputs without shifting existing layout
    # A6/B6: Revenue, C6/D6: S*
    a5_style = ws["A5"]._style
    b5_style = ws["B5"]._style
    ws["A6"].value = "Revenue R_f ($B)"
    ws["A6"]._style = a5_style
    ws["B6"].value = ""  # user input
    ws["B6"]._style = b5_style

    ws["C6"].value = "Critical scale S*_i ($B)"
    ws["C6"]._style = a5_style
    ws["D6"].value = ""  # user input
    ws["D6"]._style = b5_style

    # AITG_raw: arithmetic mean of six dimension scores
    # Paper eq (line 170): AITG_raw = (1/6) × Σ s_d
    ws["B19"].value = "=AVERAGE(B9:B14)"

    # Effective gap (nonnegative)
    ws["B21"].value = "=MAX(0,B5-B19)"

    # Wave zone cutpoints (4.0 and 7.5)
    ws["B22"].value = "=IF(B19<4,\"Wave 1 (Foundation)\",IF(B19<7.5,\"Wave 2 (Process)\",\"Wave 3 (Transformation)\"))"

    # t_hat lookup (table A3:B101)
    ws["B23"].value = "=VLOOKUP(B19,'t_hat LOOKUP'!$A$3:$B$101,2,TRUE)"

    # Φ scaling (defaults to 1 when inputs missing)
    ws["B24"].value = "=IF(OR(B6=\"\",D6=\"\"),1,1/(1+EXP(-2*LN(MAX(B6,0.01)/MAX(D6,0.01)))))"


def patch_t_hat_lookup(ws, p: AdoptionParams) -> None:
    # Fill 0.1..9.9 in rows 3..101
    start_row = 3
    for i in range(99):
        a = round(0.1 * (i + 1), 1)
        t_hat = inv_aitg(a, p)
        r = start_row + i
        ws.cell(r, 1).value = a
        ws.cell(r, 2).value = float(round(t_hat, 3))
        ws.cell(r, 3).value = "Wave 1" if a < 4 else ("Wave 2" if a < 7.5 else "Wave 3")
        # Reference-only baseline ramp fraction using t50_base=18 months
        r0 = 1.0 / (1.0 + math.exp(-0.18 * (t_hat - 18.0)))
        ws.cell(r, 4).value = float(round(r0, 4))


def patch_ifs_calc(ws) -> None:
    # Residual weights (trajectory factors OCC/DR feed timing only)
    ws["C6"].value = 0.0
    ws["C7"].value = 0.0
    ws["C8"].value = 0.35
    ws["C9"].value = 0.35
    ws["C10"].value = 0.30

    # Keep D column as simple B*C
    for r in range(6, 11):
        ws.cell(r, 4).value = f"=B{r}*C{r}"

    ws["A12"].value = "IFS_resid (geometric)"
    ws["B12"].value = "=(B8^0.35)*(B9^0.35)*(B10^0.30)"

    # Timing: t50_base=18, delay via OCC/DR exponents 0.40/0.60
    ws["A15"].value = "t50_base (months)"
    ws["B15"].value = 18.0
    ws["A16"].value = "t50_adj (months)"
    ws["B16"].value = "=B15/(MAX(B6,0.10)^0.40*MAX(B7,0.10)^0.60)"
    ws["A17"].value = "Extra lag λ (months)"
    ws["B17"].value = 0.0
    ws["A18"].value = "t50,f (months)"
    ws["B18"].value = "=B16+B17"

    ws["A19"].value = "IFS_resid for VCB"
    ws["B19"].value = "=B12"


def patch_vcb_model(ws) -> None:
    # Helper row (row 13) for ramp terms (no layout shifting)
    ws["A13"].value = "t_hat (months)"
    ws["B13"].value = "='COMPANY SCORER'!B23"
    ws["D13"].value = "R0 = R(t_hat; t50)"
    ws["E13"].value = "=1/(1+EXP(-0.18*(B13-$B$9)))"
    ws["F13"].value = "PV_factor (5y)"

    pv_terms = []
    for y in range(1, 6):
        pv_terms.append(f"(1/(1+EXP(-0.18*((B13+12*{y})-$B$9)))-$E$13)/(1+$B$7)^{y}")
    ws["G13"].value = "=" + "+".join(pv_terms)

    ws["H13"].value = "ΔR (hold)"
    ws["I13"].value = "=(1/(1+EXP(-0.18*((B13+$B$5*12)-$B$9))))-$E$13"

    # Pool table rows 16..22
    for r in range(16, 23):
        # Capture rate: base_capture * η(g), η(g)=1-exp(-3.5*g), g=G_eff/10
        ws.cell(r, 5).value = "=MIN(1,$B$12*(1-EXP(-3.5*MAX($B$11,0)/10)))"
        # Capturable: include Φ scaling
        ws.cell(r, 6).value = f"=D{r}*E{r}*'COMPANY SCORER'!$B$24"
        # ΔR: firm-level, same across pools
        ws.cell(r, 7).value = "=$I$13"
        # IFS residual multiplier
        ws.cell(r, 8).value = "=$B$8"
        # FCF PV: pool run-rate * IFS * PV_factor
        ws.cell(r, 9).value = f"=F{r}*H{r}*$G$13"
        # Terminal value: run-rate * ΔR * multiple * IFS
        ws.cell(r, 10).value = f"=F{r}*G{r}*$B$6*H{r}"

    # Net ΔEV subtracts implementation cost (treated as NPV at t=0)
    ws["B26"].value = "=I23+J23-B27"

    # Tier thresholds per paper
    ws["B29"].value = "=IF(B28>=2,\"Tier 1 (Invest)\",IF(B28>=1,\"Tier 2 (Monitor)\",\"Tier 3 (Pass)\"))"


def create_survey_input(wb: openpyxl.Workbook) -> openpyxl.worksheet.worksheet.Worksheet:
    """Create a SURVEY INPUT sheet that takes 25 raw responses (0-4) and
    computes dimension scores and IFS sub-factors automatically.

    Layout:
      Row 1: Title
      Row 2: Instructions
      Row 3: Header (Question | Response 0-4 | Score | Dimension)
      Rows 4-27: Q1-Q24 (6 dimensions × 4 questions)
      Row 28: blank separator
      Rows 29-33: Q25a-Q25e (IFS sub-factors)
      Row 35+: Computed dimension scores
    """
    ws = wb.create_sheet("SURVEY INPUT", 0)  # first tab

    # Column widths
    ws.column_dimensions["A"].width = 8
    ws.column_dimensions["B"].width = 55
    ws.column_dimensions["C"].width = 18
    ws.column_dimensions["D"].width = 12
    ws.column_dimensions["E"].width = 18

    # Title and instructions
    ws["A1"].value = "AITG 25-Question Management Survey"
    ws["A2"].value = (
        "Enter response (0-4) in column C. Score is auto-computed. "
        "For responses ≥ 3 (Score ≥ 7), attach corroborating evidence."
    )

    # Header row
    for col, hdr in [(1, "Q#"), (2, "Question"), (3, "Response (0-4)"),
                     (4, "Score (1-9)"), (5, "Dimension")]:
        ws.cell(3, col).value = hdr

    # ---- 24 dimension questions (Q1-Q24) ----
    questions = [
        # DIM (Q1-Q4)
        ("Q1", "Cloud data platform adoption: share of data on governed cloud platform", "DIM"),
        ("Q2", "Data integration and accessibility: unified cross-functional analytics", "DIM"),
        ("Q3", "Data governance and quality: formal policies, ownership, quality SLAs", "DIM"),
        ("Q4", "AI/ML infrastructure readiness: compute, MLOps, model registry", "DIM"),
        # PAC (Q5-Q8)
        ("Q5", "Breadth of process automation: % of rules-based processes automated", "PAC"),
        ("Q6", "Complexity of automated tasks: structured vs. unstructured handling", "PAC"),
        ("Q7", "Automation monitoring and optimization: dashboards, process mining", "PAC"),
        ("Q8", "Cross-functional automation integration: shared orchestration", "PAC"),
        # WAR (Q9-Q12)
        ("Q9", "AI tool adoption breadth: % of employees using AI tools daily", "WAR"),
        ("Q10", "AI training and upskilling investment: structured programs", "WAR"),
        ("Q11", "Human-AI collaboration design: deliberate workflow integration", "WAR"),
        ("Q12", "Change management for AI adoption: cultural barrier management", "WAR"),
        # DAR (Q13-Q16)
        ("Q13", "Share of decisions AI-assisted or automated: recurring decisions", "DAR"),
        ("Q14", "Decision model governance: validation, monitoring, bias testing", "DAR"),
        ("Q15", "Real-time decision capability: sub-second AI decisions", "DAR"),
        ("Q16", "Decision automation scope: # of functional areas with AI decisions", "DAR"),
        # APR (Q17-Q20)
        ("Q17", "AI revenue attribution: % of revenue from AI-powered products", "APR"),
        ("Q18", "AI product development pipeline: maturity of AI product roadmap", "APR"),
        ("Q19", "Customer-facing AI capabilities: personalization, conversational AI", "APR"),
        ("Q20", "AI monetization strategy: pricing power, new revenue streams", "APR"),
        # OAC (Q21-Q24)
        ("Q21", "AI leadership and governance structure: dedicated AI leadership level", "OAC"),
        ("Q22", "AI talent density: AI/ML engineering headcount and caliber", "OAC"),
        ("Q23", "AI ethics and responsible AI: bias auditing, explainability", "OAC"),
        ("Q24", "AI strategy alignment: link to corporate strategy and CapEx", "OAC"),
    ]

    for i, (qnum, text, dim) in enumerate(questions):
        r = 4 + i  # rows 4..27
        ws.cell(r, 1).value = qnum
        ws.cell(r, 2).value = text
        ws.cell(r, 3).value = ""  # user input (0-4)
        # Score formula: response * 2 + 1 maps 0->1, 1->3, 2->5, 3->7, 4->9
        ws.cell(r, 4).value = f'=IF(C{r}="","",C{r}*2+1)'
        ws.cell(r, 5).value = dim

    # ---- IFS sub-factors (Q25a-Q25e), rows 29-33 ----
    ws["A28"].value = "IFS Sub-Factors (Q25)"
    ifs_items = [
        ("Q25a", "Organizational Change Capacity (OCC): transformation track record", "OCC"),
        ("Q25b", "Data Readiness (DR): priority data assets production-ready", "DR"),
        ("Q25c", "Vendor/Technology Risk (VTR): multi-vendor strategy, proven stack", "VTR"),
        ("Q25d", "Competitive Response Speed (CRS): first-mover or fast follower", "CRS"),
        ("Q25e", "Regulatory Environment (REG): supportive regime, compliance posture", "REG"),
    ]
    for i, (qnum, text, factor) in enumerate(ifs_items):
        r = 29 + i  # rows 29..33
        ws.cell(r, 1).value = qnum
        ws.cell(r, 2).value = text
        ws.cell(r, 3).value = ""  # user input (0-4)
        ws.cell(r, 4).value = f'=IF(C{r}="","",C{r}*2+1)'
        ws.cell(r, 5).value = factor

    # ---- Computed dimension scores (rows 36-41) ----
    ws["A35"].value = "Computed Dimension Scores"
    dim_names = ["DIM", "PAC", "WAR", "DAR", "APR", "OAC"]
    dim_rows = [(4, 7), (8, 11), (12, 15), (16, 19), (20, 23), (24, 27)]
    for i, (name, (start, end)) in enumerate(zip(dim_names, dim_rows)):
        r = 36 + i
        ws.cell(r, 1).value = name
        ws.cell(r, 2).value = f"{name} score (avg of 4 questions)"
        ws.cell(r, 4).value = f"=IF(COUNTA(D{start}:D{end})=4,AVERAGE(D{start}:D{end}),\"\")"

    # AITG_raw
    ws["A43"].value = "AITG_raw"
    ws["B43"].value = "Arithmetic mean of 6 dimension scores"
    ws["D43"].value = '=IF(COUNTA(D36:D41)=6,AVERAGE(D36:D41),"")'

    # IFS sub-factor scores (rows 45-49) — scaled to 0-10 for IFS CALC sheet
    ws["A45"].value = "IFS Scores (for IFS CALC)"
    ifs_names = ["OCC", "DR", "VTR", "CRS", "REG"]
    for i, name in enumerate(ifs_names):
        r = 46 + i
        src = 29 + i  # raw score row
        ws.cell(r, 1).value = name
        # Scale 1-9 score to 0-10: (score/9)*10
        ws.cell(r, 4).value = f'=IF(D{src}="","",D{src}/9*10)'

    return ws


def wire_survey_to_sheets(wb: openpyxl.Workbook) -> None:
    """Wire SURVEY INPUT computed scores into COMPANY SCORER and IFS CALC."""
    ws_cs = wb["COMPANY SCORER"]
    ws_ifs = wb["IFS CALC"]

    # COMPANY SCORER B9:B14 = dimension scores from SURVEY INPUT
    # Only override if survey is filled; otherwise leave manual entry
    dim_labels = ["DIM", "PAC", "WAR", "DAR", "APR", "OAC"]
    for i, name in enumerate(dim_labels):
        r = 9 + i
        survey_r = 36 + i
        ws_cs.cell(r, 2).value = (
            f'=IF(\'SURVEY INPUT\'!D{survey_r}="","",'
            f'\'SURVEY INPUT\'!D{survey_r})'
        )

    # IFS CALC B6:B10 = IFS sub-factor scores from SURVEY INPUT
    for i in range(5):
        r = 6 + i
        survey_r = 46 + i
        ws_ifs.cell(r, 2).value = (
            f'=IF(\'SURVEY INPUT\'!D{survey_r}="","",'
            f'\'SURVEY INPUT\'!D{survey_r})'
        )


def build(template_path: str, out_path: str, params: AdoptionParams) -> None:
    wb = openpyxl.load_workbook(template_path)

    ws_iass = require_sheet(wb, "IASS CALC")
    ws_cs = require_sheet(wb, "COMPANY SCORER")
    ws_th = require_sheet(wb, "t_hat LOOKUP")
    ws_ifs = require_sheet(wb, "IFS CALC")
    ws_vcb = require_sheet(wb, "VCB MODEL")

    patch_iass_weights(ws_iass)
    patch_company_scorer(ws_cs)
    patch_t_hat_lookup(ws_th, params)
    patch_ifs_calc(ws_ifs)
    patch_vcb_model(ws_vcb)

    # Create SURVEY INPUT sheet and wire it into COMPANY SCORER + IFS CALC
    create_survey_input(wb)
    wire_survey_to_sheets(wb)

    wb.save(out_path)


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default="AITG_Excel_Companion_v1 (2).xlsx",
                    help="Input template workbook (v1).")
    ap.add_argument("--out", default="AITG_Excel_Companion_revised.xlsx",
                    help="Output revised workbook path.")
    args = ap.parse_args(argv)

    try:
        build(args.template, args.out, AdoptionParams())
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    print(f"Wrote: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
