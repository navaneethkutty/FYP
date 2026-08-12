# FPGA-Accelerated Statistical Arbitrage Signal Engine — README

**Status: architecture frozen for the primary datapath (v2).** This
supersedes the original spec's OU/variance wiring. Differences from the
original spec are called out explicitly rather than silently merged, per
the project's own "bounded, honest scope" principle.

---

## 1. Project Summary

Low-latency statistical arbitrage signal engine for BTC/USDT and
BCH/USDT, evaluated across five implementations — Python (Numba), C++,
Julia, Vitis HLS, and RTL (SystemVerilog) — targeting a Nexys A7
(Artix-7 XC7A100T), -1 speed grade, 200MHz target.

The signal engine computes a log-price spread between BTC and BCH,
models it with an Ornstein-Uhlenbeck (OU) mean-reversion process, tracks
a robust (clipped-EWMA) variance estimate, computes a z-score, and emits
a discrete trading signal through a position-aware finite state machine.

Referred to as an **FPGA-Accelerated Statistical Arbitrage Signal
Engine** — not an "HFT engine": no live market connectivity, no order
execution, historical replay from DDR2/BRAM (kline path) or a downsampled
tick slice over the Ethernet ingestion front-end (tick path).

### Design Principles (unchanged from v1)
- Offline calibration, online inference — the FPGA never fits or
  re-estimates a parameter, only reloads externally-fit Q8.24 constants.
- Synchronized-bar ingestion for the core strategy; a separate,
  explicitly scoped tick-mode ingestion stress test.
- Train / validation / test discipline; every headline number computed
  once, on the held-out test split.
- **Algorithmic identity across all five implementations.** This is the
  single hardest constraint on the RTL design below — every datapath
  decision in Section 6 is subordinate to it.
- Bounded, honest scope: a documented Limitations section, claims kept
  to what is actually built and validated.

---

## 2. What Changed From v1 (and Why)

| Item | v1 | v2 (frozen) | Reason |
|---|---|---|---|
| OU predictor | θ, μ, σ, β loaded separately; on-chip form unspecified | `pred = a·S_prev + b`, with `a = e^(-θΔt)`, `b = (1-a)·θ` folded **offline** | Fewer coefficient-ROM entries, one MAC instead of a multiply + separate scaled-add, no ambiguity about the on-chip equation |
| σ on-chip | Implied by "θ, μ, σ, β... loaded as Q8.24 constants" | **Removed.** σ is an AR(1)-fit artifact only used offline to derive `a`; never touches the FPGA | It's dead weight in the datapath — not used by the clipped-EWMA variance update or anywhere else on-chip |
| Variance estimator | Implicitly one thing | **Clipped EWMA only.** The 128-tap rolling-mean module is removed from the project — not wired into the datapath, not reported, and not used as a DSE branch | Algorithmic identity requires every implementation to use the same clipped-EWMA estimator; a second variance estimator would compare different algorithms rather than implementations |
| Clip comparison (`min(r², k²V)`) | Q8.24 assumed throughout | Both operands computed and compared in **wide (unrounded) format**; round-to-Q8.24 happens **once**, on the winner | `round(min(A,B)) ≠ min(round(A),round(B))` in general — rounding-then-comparing can flip which branch the clip selects near the boundary |
| k²·V_old multiply | Unspecified | Explicit runtime DSP multiply, **not** a shift/constant-folded approximation | k is validation-tuned and then frozen at the end of train for the reported validation/test run — synthesis-time constant optimization would break on recalibration |
| Residual/prediction alignment | Implicit | Explicit **latency-matched shift register**: `spread_t` is delayed to match the OU predictor's pipeline depth before subtraction | Prevents silently computing `S_t − pred_{t-1}` instead of `S_t − pred_t`, which would look plausible and be wrong |
| Six-state FSM | Implied literal 6-state encoding | Combinational next-state logic on a registered `position ∈ {FLAT, LONG, SHORT}` plus a registered `signal_out`; `STALE` overrides | Simpler, same behavior, easier to verify |
| z-score → FSM boundary | Unspecified | Explicit registered boundary; `(* keep = "true" *)` applied **only if synthesis is observed fusing it** | Matches the project's own precedent from `rsqrt_q8_24` rounds 5–6: protect boundaries Vivado has *proven* it collapses, not preemptively everywhere |
| V register | No saturation monitoring | Dedicated saturation-event counter on the **EWMA accumulator itself**, separate from the contribution-clip counter | The contribution is clip-saturated per design; the accumulator state should essentially never saturate — if it does over the test split, the Q-format study underestimated the operating range |
| Config versioning | Not present | **Deferred**, pending resolution of the reload-policy decision below (freeze constants at end-of-train vs. reload mid-test) | Don't add ROM bits for a phase-3 (roadmap) capability before phase-1 needs it |

---

## 3. Frozen Primary Datapath

```
BTC_log ────────────────────────┐
                                 ▼
                             SPREAD  = BTC_log − β · BCH_log        [1 DSP]
BCH_log ──► × β ─────────────────┘
                                 │
                    ┌────────────┴─────────────┐
                    │                           │
                    ▼                           │ (latency-matched
          ┌───────────────────┐                 │  shift register,
          │   OU PREDICTOR     │                 │  depth = predictor
          │  pred = a·S + b    │                 │  pipeline depth)
          │  [1 DSP, 2-cycle   │                 │
          │   fixed latency]   │                 │
          └─────────┬──────────┘                 │
                    │                           │
                    ▼                           ▼
                 residual_t = spread_t_delayed − pred_t
                    │
          ┌─────────┴──────────┐
          │                    │
          ▼                    ▼
      residual²           V_old × k²        [1 DSP]
      (wide, unrounded)   (wide, unrounded)
          │                    │
          └────────┬───────────┘
                    ▼
              WIDE-FORMAT MIN
                    │
              round/saturate ONCE → Q8.24
                    │
                    ▼
      V_new = (1−λ)·V_old + λ·contribution
      [saturation-event counter on V_new]
                    │
                    ▼
              RSQRT (LUT + interp)   ◄── already built
                    │
                  1/√V
                    │
     residual_t ────× ─────────────────      ◄── already built (multiplier)
                    │
                    ▼
               z = saturate(±8.0)
                    │
                  REG   ◄── explicit architectural boundary
                    │       (keep=true only if synthesis proves fusion)
                    ▼
            POSITION FSM
     (comb next-state, registered position ∈ {FLAT,LONG,SHORT},
      registered signal_out; STALE overrides all)
                    │
                    ▼
                SIGNAL OUT
```

This is the entire datapath. No alternate variance estimator branch —
the 128-tap rolling-mean module is out of the architecture (see Section
2). The remaining hardware design-space exploration called for in
Section 6 of the spec is satisfied by the sqrt-method and precision
comparisons already planned (LUT-only vs. LUT+NR; Q8.24 vs. an
alternative width), not by a second variance estimator.

---

## 4. Coefficient ROM / Runtime Registers

Only what the frozen datapath in Section 3 actually consumes:

| Register | Source | Notes |
|---|---|---|
| `a` | offline: `e^(-θΔt)` | OU decay, Q8.24 |
| `b` | offline: `(1-a)·θ` | OU offset, folded at calibration time — **not** θ and μ loaded separately |
| `β` | offline: causal rolling OLS hedge ratio | Q8.24 |
| `k` | validation-tuned | used as `k²` at runtime via a genuine DSP multiply, not a synthesis-time constant |
| `λ` | validation-tuned | EWMA smoothing factor |
| `entry_threshold`, `exit_threshold` | validation-tuned | FSM comparators |
| `max_forward_fill_bars` | validation-tuned | gap-counter tolerance, bar-count not time |

**Explicitly not loaded onto the FPGA:** σ, μ, θ (θ and μ exist only as
inputs to the offline computation of `a` and `b`).

Reload cadence and whether constants are frozen for the whole
validation+test run vs. reloaded mid-run is still an open item
(Section 8, below) — the ROM interface supports reload either way, but
the reporting methodology needs to be decided before headline numbers
are generated.

---

## 5. Verification, Benchmarking, and DSE Requirements

1. **Golden-reference coefficient parity.** The offline software
   reference (used to generate golden RTL comparison vectors) must use
   the exact same *quantized* Q8.24 `a` and `b` — not the unquantized
   double-precision values — when generating expected OU predictions.
   Otherwise coefficient-quantization error gets misattributed to RTL
   arithmetic error in the numerical validation section.
2. **Cycle-exact residual alignment.** Inject a known spread sequence;
   assert `residual[t] == spread_shiftreg_out[t] - prediction[t]` for
   every cycle, including pipeline fill/drain. Reuse this same
   latency-matched-tap testbench pattern at the EWMA→RSQRT boundary and
   the RSQRT→multiply boundary — anywhere two paths of different depth
   recombine.
3. **Wide-MIN correctness.** Explicit test vectors near the clip
   boundary (`residual² ≈ k²·V_old`) confirming the selected branch
   matches a double-precision reference, not just that saturation
   eventually agrees.
4. **V-register saturation counter.** Run the full test split; assert
   the EWMA accumulator's saturation-event count is zero (or
   documented and explained if not) before trusting any MAE/max-error
   number. This is separate from, and in addition to, the expected
   nonzero contribution-clip counter.
5. **Post-synthesis boundary check.** Build without `keep` first;
   inspect the synthesis/timing report specifically at the z-score→FSM
   boundary for the same finish-adder-fusion pattern seen in
   `rsqrt_q8_24` rounds 5–6. Add `keep` there only if observed, not
   preemptively.
6. **Shared latency definition.** All five benchmarked implementations
   use exactly the same measurement points: START = bar deserialization
   complete; END = signal register valid. Do not substitute wall-clock
   runtime, language overhead, file I/O, or testbench scheduling for
   this definition. The tick/Ethernet stress test additionally reports
   ingestion-stage latency and end-to-end latency under irregular tick
   arrival.
7. **Cross-implementation numerical validation.** Python/Numba, C++,
   Julia, HLS, and RTL must use the same frozen dataset, coefficients,
   estimator, thresholds, staleness policy, and arithmetic definition
   where applicable. Report MAE, maximum error, and signal agreement
   for the fixed-point implementations.
8. **Bootstrap confidence intervals.** Strategy and Monte Carlo results
   are reported as mean, standard deviation, and 95% bootstrap confidence
   interval rather than point estimates alone.
9. **Hardware square-root DSE.** Compare LUT-only against LUT+NR for
   inverse square root using the same vectors and report latency, LUT,
   DSP, BRAM, and MAE. This is a square-root implementation DSE, not a
   variance-estimator DSE.
10. **Precision DSE.** Compare Q8.24 against the selected alternative
    precision configuration(s) using the same algorithm and report
    latency, LUT, DSP, BRAM, and MAE. The final datapath remains a single
    chosen configuration; alternatives are not additional strategy
    branches.
11. Existing block-level assertions unchanged: no signal when STALE;
    exactly one position state at a time; z-score saturates rather than
    overflows; gap counters behave correctly under synthetic gap
    patterns.

1. **Golden-reference coefficient parity.** The offline software
   reference (used to generate golden RTL comparison vectors) must use
   the exact same *quantized* Q8.24 `a` and `b` — not the unquantized
   double-precision values — when generating expected OU predictions.
   Otherwise coefficient-quantization error gets misattributed to RTL
   arithmetic error in the numerical validation section.
2. **Cycle-exact residual alignment.** Inject a known spread sequence;
   assert `residual[t] == spread_shiftreg_out[t] - prediction[t]` for
   every cycle, including pipeline fill/drain. Reuse this same
   latency-matched-tap testbench pattern at the EWMA→RSQRT boundary and
   the RSQRT→multiply boundary — anywhere two paths of different depth
   recombine.
3. **Wide-MIN correctness.** Explicit test vectors near the clip
   boundary (`residual² ≈ k²·V_old`) confirming the selected branch
   matches a double-precision reference, not just that saturation
   eventually agrees.
4. **V-register saturation counter.** Run the full test split; assert
   the EWMA accumulator's saturation-event count is zero (or
   documented and explained if not) before trusting any MAE/max-error
   number. This is separate from, and in addition to, the expected
   nonzero contribution-clip counter.
5. **Post-synthesis boundary check.** Build without `keep` first;
   inspect the synthesis/timing report specifically at the z-score→FSM
   boundary for the same finish-adder-fusion pattern seen in
   `rsqrt_q8_24` rounds 5–6. Add `keep` there only if observed, not
   preemptively.
6. Existing block-level assertions unchanged: no signal when STALE;
   exactly one position state at a time; z-score saturates rather than
   overflows; gap counters behave correctly under synthetic gap
   patterns.

---

## 6. Build Order

| Phase | Block | Status |
|---|---|---|
| 0 | **30-day ADF confirmation** and freeze of `a`, `b`, `β` from the confirmed fit | **next data action** |
| 1 | **Python double-precision golden reference** — complete spread → OU → residual → clipped-EWMA → z-score → FSM chain | after coefficient freeze |
| 2 | `ou_predict.sv` — `a·S_prev + b`, 2-cycle fixed latency, matched shift register for `spread_t` | next RTL block |
| 3 | Residual subtractor (latency-matched) | |
| 4 | Clipped-EWMA variance — wide MIN, round-once, EWMA accumulate, saturation counter | |
| 5 | RSQRT | ✅ already built |
| 6 | Z-score multiplier | ✅ already built |
| 7 | **Hardware DSE** — LUT-only vs. LUT+NR and Q8.24 vs. selected alternative precision | |
| 8 | Position FSM (comb next-state) | after validation sweep provides real `k`, `λ`, thresholds, and `max_forward_fill_bars` |
| 9 | Coefficient ROM / runtime registers | after validation parameters are frozen |
| 10 | Bar ingestion + gap handling | |
| 11 | Top-level integration + per-stage latency counters/probes | |
| 12 | Vivado synthesis/implementation at 200 MHz + resource/timing/power characterization | |
| 13 | Vitis HLS full datapath + co-simulation + export + comparison against RTL | |
| 14 | End-to-end test-split validation and final cross-platform benchmark | final statistical evaluation |
| 15 | Ethernet parser + FIFO / tick-ingestion stress test | integrate last; verify the frozen 6-hour tick slice first |

---

## 7. Benchmark and Reporting Contract

All five implementations — Python/Numba, C++, Julia, Vitis HLS, and RTL —
share the same algorithm, frozen coefficients, dataset split, and latency
measurement definition. The latency interval is:

`START = bar deserialization complete → END = signal register valid`

This excludes file I/O, dataset loading, language startup, operating-system
scheduling, and unrelated testbench overhead. Throughput is measured as
sustained valid samples per second after pipeline fill. FPGA results also
report LUT, FF, DSP, BRAM, WNS, TNS, and estimated power, plus normalized
throughput/LUT, throughput/DSP, and throughput/Watt where applicable.

Strategy and Monte Carlo statistics are reported as mean, standard deviation,
and 95% bootstrap confidence intervals. The final headline strategy metrics
are computed once on the untouched test split.

The hardware DSE contains only two required arithmetic axes: inverse-square-root
implementation (LUT-only vs. LUT+NR) and precision (Q8.24 vs. the selected
alternative configuration(s)). The 128-tap rolling-mean variance estimator is
not a DSE option and is not part of the project.

---

## 8. Open Items (v3 — all resolved except data-dependent items)

**Resolved this phase:**
- ~~Rolling-window length~~ — **30 days.** 14-day has the strongest ADF
  (-9.68) but implies near-continuous recalibration, undercutting the
  offline-calibration/online-inference contract operationally. 60-day is
  weakest (-5.47) and least tradeable. 30-day (-7.81, well past the 1%
  critical value) is the defensible middle and isn't an extreme,
  cherry-pickable choice.
- ~~Recalibration cadence~~ — **weekly.** Against a 30-day window this
  moves meaningfully between recals without going stale; gives ~52 clean
  recal epochs across train; a clean round number to report.
- ~~Freeze vs. reload mid-run~~ — **freeze at end-of-train; single epoch
  for all of validation + test.** Gives one clean, defensible MAE/
  max-error/signal-agreement number. Reload-mid-run is a roadmap item
  (Section 13), not exercised in the reported comparison.
- ~~`config_version` register~~ — **confirmed deferred**, direct
  consequence of the freeze decision above: nothing reloads during the
  reported run, so there's nothing to version yet.
- ~~Symmetric BTC/ETH rolling-hedge validation~~ — **skipped.** BTC/ETH
  already has an honest, documented negative result at the cointegration
  stage (Section 4.1); running the full rolling-hedge validation on a
  pair that isn't being deployed spends time for no build-relevant gain.
  Consistent with "bounded, honest scope."
- ~~Baseline/threshold/sensitivity/Monte Carlo sweep sequencing~~ — runs
  **in parallel** with RTL Phases 0–3 (software-only, non-blocking), but
  must land **before RTL Phase 6 (FSM) and Phase 7 (coefficient ROM)**,
  which need the real validation-selected entry/exit/`k`/`λ`/gap-tolerance
  values. No temporary parameter values are used in the final implementation.
- ~~Tick-slice size and chronological placement~~ — **6-hour window,
  placed immediately after the kline test split ends** (not overlapping
  it), chosen as the highest-trade-volume 6-hour period in that
  post-test window. Placement after the test split keeps "held out"
  airtight rather than merely asserted; peak-volume selection stress-
  tests the FIFO/Ethernet path at genuine burst rate rather than an
  average one.
- ~~Tick-mode ingestion (Stage 1b) scope~~ — **stays in scope.** Already
  exists as a working module (Ethernet parser/FIFO); remaining cost is
  integration and reporting, not fresh RTL.
- ~~Variance-estimator DSE (128-tap rolling mean)~~ — **removed from the
  project entirely.** Not wired in, not reported, and not built into any
  comparison table. Clipped EWMA is the only variance estimator in the
  architecture.
- ~~DDR2/MIG feasibility~~ — **confirmed feasible, primary kline replay
  path.** Dataset is <10MB against 128MB DDR2, standard Xilinx MIG IP,
  nothing exotic. BRAM slice remains the bring-up/simulation fallback.
- ~~OU on-chip equation~~ — frozen: `pred = a·S_prev + b`, offline-folded.
- ~~Which of θ/μ/σ/β actually need to be on-chip~~ — resolved: `a`, `b`,
  `β` only; σ never loaded, μ/θ absorbed into `b`.
- ~~Primary variance estimator~~ — resolved: clipped EWMA; rolling mean
  is a DSE variant, not deleted, not primary.
- ~~Clip-comparison rounding order~~ — resolved: wide format, round once
  on the winner.
- ~~k² multiplication strategy~~ — resolved: runtime DSP, not a
  constant-folded shortcut.
- ~~FSM encoding style~~ — resolved: combinational next-state on
  registered position, not literal 6-state encoding.

- ~~Q8.24 (Phase 0) percentile study~~ — **confirmed on the real train
  split, 30-day rolling hedge, worst-case across a provisional k∈{2.5,
  3.0,3.5}/λ∈{0.94,0.97,0.99} grid:**

  | Signal | P99.9 | P100 | Verdict |
  |---|---|---|---|
  | residual | 0.0062 | 0.0428 | ACCEPT — large headroom |
  | residual² | 3.8×10⁻⁵ | 0.0018 | ACCEPT — large headroom |
  | k²·V (wide, pre-round) | 2.9×10⁻⁴ | 0.0207 | ACCEPT — large headroom |
  | V (post-round) | 2.4×10⁻⁵ | 0.0017 | ACCEPT — large headroom |
  | z (before ±8 saturation) | 15.3 | 363.8 | N/A — always explicitly saturated to ±8 by design |

  Q8.24 is not just adequate but generously oversized on the
  residual/variance side (~1 of 8 integer bits actually used at P99.9);
  **kept uniform anyway** — narrower per-signal int_bits would add
  format-conversion logic at every pipeline boundary, the same bug class
  already caught twice (residual alignment, wide-MIN rounding), for a
  precision gain (~10⁻⁵ relative error at Q8.24 already) that doesn't
  move any threshold decision. z-score saturation at ±8.0 is
  0.374%-worst-case-across-the-grid (not a single trajectory — the real
  figure for whichever k/λ the validation sweep picks will likely be
  lower) and is expected, designed behavior (Section 6), not a format
  concern: entries/exits trigger around z≈2–3, so a saturated z=8 and an
  unsaturated z=363 both mean "far past threshold" to the FSM.

**Still open — genuinely data-dependent, cannot be resolved without
running it against the actual dataset:**
- **30-day rolling-hedge ADF confirmation.** `rolling_hedge_spread.json`
  on disk is still the 60-day run (ADF -5.47, stationary at 5%,
  confirmed against real data). The 30-day window's ADF/p-value hasn't
  been generated against the real dataset yet — `range_study.py`'s
  `half_life=4330 bars` (vs. 8159 at 60-day) is directionally consistent
  with the expected shorter-window-shorter-half-life pattern but isn't
  itself a stationarity confirmation. Run
  `rolling_hedge_spread.py --window-days 30` to close this out.
- **Final validation-selected parameters.** `k`, `λ`, `entry_threshold`,
  `exit_threshold`, and `max_forward_fill_bars` must come from the
  validation split. No temporary values are used as final RTL inputs.
- **Final sqrt/precision DSE choice.** The LUT-only vs. LUT+NR and
  precision alternatives must be evaluated with the same golden vectors
  before the final hardware configuration is frozen.
- **Tick-slice file verification.** Confirm that the actual `ticks.bin`
  used for the hardware stress test spans the frozen 6-hour, post-test-split,
  highest-volume window. If the existing file does not match that definition,
  regenerate it before the Ethernet/tick stress test.