<p align="center">
  <img src="assets/header.jpg" alt="curtailment-silicon header banner" width="100%" />
</p>

# curtailment-silicon

**CAISO Renewable Energy Curtailment Accounting, Hirth (2013) Solar/Wind Value-Factor Cannibalization & 1,024-Design Fused Battery Curtailment-Recovery Engine — Hand-Emitted Apple Silicon ARM64+NEON Mach-O (`16,638 B`, zero compiler, zero libc/libm).**

`curtailment-silicon` compiles Python-authored 32-bit AArch64+NEON machine-code words directly into a standalone, inline-SHA-256-signed macOS ARM64 executable (`dist/curtailment_arm64`) that talks to the XNU kernel via raw `svc #0x80` traps. On **official California ISO (CAISO) 5-minute production & curtailment records (2024–2025), CAISO OASIS SP15 Day-Ahead hourly LMPs, and UTC-aligned U.S. EIA-930 2025 CISO telemetry**, it runs full-year curtailment accounting, hypothetical SP15 hub valuation, a 64-scenario Hirth (2013) penetration sweep, and a **1,024-design battery capture sweep (`8,994,816` battery-hours)** in **3.25 ms** on Apple M5 Max — **1.01x vs fully matched `-O3 -mcpu=native` NEON-C (effective Apple Silicon 4-pipe FP64 roofline parity with bit-exact `0.00e+00` output agreement)**, **5.57x faster than matched Scalar-C**, **12.8x faster than vectorized NumPy**, and **261.3x faster than a pure-Python battery-dispatch loop**, with **Class A FP64 parity (`1.08e-14` column-scaled, `1.00e-13` elementwise vs NumPy oracle)**.

---

## Key Headline Results (Apple M5 Max, Real CAISO 2024 Full-Year Panel)

| Engine | Compute Median | Speedup vs Engine | Throughput | Binary Size | Max Col-Scaled Rel Err vs Oracle | Max Elementwise Rel Err vs Oracle | Max Rel Err vs ARM64 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Raw ARM64+NEON (`dist/curtailment_arm64`)** | **3.25 ms** | **1.00x (baseline)** | **2,767.0 M batt-hr/s** | **16,638 B** | **1.08e-14 (Class A)** | **1.00e-13** | **0.00e+00** |
| Matched NEON-C (`-O3 -mcpu=native`) | 3.27 ms | **1.01x** | 2,751.3 M batt-hr/s | 34,464 B | 1.08e-14 (Class A) | 1.00e-13 | 0.00e+00 |
| Matched Scalar-C (`-fno-tree-vectorize`) | 18.10 ms | **5.57x** | 496.9 M batt-hr/s | 34,464 B | 7.23e-15 (Class A) | 3.06e-14 | 7.97e-15 |
| Vectorized NumPy (`1,024`-wide per hour) | 41.66 ms | **12.82x** | 215.9 M batt-hr/s | — | 0.00e+00 (Oracle) | 0.00e+00 (Oracle) | 1.08e-14 |
| Pure Python Loop *(battery dispatch only, 32-design extrap.)* | 849.43 ms | **261.3x** *(batt-only)* | 10.6 M batt-hr/s | — | — | — | — |

<p align="center">
  <img src="assets/curtailment_benchmark.png" alt="curtailment-silicon Apple M5 Max benchmark and CAISO empirical dashboard" width="100%" />
</p>

---

## Fair Controlled Comparison & Apple Silicon Microarchitecture

Both `dist/curtailment_arm64` and `baselines/c/curtailment_c_simd.c` implement the **exact same 5 optimizations, branch structure, security checks, matched 4096-byte page pre-touch, and hardware timer boundaries** (zero algorithmic shortcuts withheld from C; `baselines/c/curtailment_c.c` likewise ports the matched algebraic SoC recurrence, 24B/40B AoS layouts, 4-slot ring buffer, and page pre-touch):

1. **8-Design (`4 x .2d`) 4-Pipe Saturation with Zero State Spills:** Apple M5 cores expose four 128-bit FP64 NEON execution pipes. Tiling 8 battery designs (`4 x .2d`) pins all 20 state/accumulator vectors (`soc[0..3]`, `rec[0..3]`, `tot_dis[0..3]`, `peak_nl[0..3]`, `net_arb[0..3]`) plus `p_max[0..3]` permanently in `v0..v23`, streaming tile constants from a 6-cache-line L1-hot frame.
2. **5-Cycle Algebraic SoC Recurrence (`fmin.2d` + `fsub.2d`):** Factoring `draw_want = want * inv_eta_d` off the `soc` dependency chain and executing `draw_soc = min(draw_want, soc); soc -= draw_soc; dis = draw_soc * eta_d` (and analogously `soc_next = min(e_max, soc + eta_c * min(c_eff, p_max))` on charge) reduces the loop-carried `soc` latency to **5 cycles** while preserving Class A (`< 1e-12`) IEEE-754 parity.
3. **Fused AoS Hot-Stream Packing:** Part 1 packs the hourly time series into contiguous 24-byte (`c_eff, net_load, price`) and 40-byte (`s_pot, w_pot, load, net_load, price`) AoS records so Part 2 and Part 3 stream sequentially from L1/L2 cache.
4. **4-Slot Power-of-2 Ring Buffer & 4x Unrolling (Part 2):** Part 2 evaluates 4 VRE scenarios (`2 x .2d`) simultaneously with zero accumulator spills and static ring slots (`0/32/64/96 B`) across a 4x-unrolled hourly loop.
5. **4-Hour (`2 x .2d`) Unrolled OLS (Part 1C) & Matched Page Pre-Touch:** Both ARM64 and NEON-C pre-touch every 4096-byte page of `out_buf` and `scratch` before reading `CNTVCT_EL0`.

**Why ARM64 vs Matched NEON-C converges to `1.01x`:** Once all 5 optimizations are ported fairly to `clang -O3 -mcpu=native`, both engines saturate Apple M5's 4-pipe FP64 execution roofline (`~44` FP64 NEON ops/iter on discharge, `~36` on charge -> `~97%` peak FP64 throughput on Part 3). Our hand-assembled Mach-O still edges out Clang by `~0.6%` overall (`1.01x` on 2024, `1.01x` on 2025, `1.036x` on 100% charge, `1.188x` on Part 1) via pipe-interleaved `fmin/fmax/fmul/fmla` scheduling, zero-cycle `movi.2d #0` zero idioms (zero `eor.16b` stalls), 1-branch bottom-tested loops, and early `fcmp` branch resolution — while eliminating the entire C toolchain/libc/dyld stack in **`16,638 B`** (vs `34,464 B` for Clang).

---

## Empirical Energy Economics Findings (Real CAISO 2024–2025 + EIA-930 Data)

### 1. CAISO Curtailment Accounting, Matched Seasonal Control & Hypothetical SP15 Hub Valuation

All quantities below are computed directly from official CAISO 5-minute `Production` & `Curtailments` records paired with CAISO OASIS SP15 Day-Ahead hourly LMPs (`TH_SP15_GEN-APND`) and UTC-aligned EIA-930 2025 `CISO` telemetry. Including **Jan–May 2024** (`3,648h`, leap year 2024) provides a direct matched seasonal control against **Jan–May 2025** (`3,624h`):

| Metric | Full-Year 2024 (8,784h) | Jan–May 2024 Control (3,648h) | Jan–May 2025 (3,624h) |
| :--- | ---: | ---: | ---: |
| Gross System Load | 225.00 TWh | 82.41 TWh | 85.08 TWh |
| Dispatched Solar / Wind Generation | 50.88 / 22.31 TWh | 18.59 / 9.87 TWh | 21.95 / 9.95 TWh |
| **Total Curtailed VRE (`C_sol + C_wnd`)** | **3.423 TWh (3,423,377 MWh)** | **2.595 TWh (2,595,132 MWh)** | **2.742 TWh (2,741,671 MWh)** |
| Solar Curtailment / Rate (`ΣC_s / Σ(G_s+C_s)`) | 3.193 TWh (**5.90%**) | 2.421 TWh (**11.52%**) | 2.521 TWh (**10.30%**) |
| Wind Curtailment / Rate (`ΣC_w / Σ(G_w+C_w)`) | 0.231 TWh (**1.02%**) | 0.174 TWh (**1.74%**) | 0.220 TWh (**2.17%**) |
| Combined VRE Curtailment Rate | **4.47%** | **8.36%** | **7.91%** |
| **Local Congestion vs System Oversupply** | **92.08% Local** (3.152) / **7.92% System** (0.271) | **93.55% Local** (2.428) / **6.45% System** (0.168) | **79.89% Local** (2.190) / **20.11% System** (0.551) |
| SP15 DA Hub Baseload Mean LMP (`P_base`) | $32.68 / MWh | $27.00 / MWh | $27.36 / MWh |
| **Solar Capture Price & Value Factor (`VF_sol`)** | **$12.18 / MWh (`VF = 0.373`)** | **-$5.63 / MWh (`VF = -0.208`)** | **+$2.11 / MWh (`VF = +0.077`)** |
| Wind Capture Price & Value Factor (`VF_wnd`) | $31.67 / MWh (`VF = 0.969`) | $25.40 / MWh (`VF = 0.941`) | $26.61 / MWh (`VF = 0.972`) |
| **Curtailment at Negative SP15 DA LMP (`P_t < 0`)** | **2.665 TWh (77.85%)**, `-$68.67M` *(hub proxy)* | **2.338 TWh (90.09%)**, `-$65.12M` *(hub proxy)* | **2.374 TWh (86.59%)**, `-$40.85M` *(hub proxy)* |
| **Curtailment at Non-Negative SP15 DA LMP (`P_t >= 0`)** | **0.758 TWh (22.15%)**, `+$15.43M` *(hub proxy)* | **0.257 TWh (9.91%)**, `+$5.43M` *(hub proxy)* | **0.368 TWh (13.41%)**, `+$6.11M` *(hub proxy)* |
| Net Signed Hypothetical SP15 DA Valuation (`Σ P_t C_t`) | -$53.25M | -$59.69M | -$34.74M |
| Negative-Price Hours / Curtailment Hours | 1,169 h / 4,170 h | 928 h / 1,676 h | 797 h / 2,062 h |
| Peak / Min Observed Net Load | 41,809 MW / -1,392 MW | 27,299 MW / -1,392 MW | 32,776 MW / -794 MW |
| **Max Observed 3-Hour Net-Load Ramp** *(unfiltered; ends HE20)* | **20,178 MW / 3h** (2024-05-12 HE20) | **20,178 MW / 3h** (2024-05-12 HE20) | **21,506 MW / 3h** (2025-05-10 HE20) |
| First-Order Merit-Order OLS (`β`, `R²`) | `$3.32 / MWh per GW` (`R² = 0.545`) | `$4.49 / MWh per GW` (`R² = 0.622`) | `$3.28 / MWh per GW` (`R² = 0.828`) |
| EIA-930 CISO `Other` Proxy (incl. Battery) | — | — | `4.90 TWh` chg @ `-$1.63/MWh` → `4.25 TWh` dis @ `+$46.43/MWh` (`$48.06/MWh` spread) |

**Three key economic takeaways (with matched seasonal controls):**
- **Solar value factor actually *improved* YoY in Spring 2025, while System oversupply more than tripled:** Comparing full-year 2024 against Jan–May 2025 mixes seasons. Against the matched **Jan–May 2024** baseline, CAISO's spring solar capture price *rose* from **`-$5.63/MWh` (`VF = -0.208`)** to **`+$2.11/MWh` (`VF = +0.077`)** and solar curtailment rate eased slightly (`11.52%` → `10.30%`), reflecting expanding midday battery charging and slightly higher load (`82.41` → `85.08 TWh`). Simultaneously, **System-wide oversupply curtailment more than tripled** from **`6.45%` (`168 GWh`)** to **`20.11%` (`551 GWh`)**, while CAISO's official monthly series (`data/caiso_curtailments_monthly.csv`) shows annual curtailment rising from **0.19 TWh (2015)** → **1.59 TWh (2020)** → **3.42 TWh (2024)** → **3.77 TWh (2025)** → **5.60 TWh through Nov 2026** (peaking at **1.46 TWh in April 2026**).
- **Hypothetical SP15 DA hub valuations are not realized settlement cash flows:** In 2024, **77.85%** of curtailed volume (`2.665 TWh`) occurred during negative SP15 Day-Ahead hub prices (`1,169` hours, `-$68.67M` hypothetical DA hub value), while **22.15%** (`0.758 TWh`) occurred at non-negative SP15 DA prices (`+$15.43M`, net `-$53.25M`). These figures are **hypothetical Day-Ahead hub valuations**, not actual generator settlements: real-time (5-min/15-min) LMPs differ from DA prices, and because `92.08%` of curtailment is `Local` congestion, generator-specific nodal LMPs can be substantially lower than the `TH_SP15_GEN-APND` trading hub.
- **UTC-aligned EIA-930 CISO battery proxy captures a `$48.06/MWh` spread across mixed negative and positive charging hours:** Aligning EIA-930 `UTC Time at End of Hour` timestamps directly to CAISO's `America/Los_Angeles` operating hours yields `r = 0.9998` winter (Jan–Feb) and `r = 0.9985` DST (Mar–May) solar correlation (`r = 0.9989` overall, `r = 0.9938` load). Across Jan–May 2025, EIA-930 `CISO` `Other Fuel Sources (Adjusted)` (a proxy that bundles utility-scale battery storage with non-battery generation) recorded **`4.90 TWh`** of net charging at a weighted average **`-$1.63/MWh`** — of which **`3.05 TWh` (`62.23%`)** occurred during negative SP15 hours, while peak charging (`7,437 MW` on `2025-05-01 HE12`) occurred at positive **`+$7.07/MWh`** — paired with **`4.25 TWh`** of net discharge at **`+$46.43/MWh`** (`$48.06/MWh` gross spread; peak discharge `8,819 MW` on `2025-05-20 HE20` at `+$45.86/MWh`).

---

### 2. Hirth (2013) VRE Penetration & Value-Factor Cannibalization Sweep (CAISO 2024)

Scaling 2024 potential solar & wind (`G_t + C_t`) symmetrically from `0.50x` to `3.00x` against 2024 hourly load (`min_net_load = 0 MW`, enforcing strict energy conservation `u_t = min(V_t, max(0, min_nl - (L_t - V_t)))` and `D_t = V_t - u_t` for any `min_nl`):

| Fleet Scale (`α_s = α_w`) | VRE Potential | Delivered VRE | Structural Surplus Curtailment | Curtailment Rate | VRE Load Share | Zero-Curt Hours | Max 3h Net-Load Ramp | `VF` (Fixed LMP) | `VF` (Merit-Order Adj.) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.50x** | 38.31 TWh | 38.31 TWh | 0.000 TWh | 0.00% | 17.03% | 100.00% | 14,447 MW | 0.509 | **0.834** |
| **0.75x** | 57.46 TWh | 57.46 TWh | 0.003 TWh | 0.01% | 25.54% | 99.93% | 18,469 MW | 0.509 | **0.674** |
| **1.00x** | 76.62 TWh | 76.21 TWh | 0.410 TWh | 0.54% | 33.87% | 97.43% | 22,623 MW | 0.517 | **0.461** |
| **1.25x** | 95.77 TWh | 92.77 TWh | 3.007 TWh | 3.14% | 41.23% | 90.61% | 25,369 MW | 0.552 | **0.227** |
| **1.50x** | 114.93 TWh | 106.09 TWh | 8.835 TWh | 7.69% | 47.15% | 82.51% | 28,815 MW | 0.599 | **-0.011** |
| **2.00x** | 153.24 TWh | 123.87 TWh | 29.363 TWh | 19.16% | 55.05% | 68.84% | 33,578 MW | 0.682 | **-0.436** |
| **3.00x** | 229.86 TWh | 144.58 TWh | 85.279 TWh | 37.10% | 64.26% | 60.21% | 36,574 MW | 0.782 | **-1.559** |

Comparing `VF (Fixed)` vs `VF (Merit-Order Adj.)` highlights two distinct mechanisms:
- Under **fixed historical prices**, clipping midday surplus at `1.5x–3.0x` removes the lowest-priced midday solar hours first, mechanically pushing the remaining delivered energy's fixed-price average *up* (`0.517 -> 0.782`).
- Under **first-order merit-order price response** (`P_adj = clip(P_t + β(R_clamp - N_t), -$150, $1000)`), expanding VRE drives midday net load downward across the supply stack, pushing the capture value factor monotonically from **`0.834` (0.5x)** → **`0.461` (1.0x)** → **`-0.011` (1.5x)** as maximum 3-hour net-load ramps reach **33.6 GW/3h at 2.0x** (note: the 3-hour ramp scan checks all hours `t >= 3` without an evening filter; empirically the observed historical maxima occur ending at `HE20`).

---

### 3. 1,024-Design Battery Curtailment-Recovery Frontier (CAISO 2024)

Selected designs from the 4D grid (`8 P_max × 8 Duration × 4 RTE × 4 Discharge Thresholds`) at `RTE = 85%`, `θ_dis = P65 (20,579 MW)`, comparing two curtailment-accessibility input cases under our causal greedy dispatch rule: **All Curtailment (`3.423 TWh`, assuming storage is sited to access both local and system curtailment)** vs **System-Only Curtailment (`0.271 TWh`, excluding local congestion pockets)**:

| Power `P_max` | Duration | Energy `E_max` | Recovered (All) | Recovery % (All) | Average Recovered MWh / MWh Cap | Net Arb (All) | Recovered (Sys-Only) | Recovery % (Sys-Only) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 MW | 2h | 2 GWh | 0.516 TWh | 15.06% | **257.8 MWh/MWh** | $19.10M | 0.104 TWh | 38.43% |
| 1,000 MW | 4h | 4 GWh | 0.760 TWh | 22.19% | 189.9 MWh/MWh *(incr. 2h→4h: **122.0**)* | $28.81M | 0.134 TWh | 49.44% |
| 3,000 MW | 4h | 12 GWh | 1.213 TWh | 35.43% | 101.1 MWh/MWh | $53.00M | 0.189 TWh | 69.80% |
| 6,000 MW | 4h | 24 GWh | 1.365 TWh | 39.88% | 56.9 MWh/MWh | $61.65M | 0.223 TWh | 82.11% |
| 12,000 MW | 4h | 48 GWh | 1.425 TWh | 41.64% | 29.7 MWh/MWh | $64.47M | 0.249 TWh | 91.71% |
| 12,000 MW | 8h | 96 GWh | 1.486 TWh | 43.40% | 15.5 MWh/MWh | $67.87M | **0.271 TWh** | **100.00%** |

*Note on Average vs Incremental Marginal Recovery:* The column `Average Recovered MWh / MWh Cap` equals `recovered_mwh / E_max` (effective annual full-capacity-equivalent curtailment cycles). True incremental marginal recovery drops much faster — e.g., extending a `1,000 MW` (`RTE = 85%`, `P65`) battery from `2h` (`0.5155 TWh`) to `4h` (`0.7596 TWh`) yields **`122.01 MWh/MWh`** on the added `2,000 MWh` of storage, versus `189.9 MWh/MWh` average across all `4,000 MWh`.

**Two dispatch-rule & grid-engineering findings from the full 1,024-design sweep:**
1. **Spring discharge-threshold bottleneck:** Holding `12 GW / 48 GWh (RTE = 85%)` constant, relaxing the discharge threshold from `P85` (`24,047 MW`) → `P75` (`22,086 MW`) → `P65` (`20,579 MW`) → `P50` (`18,430 MW`) triples curtailment recovery from **`0.767 TWh` (22.4%)** → **`1.131 TWh` (33.0%)** → **`1.425 TWh` (41.6%)** → **`2.291 TWh` (66.9%, `$115.44M` hypothetical DA hub arbitrage)**. In mild spring weather (March–May), evening net load stays below `20–24 GW` for multi-day stretches; a high discharge trigger leaves batteries full and unable to absorb the next day's solar surplus.
2. **Explicit no-discharge-during-curtailment rule & the `353.0 MW` peak-shaving ceiling:** Our causal dispatch rule prohibits battery discharge in any hour with positive effective curtailment (`c_eff > 0`), which applies to **`4,170` of `8,784` hours** in 2024 (including `605` hours where net load exceeds `P65`). On CAISO's annual peak day (`2024-09-05`), `HE19` reached `41,456.2 MW` net load while recording **`13.16 MWh`** of curtailment — blocking discharge at `HE19` under this rule — whereas the annual peak `41,809.3 MW` occurred one hour later at `HE20` with zero curtailment (where `12 GW / 48 GWh P65` actually discharged **`2,147.1 MW`**). Consequently, the `353.0 MW` peak-shaving ceiling (`41,809.3 - 41,456.2 MW`) across all 1,024 designs is a direct artifact of the strict `c_eff > 0` no-discharge rule at `HE19`, compounded by scarce late-summer curtailment; allowing simultaneous discharge during trace local curtailment or grid-price-triggered charging would deliver substantially higher peak reduction.

---

## Interleaved Hardware Benchmarks & Binary Receipts

Measured on **Apple M5 Max (`arm64`, macOS 27.3.1, Apple Clang 21.0.0)** via 15 interleaved rotating-order repetitions after 5 warm-ups (`scripts/benchmark.py`):

| Panel | Workload | Raw ARM64+NEON | Matched NEON-C (`-O3 -mcpu=native`) | Matched Scalar-C (`-fno-tree-vectorize`) | Vectorized NumPy | Python Loop *(batt-only, 32-des extrap.)* | ARM64 vs NEON-C | ARM64 vs Scalar-C |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CAISO 2024 Full Year** | `8,784h × (64 VRE + 1,024 Batt)` | **3.251 ms** (σ=0.014) | 3.269 ms (σ=0.010) | 18.102 ms (σ=0.070) | 41.661 ms | 849.43 ms | **1.01x** | **5.57x** |
| **CAISO Jan–May 2025** | `3,624h × (64 VRE + 1,024 Batt)` | **1.331 ms** (σ=0.007) | 1.338 ms (σ=0.008) | 7.458 ms (σ=0.039) | 17.505 ms | 350.85 ms | **1.01x** | **5.60x** |

*Live `CNTFRQ_EL0` note on Apple M5 Max / macOS 27:* Every binary reads its live hardware `CNTFRQ_EL0` and performs overflow-safe integer conversion (`(ticks/freq)*1e9 + ((ticks%freq)*1e9)/freq`). On Apple M5 / macOS 27, XNU exposes `CNTFRQ_EL0 = 24,000,000 Hz` for macOS 14.0 `LC_BUILD_VERSION` Mach-Os (`dist/curtailment_arm64`) and `1,000,000,000 Hz` (ARMv8.6 `FEAT_ECV`) for SDK-27 Clang builds (`build/curtailment_c*`). Subprocess wall-clock minus compute overhead matches across all three binaries (`2.18–2.41 ms` on 2024, `2.14–2.27 ms` on 2025), confirming exact nanosecond calibration.

**Shipped Binary Receipt (`data/benchmark_results.json`):**
- `dist/curtailment_arm64`: `16,638 B` (`8,384 B` `__text` = `2,096` instructions, **`508` NEON `.2d` ops**, `0` `eor.16b` stalls, `104 B` `__const`, `nm -u` empty, valid `codesign -vvv`, Darwin ABI `x29` frame-pointer compliant), SHA-256 `73ecf4ea427f0d8412bee9f68d1fd806fcbb4fa555489456c827ee97d17dd17b`
- Local C baseline builds (`build/curtailment_c_simd`, `build/curtailment_c`, `34,464 B` each on Apple Clang 21.0.0) are compiled locally with `-mcpu=native` during `scripts/verify.sh` Gate 2 and verified against the oracle in Gate 4 (their SHA-256 hashes are host/compiler-specific and recorded in `data/benchmark_results.json` for the benchmark host).

---

## Hardened Security, I/O & Protocol Guarantees

- **Private Anonymous Input Copy:** Input files are verified as regular files via `fstat64`, bounded (`<= 512 MiB`), and copied into private anonymous RAM (`MAP_PRIVATE | MAP_ANON`), eliminating mutable-mmap concurrent-writer TOCTOU hazards.
- **Zero-TOCTOU Output Aliasing Guard:** Outputs are opened with `O_WRONLY | O_CREAT` (**without `O_TRUNC`**), checked via `fstat64` `(st_dev, st_ino)` against the open input file (exiting `4` without touching input on direct or symlink aliasing), then truncated via `ftruncate(fd, 0)`, written in a partial-write loop, and closed with a checked `SYS_CLOSE` (`exit 5` on error).
- **Bidirectional IEEE-754 Finiteness Guards:** Both inputs (`exit 3`) and computed outputs (`exit 7`, before opening the output path!) are scanned for `NaN` and `±Inf` (`(bits & 0x7FF0000000000000) == 0x7FF0000000000000`).
- **Darwin ARM64 ABI Discipline:** `x29` (`fp`) strictly maintains a valid frame record `(prev_fp, saved_lr)` on the stack; persistent app state lives in `x28`, and `x18` is never referenced (`tests/test_binary_hygiene.py`).
- **Deterministic Exit Codes (`tests/test_parity.py`):** `0` OK, `1` bad argc, `2` input I/O/non-regular error, `3` malformed header/size/non-finite/domain violation, `4` output open error or input==output alias, `5` output truncate/write/close error (`RLIMIT_FSIZE` tested), `6` anon mmap error (live `emit_mmap_anon` + disassembly tested), `7` non-finite computed output.

---

## Scope, Limitations & Where We Lose

1. **Historical Profile Scaling Without Network, Thermal, or Investment Feedback:** Part 2 scales historical 2024 CAISO solar & wind profiles proportionally (`α_s S_pot,t + α_w W_pot,t`) against fixed 2024 demand. It does not solve an AC/DC security-constrained optimal power flow (SCOPF), generator unit commitment, inter-tie elasticities, or long-run capacity expansion.
2. **First-Order Merit-Order Price Proxy vs Nodal LMP Formation:** `vf_merit_adj` applies a linear OLS net-load price slope (`β = $3.32/MWh/GW` in 2024, `R² = 0.545`) clipped to CAISO's `[-$150, $1000]` bid bounds. At extreme penetration (`2.0x–3.0x`), real markets exhibit nonlinear step changes (gas-to-zero-marginal-cost cliffs, PTC negative-bidding floors, and endogenous storage entry). Treat `vf_merit_adj` at `>= 2.0x` as a directional stress indicator, not a literal price forecast.
3. **Hypothetical SP15 DA Hub Valuation vs Realized Settlement Basis:** `Σ P_t C_t` values curtailed volumes at the `TH_SP15_GEN-APND` Day-Ahead hub LMP. Actual curtailment occurs primarily in Real-Time (FMM/RTD) and `92.08%` is `Local` congestion where nodal LMPs diverge from hub prices; furthermore, project-level PPA structures and PTCs fall outside wholesale hub accounting.
4. **Local Congestion Accessibility & Causal Greedy Dispatch Rule:** `92.08%` of CAISO 2024 curtailment (`3.152 TWh`) is tagged `Local`. We report both `All Curtailment` (`caiso_2024.bin`) and `System-Only` (`caiso_2024_sysonly.bin`, `271 GWh`) as two curtailment-accessibility input cases under one fast causal greedy rule (no-discharge when `c_eff > 0`, threshold discharge above `θ_dis`). These are *not* formal upper/lower bounds on physical storage potential: a perfect-foresight LP/DP co-optimizing energy arbitrage and permitting discharge during trace local curtailment would recover more curtailment and achieve far greater peak shaving than this causal rule.
5. **DST Interpolation, June 2025 CAISO Report Cutoff & EIA-930 Proxy Bundling:**
   - *DST handling:* Each hourly panel linearly interpolates **1 non-existent spring-forward hour** (`2024-03-10 HE03` and `2025-03-09 HE03`) across production, SP15 LMP, and EIA-930 series, and folds fall-back `HE25` into `HE24`. All other hours (`8,783/8,784` in 2024; `3,623/3,624` in Jan–May 2025) are directly observed.
   - *June 2025 CAISO cutoff:* CAISO discontinued its 5-minute `Production and Curtailments Data` workbook curtailment sheet on June 1, 2025; hence our 2025 hourly binary panel covers Jan–May 2025 (`3,624h`), paired with CAISO's full monthly history through November 2026 (`data/caiso_curtailments_monthly.csv`).
   - *EIA-930 `Other` proxy:* Although EIA-930 added a dedicated `Battery Storage (Adjusted)` column in 2025, `CISO` continued reporting battery net generation inside `Other Fuel Sources (Adjusted)`, which bundles utility-scale storage alongside non-battery baseload generation.
6. **Where Raw ARM64 Loses:**
   - **Portability:** `dist/curtailment_arm64` runs strictly on macOS Apple Silicon (`arm64`). For Linux/x86-64/cloud servers, use the portable `#if defined(__aarch64__)`-guarded C baselines (`baselines/c/curtailment_c*.c`).
   - **Parity vs Matched Compiler Speed:** Once C receives the exact same algebraic SoC recurrence, 8-design NEON tiling, and AoS packing, `clang -O3 -mcpu=native` hits ~99.4% of raw ARM64 speed (`3.27 ms` vs `3.25 ms`) with far better portability and maintainability.
   - **Multi-Core Scaling & Complex Optimization:** Our kernel is single-threaded (`3.25 ms`). On `100,000+` battery designs or nodal LP/MIP co-optimization, a multi-threaded C/Rust engine or a commercial MILP solver (HiGHS/Gurobi) beats a single-threaded raw Mach-O cleanly.

---

## Primary Data Sources & Reproducibility

All pinned datasets in `data/manifest.json` (verified with duplicate-JSON-key rejection in `scripts/fetch_data.py --verify`) originate from official public CAISO and U.S. EIA releases:
1. **CAISO Production & Curtailments Data (5-min):** [2024](https://www.caiso.com/documents/production-and-curtailments-data-2024.xlsx) & [2025](https://www.caiso.com/documents/production-and-curtailments-data-2025.xlsx)
2. **CAISO Monthly Wind & Solar Curtailment History (2014–Nov 2026):** [`curtailments-monthly.csv`](https://www.caiso.com/content/charts/curtailments-monthly.csv)
3. **CAISO OASIS Day-Ahead Hourly LMPs (`PRC_LMP`, `TH_SP15_GEN-APND`):** [`oasis.caiso.com/oasisapi/SingleZip`](https://oasis.caiso.com/oasisapi/SingleZip)
4. **U.S. EIA Form EIA-930 Hourly Electric Grid Monitor (2025 `CISO`):** [`EIA930_BALANCE_2025_Jan_Jun.csv`](https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2025_Jan_Jun.csv) & [`Jul_Dec.csv`](https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2025_Jul_Dec.csv)

## Quickstart & Local Verification

```bash
# Run all 6 hardened local verification gates (read-only manifest verify,
# rebuild ARM64 + matched C baselines, disassembly/ABI/leak hygiene, Class A
# parity + deterministic exit codes, ruff lint, and benchmark/README/chart checks):
bash scripts/verify.sh

# Run the standalone zero-libc ARM64 binary directly:
./dist/curtailment_arm64 data/caiso_2024.bin /tmp/caiso_2024_out.bin

# Re-run interleaved hardware benchmarks & regenerate charts:
python3 scripts/benchmark.py --native-reps 15 --warmup 5
python3 scripts/plot_benchmark.py

# Refresh raw primary-source downloads from CAISO/OASIS/EIA-930 (mutually exclusive with --verify):
python3 scripts/fetch_data.py --refresh
```

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (curtailment-silicon):** **No for general production (`1.01×`, statistical tie vs matched NEON-C / LLVM) — Rust / C with explicit NEON intrinsics is the pragmatic choice.** Bit-exact tie (1.01×, 3.251 vs 3.269 ms) once the 5-cycle algebraic SoC recurrence & 8-design NEON tile are ported to C; proves the 5.57× vs scalar C & 12.8× vs NumPy belong to the algorithm + NEON. Virtually all of the speedup over scalar C (`5.57×`) and high-level runtimes comes from algorithmic design and 128-bit NEON vectorization — both equally achievable in Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) with cross-platform portability and compile-time safety. Raw ARM64+NEON's distinct value here is the `16,638 B` zero-libc Mach-O footprint and direct instruction-level auditability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`CAISO 2024 8,784h × (64 VRE + 1,024 Battery Designs)`) | **`3.251 ms`** (`1.00×`) | `3.269 ms` (**`1.01×`**) | `18.102 ms` (`5.57×`) | 41.66 ms (849.4 ms Py loop) (`12.8×` vs NumPy (261× Py loop)) |
| **Binary Footprint & Imports** | **`16,638 B`**, `678` NEON/Q ops (`508` `.2d`, `0` `eor.16b`), **`0` libc/libm imports** | `34,464 B` (`clang`/LLVM; same backend as `rustc`) | ~`34–51 KiB` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

---

## Complete 66/66 Apple M5 Max Census Receipt (Dec 25, 2026)

| Audit Field | Value |
| :--- | :--- |
| **Host & Toolchain** | Apple M5 Max (`arm64`, macOS 27.3.1, Apple Clang 21.0.0; 15 interleaved rotating-order trials after 5 warmups via `CNTVCT_EL0`) |
| **`arm64_ms`** | `3.2508 ms` (CAISO 2024 full year, σ=0.0144 ms; CAISO Jan–May 2025: `1.3312 ms`, σ=0.0067 ms) |
| **`fair_c_ms`** | `3.2693 ms` (matched NEON-C `-O3 -mcpu=native` strict IEEE-754 + `restrict`, σ=0.0097 ms; Jan–May 2025: `1.3383 ms`, σ=0.0075 ms) |
| **`live_ratio`** | **`1.0057x`** (`1.01x` rounded; Jan–May 2025: `1.0053x` / `1.01x`) |
| **`prior_ratio`** | `1.0106x` (`1.01x` rounded; prior Apple M5 Max run: `3.1687 ms` vs `3.2023 ms`) |
| **`handicap_fixed`** | **Symmetric hygiene:** ARM64 replaced all 59 `eor.16b v,v,v` non-zeroing stalls -> `movi.2d #0` (`0` `eor.16b` left), converted 4 hot 2-branch loops (`_p1_vloop`, `_p1b_loop`, `_ols_loop4`, `_p2_hr_loop4`) to 1-branch bottom-tested loops, 64B-aligned Part 2 ring buffer + `ld1r.2d` for `nl`/`price`; C baselines added explicit `restrict` to all 32 disjoint buffer pointers (verified Apple Clang 21.0.0 emitted identical 2,680-insn binary) |
| **`c_ffast_math_check`** | **PASS** — zero `-ffast-math` across `scripts/verify.sh` and `baselines/c/*.c` (strict IEEE-754 `-O3 -mcpu=native -Wall -Wextra -Werror`; bit-exact `0.00e+00` vs ARM64, Class A `1.08e-14` vs NumPy oracle) |
| **`verdict`** | **`STATISTICAL_TIE` (`1.0057x`)** — true Apple M5 4-pipe FP64 roofline parity with bit-exact IEEE-754 agreement; `scripts/verify.sh` 6/6 gates PASS |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

## License

MIT License — Md Deluair Hossen (`deluair@users.noreply.github.com`).
