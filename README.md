<p align="center">
  <img src="assets/header.jpg" alt="curtailment-silicon header banner" width="100%" />
</p>

# curtailment-silicon

**CAISO Renewable Energy Curtailment Accounting, Hirth (2013) Solar/Wind Value-Factor Cannibalization & 1,024-Design Fused Battery Curtailment-Recovery Engine — Hand-Emitted Apple Silicon ARM64+NEON Mach-O (`16,638 B`, zero compiler, zero libc/libm).**

`curtailment-silicon` compiles Python-authored 32-bit AArch64+NEON machine-code words directly into a standalone, inline-SHA-256-signed macOS ARM64 executable (`dist/curtailment_arm64`) that talks to the XNU kernel via raw `svc #0x80` traps. On **real official California ISO (CAISO) 5-minute production & curtailment records (2024–2025), CAISO OASIS SP15 Day-Ahead hourly LMPs, and U.S. EIA-930 2025 CISO telemetry**, it runs full-year curtailment accounting, signed negative-price economic valuation, a 64-scenario Hirth (2013) penetration sweep, and a **1,024-design battery capture sweep (`8,994,816` battery-hours)** in **3.35 ms** on Apple M5 — **2.12x faster than fair `-O3 -mcpu=native` NEON-C**, **11.83x faster than Scalar-C**, **11.98x faster than vectorized NumPy**, and **186x faster than an idiomatic Python dispatch loop**, with **Class A FP64 parity (`1.08e-14`)**.

---

## Key Headline Results (Apple M5, Real CAISO 2024 Full-Year Panel)

| Engine | Compute Median | Speedup vs Engine | Throughput | Binary Size | Max Rel Error vs Oracle |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Raw ARM64+NEON (`dist/curtailment_arm64`)** | **3.35 ms** | **1.00x (baseline)** | **2,685.4 M batt-hr/s** | **16,638 B** | **1.08e-14 (Class A)** |
| Matched NEON-C (`-O3 -mcpu=native`) | 7.10 ms | **2.12x slower** | 1,266.3 M batt-hr/s | 34,336 B | 1.72e-14 (Class A) |
| Matched Scalar-C (`-fno-tree-vectorize`) | 39.64 ms | **11.83x slower** | 226.9 M batt-hr/s | 34,336 B | 7.97e-15 (Class A) |
| Vectorized NumPy (`1,024`-wide per hour) | 40.13 ms | **11.98x slower** | 224.2 M batt-hr/s | — | 0.00e+00 (Oracle) |
| Pure Python Loop (per-design, 32-design extrap.) | 622.63 ms | **185.9x slower** | 14.4 M batt-hr/s | — | — |

<p align="center">
  <img src="assets/curtailment_benchmark.png" alt="curtailment-silicon Apple M5 benchmark and CAISO empirical dashboard" width="100%" />
</p>

---

## Why Raw ARM64+NEON Beats Fair `-O3 -mcpu=native` NEON-C by 2.12x

Both `dist/curtailment_arm64` and `baselines/c/curtailment_c_simd.c` run the **exact same algorithm, branches, security checks, and hardware timer boundaries** (zero algorithmic shortcuts withheld from C). The **2.12x** gain on CAISO 2024 (`2.20x` on Spring 2025) comes purely from hand-scheduled Apple Silicon microarchitecture:

1. **8-Design (`4 x .2d`) 4-Pipe Saturation with Zero Stack Spills:** Apple M4/M5 cores expose four 128-bit FP64 NEON execution pipes. Idiomatic NEON-C tiled at 4 designs (`2 x .2d`) utilizes only two FP64 pipes and struggles under register pressure across 24 live Q-vectors; pushing C to 8 designs causes heavy register-allocator spilling. Our raw kernel holds all 20 state/accumulator vectors (`soc[0..3]`, `rec[0..3]`, `dis[0..3]`, `peak_nl[0..3]`, `arb[0..3]`) plus `p_max[0..3]` and `zero` permanently in `v0..v24`, streaming the remaining tile constants cleanly from a 6-cache-line L1-hot stack frame via paired 256-bit `LDP Q` instructions (`v25..v31`).
2. **5-Cycle Algebraic SoC Recurrence (`fmin.2d` + `fsub.2d`):** Naive state-of-charge dispatch computes `avail = soc * eta_d -> dis = min(want, avail) -> soc = max(0, soc - dis / eta_d)` (11–13 cycles of loop-carried latency on `soc`). By factoring `draw_want = want * inv_eta_d` *off* the `soc` dependency chain and executing `draw_soc = min(draw_want, soc); soc -= draw_soc; dis = draw_soc * eta_d`, we cut the `soc` critical path to **5 cycles** (eliminating both `fmax(0)` and register-move `orr` copies) while preserving `< 1e-14` IEEE-754 parity.
3. **Fused AoS Hot-Stream Packing (`LDP D` Post-Index):** Part 1 packs the hot hourly time series into contiguous 24-byte (`c_eff, net_load, price`) and 40-byte (`s_pot, w_pot, load, net_load, price`) AoS records so the Part 2 and Part 3 inner loops read from a single sequential L1/L2 stream (`LDP d27, d25, [x0], #24` + `LDUR d26, [x0, #-8]`) rather than juggling 3–5 separate base pointers.
4. **4-Slot Power-of-2 Ring Buffer for 3-Hour Evening Ramps:** Part 2 evaluates 4 VRE scenarios (`2 x .2d`) simultaneously in registers using a 128-byte L1-resident ring buffer (`slot = t & 3`) for `R_clamp[t] - R_clamp[t-3]`, avoiding 6 register-shift copies per hour.

---

## Empirical Energy Economics Findings (Real CAISO 2024–2025 + EIA-930 Data)

### 1. CAISO Curtailment Accounting, Congestion Scope & Signed Valuation

All quantities below are computed directly by `dist/curtailment_arm64` on real official CAISO 5-minute `Production` & `Curtailments` records paired 1:1 with CAISO OASIS SP15 Day-Ahead hourly LMPs (`TH_SP15_GEN-APND`) and EIA-930 2025 `CISO` telemetry:

| Metric | CAISO 2024 Full Year (8,784h) | CAISO Spring 2025 Jan–May (3,624h) |
| :--- | ---: | ---: |
| Gross System Load | 225.00 TWh | 85.08 TWh |
| Dispatched Solar / Wind Generation | 50.88 TWh / 22.31 TWh | 21.95 TWh / 9.95 TWh |
| **Total Curtailed VRE (`C_sol + C_wnd`)** | **3.423 TWh (3,423,377 MWh)** | **2.742 TWh (2,741,671 MWh)** |
| Solar Curtailment / Rate (`ΣC_s / Σ(G_s+C_s)`) | 3.193 TWh (**5.90%**) | 2.521 TWh (**10.30%**) |
| Wind Curtailment / Rate (`ΣC_w / Σ(G_w+C_w)`) | 0.231 TWh (**1.02%**) | 0.220 TWh (**2.17%**) |
| Combined VRE Curtailment Rate | **4.47%** | **7.91%** |
| **Local Congestion vs System Oversupply** | **92.08% Local** (3.152 TWh) / **7.92% System** (0.271 TWh) | **79.89% Local** (2.190 TWh) / **20.11% System** (0.551 TWh) |
| SP15 Baseload Mean LMP (`P_base`) | $32.68 / MWh | $27.36 / MWh |
| **Solar Capture Price & Value Factor (`VF_sol`)** | **$12.18 / MWh (`VF = 0.373`)** | **$2.11 / MWh (`VF = 0.077`)** |
| Wind Capture Price & Value Factor (`VF_wnd`) | $31.67 / MWh (`VF = 0.969`) | $26.61 / MWh (`VF = 0.972`) |
| **Curtailment at Negative LMP (`P_t < 0`)** | **2.665 TWh (77.85%)**, `-$68.67M` avoided | **2.374 TWh (86.59%)**, `-$40.85M` avoided |
| **Curtailment at Non-Negative LMP (`P_t >= 0`)** | **0.758 TWh (22.15%)**, `+$15.43M` foregone | **0.368 TWh (13.41%)**, `+$6.11M` foregone |
| Net Signed Wholesale Valuation (`Σ P_t C_t`) | -$53.25M | -$34.74M |
| Negative-Price Hours / Curtailment Hours | 1,169 h / 4,170 h | 797 h / 2,062 h |
| Peak / Min Observed Net Load | 41,809 MW / -1,392 MW | 32,776 MW / -794 MW |
| **Max Observed 3-Hour Evening Ramp** | **20,178 MW / 3h** | **21,506 MW / 3h** |
| First-Order Merit-Order OLS (`β`, `R²`) | `$3.32 / MWh per GW` (`R² = 0.545`) | `$3.28 / MWh per GW` (`R² = 0.828`) |
| EIA-930 CISO Other (incl. Battery) Swing | — | `-7,437 MW` chg @ `-$1.34/MWh` → `+8,819 MW` dis @ `+$45.83/MWh` |

**Three key economic takeaways:**
- **Negative-price curtailment is economic dispatch, not a financial loss:** In 2024, **77.85%** of all curtailed MWh (`2.665 TWh`) occurred during negative SP15 Day-Ahead prices (`1,169` hours). Dispatching that energy into negative prices would have incurred `-$68.67M` in wholesale losses; true positive-price foregone wholesale revenue was `+$15.43M` (`22.15%` of volume, driven largely by local transmission pockets).
- **Local transmission dominates, but system oversupply is surging:** In 2024, **92.08%** of CAISO curtailment was tagged `Local` congestion vs `7.92%` `System`. In Spring 2025 (Jan–May), `System` oversupply jumped to **20.11%** (`551 GWh` in 5 months alone — already more than double all of 2024!), while the official CAISO monthly series (`data/caiso_curtailments_monthly.csv`) shows annual curtailment accelerating from **0.19 TWh (2015)** → **1.59 TWh (2020)** → **3.42 TWh (2024)** → **3.77 TWh (2025)** → **5.60 TWh through Nov 2026** (peaking at **1.46 TWh in April 2026** alone).
- **Extreme solar cannibalization vs battery arbitrage:** CAISO's 2024 solar value factor fell to **`0.373`** (`$12.18` vs `$32.68/MWh` baseload), and collapsed to **`0.077`** (`$2.11` vs `$27.36/MWh`) during Spring 2025, while wind held **`0.969–0.972`** because California wind peaks in evening/nighttime hours. Meanwhile, EIA-930 2025 CISO `Other Fuel Sources (Adjusted)` telemetry (where CAISO bundles utility-scale battery storage alongside ~1 GW baseload renewables) captured **`4.90 TWh`** of midday negative-price charging (`-$1.34/MWh` average — getting *paid* to charge) and **`4.25 TWh`** of evening peak discharge (`+$45.83/MWh` average, a **`$47.17/MWh`** spread).

---

### 2. Hirth (2013) VRE Penetration & Value-Factor Cannibalization Sweep (CAISO 2024)

Scaling 2024 potential solar & wind (`G_t + C_t`) symmetrically from `0.50x` to `3.00x` against 2024 hourly load (`min_net_load = 0 MW`):

| Fleet Scale (`α_s = α_w`) | VRE Potential | Delivered VRE | Structural Surplus Curtailment | Curtailment Rate | VRE Load Share | Zero-Curt Hours | Peak 3h Ramp | `VF` (Fixed LMP) | `VF` (Merit-Order Adj.) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.50x** | 38.31 TWh | 38.31 TWh | 0.000 TWh | 0.00% | 17.03% | 100.00% | 14,447 MW | 0.509 | **0.834** |
| **0.75x** | 57.46 TWh | 57.46 TWh | 0.003 TWh | 0.01% | 25.54% | 99.93% | 18,469 MW | 0.509 | **0.674** |
| **1.00x** | 76.62 TWh | 76.21 TWh | 0.410 TWh | 0.54% | 33.87% | 97.43% | 22,623 MW | 0.517 | **0.461** |
| **1.25x** | 95.77 TWh | 92.77 TWh | 3.007 TWh | 3.14% | 41.23% | 90.61% | 25,369 MW | 0.552 | **0.227** |
| **1.50x** | 114.93 TWh | 106.09 TWh | 8.835 TWh | 7.69% | 47.15% | 82.51% | 28,815 MW | 0.599 | **-0.011** |
| **2.00x** | 153.24 TWh | 123.87 TWh | 29.363 TWh | 19.16% | 55.05% | 68.84% | 33,578 MW | 0.682 | **-0.436** |
| **3.00x** | 229.86 TWh | 144.58 TWh | 85.279 TWh | 37.10% | 64.26% | 60.21% | 36,574 MW | 0.782 | **-1.559** |

Notice the two subtle physical mechanisms revealed by comparing `VF (Fixed)` vs `VF (Merit-Order Adj.)`:
- Under **fixed historical prices**, clipping midday surplus at `1.5x–3.0x` removes the lowest-priced midday solar hours first, mechanically pushing the remaining delivered energy's fixed-price average *up* (`0.517 -> 0.782`).
- Under **first-order merit-order price response** (`P_adj = clip(P_t + β(R_clamp - N_t), -$150, $1000)`), expanding VRE drives midday net load downward across the entire supply stack, collapsing the capture value factor monotonically from **`0.834` (0.5x)** → **`0.461` (1.0x)** → **`-0.011` (1.5x)** as peak 3-hour evening ramps surge past **33.6 GW/3h at 2.0x**!

---

### 3. 1,024-Design Battery Curtailment-Recovery Frontier (CAISO 2024)

Selected designs from the 4D grid (`8 P_max × 8 Duration × 4 RTE × 4 Discharge Thresholds`) at `RTE = 85%`, `θ_dis = P65 (20,579 MW)`, comparing **All Curtailment (`3.423 TWh`, upper bound)** vs **System-Only Curtailment (`0.271 TWh`, realistic bulk-grid bound)**:

| Power `P_max` | Duration | Energy `E_max` | Recovered (All) | Recovery % (All) | Marginal MWh / MWh Cap | Net Arb (All) | Recovered (Sys-Only) | Recovery % (Sys-Only) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 MW | 2h | 2 GWh | 0.516 TWh | 15.06% | **257.8 MWh/MWh** | $19.10M | 0.104 TWh | 38.43% |
| 1,000 MW | 4h | 4 GWh | 0.760 TWh | 22.19% | 189.9 MWh/MWh | $28.81M | 0.134 TWh | 49.44% |
| 3,000 MW | 4h | 12 GWh | 1.213 TWh | 35.43% | 101.1 MWh/MWh | $53.00M | 0.189 TWh | 69.80% |
| 6,000 MW | 4h | 24 GWh | 1.365 TWh | 39.88% | 56.9 MWh/MWh | $61.65M | 0.223 TWh | 82.11% |
| 12,000 MW | 4h | 48 GWh | 1.425 TWh | 41.64% | 29.7 MWh/MWh | $64.47M | 0.249 TWh | 91.71% |
| 12,000 MW | 8h | 96 GWh | 1.486 TWh | 43.40% | 15.5 MWh/MWh | $67.87M | **0.271 TWh** | **100.00%** |

**Two critical grid-engineering insights from the full 1,024-design sweep:**
1. **Spring discharge-threshold bottleneck:** Holding `12 GW / 48 GWh (RTE = 85%)` constant, relaxing the evening discharge threshold from `P85` (`24,047 MW`) → `P75` (`22,086 MW`) → `P65` (`20,579 MW`) → `P50` (`18,430 MW`) triples curtailment recovery from **`0.767 TWh` (22.4%)** → **`1.131 TWh` (33.0%)** → **`1.425 TWh` (41.6%)** → **`2.291 TWh` (66.9%, `$115.44M` arbitrage)**. In mild spring weather (March–May), evening net load stays below `20–24 GW` for multi-day stretches; a high discharge trigger leaves batteries full and unable to absorb the next day's solar surplus.
2. **Curtailment-only charging cannot shave summer heatwave peaks:** Across all 1,024 designs, peak net-load shaving on CAISO's `41,809 MW` annual peak is capped at **`353.0 MW`** — because California's peak demand happens during a hot late-summer heatwave when midday renewable curtailment is nearly zero. Batteries must charge from *non-curtailed* midday grid supply to deliver multi-GW summer capacity adequacy.

---

## Interleaved Hardware Benchmarks & Binary Receipts

Measured on **Apple M5 (`arm64`, macOS 27.3.1, Apple Clang 21.0.0)** via 15 interleaved rotating-order repetitions after 5 warm-ups (`scripts/benchmark.py`):

| Panel | Workload | Raw ARM64+NEON | NEON-C (`-O3 -mcpu=native`) | Scalar-C (`-fno-tree-vectorize`) | Vectorized NumPy | Python Loop | ARM64 vs NEON-C |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **CAISO 2024 Full Year** | `8,784h × (64 VRE + 1,024 Batt)` | **3.350 ms** (σ=0.009) | 7.103 ms (σ=0.008) | 39.639 ms (σ=0.077) | 40.128 ms | 622.63 ms | **2.12x** |
| **CAISO Spring 2025** | `3,624h × (64 VRE + 1,024 Batt)` | **1.366 ms** (σ=0.008) | 3.010 ms (σ=0.014) | 16.338 ms (σ=0.015) | 16.903 ms | 257.03 ms | **2.20x** |

*Live `CNTFRQ_EL0` note on Apple M5 / macOS 27:* Every binary reads its live hardware `CNTFRQ_EL0` and performs overflow-safe integer conversion (`(ticks/freq)*1e9 + ((ticks%freq)*1e9)/freq`). On Apple M5 / macOS 27, XNU exposes `CNTFRQ_EL0 = 24,000,000 Hz` for macOS 14.0 `LC_BUILD_VERSION` Mach-Os (`dist/curtailment_arm64`) and `1,000,000,000 Hz` (ARMv8.6 `FEAT_ECV`) for SDK-27 Clang builds (`build/curtailment_c*`). Subprocess wall-clock minus compute overhead matches across all three binaries (`1.73–1.82 ms`), confirming exact nanosecond calibration.

**Shipped & Baseline Binary SHA-256 Receipts (`data/benchmark_results.json`):**
- `dist/curtailment_arm64`: `16,638 B` (`7,648 B` `__text` = `1,912` instructions, **`223` NEON `.2d` ops**, `104 B` `__const`, `nm -u` empty, valid `codesign -vvv`), SHA-256 `9d0cc2acdfb85ca4311efba7617a05c8b456ca11737df5aa890fdb090690c026`
- `build/curtailment_c_simd`: `34,336 B`, SHA-256 `aec759e031b07e389a41c74cb89d0aa03d4041aac27f51a69a34614ad6f50bc9`
- `build/curtailment_c`: `34,336 B`, SHA-256 `7e58941f813c2f7ff7e3ed86ff0bba0d5c065563c7d4f19ddced216261ebeab9`

---

## Hardened Security, I/O & Protocol Guarantees

- **Private Anonymous Input Copy:** Input files are verified as regular files via `fstat64`, bounded (`<= 512 MiB`), and copied into private anonymous RAM (`MAP_PRIVATE | MAP_ANON`), eliminating mutable-mmap concurrent-writer TOCTOU hazards.
- **Zero-TOCTOU Output Aliasing Guard:** Outputs are opened with `O_WRONLY | O_CREAT` (**without `O_TRUNC`**), checked via `fstat64` `(st_dev, st_ino)` against the open input file (exiting `4` without touching input on direct or symlink aliasing), then truncated via `ftruncate(fd, 0)`, written in a partial-write loop, and closed with a checked `SYS_CLOSE` (`exit 5` on error).
- **Bidirectional IEEE-754 Finiteness Guards:** Both inputs (`exit 3`) and computed outputs (`exit 7`, before opening the output path!) are scanned for `NaN` and `±Inf` (`(bits & 0x7FF0000000000000) == 0x7FF0000000000000`).
- **Deterministic Exit Codes (`tests/test_parity.py`):** `0` OK, `1` bad argc, `2` input I/O/non-regular error, `3` malformed header/size/non-finite/domain violation, `4` output open error or input==output alias, `5` output truncate/write/close error, `6` anon mmap error, `7` non-finite computed output.

---

## Scope, Limitations & Where We Lose

1. **Historical Profile Scaling Without Network, Thermal, or Investment Feedback:** Part 2 scales historical 2024 CAISO solar & wind profiles proportionally (`α_s S_pot,t + α_w W_pot,t`) against fixed 2024 demand. It does not solve an AC/DC security-constrained optimal power flow (SCOPF), generator unit commitment (minimum up/down times, thermal must-run floors), inter-tie import/export elasticities, or long-run capacity expansion.
2. **First-Order Merit-Order Price Proxy vs Nodal LMP Formation:** `vf_merit_adj` applies a linear OLS net-load price slope (`β = $3.32/MWh/GW` in 2024, `R² = 0.545`) clipped to CAISO's `[-$150, $1000]` bid bounds. At extreme penetration (`2.0x–3.0x`), real markets exhibit nonlinear step changes (gas-to-zero-marginal-cost cliffs, PTC negative-bidding floors around `-$25` to `-$30/MWh`, and endogenous storage entry that lifts midday prices). Treat `vf_merit_adj` at `>= 2.0x` as a directional stress indicator, not a literal price forecast.
3. **Negative-Price Economic Curtailment vs True Financial Loss:** Curtailment at `P_t < 0` (`77.85%` of 2024 volume) is economically rational bid-in curtailment that avoids paying the grid to take power — NOT a wholesale market loss. Conversely, bilateral PPA or Production Tax Credit (PTC) opportunity costs are project-specific and outside wholesale SP15 hub LMP accounting.
4. **Local Congestion Accessibility Constraints on Battery Capture:** `92.08%` of CAISO 2024 curtailment (`3.152 TWh`) is tagged `Local` transmission congestion. A single aggregate copper-plate battery model cannot capture locational pocket curtailment unless storage is co-located behind the binding transmission constraint. We explicitly publish both the `All Curtailment` upper bound (`caiso_2024.bin`) and the `System-Only` (`271 GWh`) bulk-grid lower bound (`caiso_2024_sysonly.bin`) to bracket physical reality.
5. **Greedy Threshold Dispatch vs Optimal Dynamic Programming / Linear Programming:** Part 3 simulates a fast causal greedy rule (charge from curtailment up to `P_max` / `E_max`, discharge above net-load threshold `θ_dis`). A perfect-foresight LP/DP co-optimizing energy arbitrage, spinning reserves, and multi-day weather forecasts would recover more curtailment and avoid the spring `θ_dis` trapping effect — at orders-of-magnitude higher solve time per design.
6. **EIA-930 CISO Battery Telemetry Bundling & June 2025 CAISO Report Cutoff:** CAISO discontinued its 5-minute `Production and Curtailments Data` Excel workbook curtailment sheet on June 1, 2025; hence our 2025 hourly binary panel covers the 100% observed Jan–May 2025 spring surge (`3,624h`, zero synthetic fill), paired with CAISO's full monthly history through November 2026 (`data/caiso_curtailments_monthly.csv`). Additionally, while EIA-930 introduced a dedicated `Battery Storage (Adjusted)` column in 2025 (populated by ERCOT, MISO, AZPS, etc.), `CISO` continued reporting battery net generation bundled inside `Other Fuel Sources (Adjusted)`, which includes ~1 GW of baseload biomass/geothermal alongside the `-8.5 GW` to `+9.7 GW` battery swing.
7. **Where Raw ARM64 Loses:**
   - **Portability:** `dist/curtailment_arm64` runs strictly on macOS Apple Silicon (`arm64`). For Linux/x86-64/cloud servers, use the portable `#if defined(__aarch64__)`-guarded C baselines (`baselines/c/curtailment_c*.c`).
   - **Multi-Core Scaling & Complex Optimization:** Our kernel is single-threaded (`3.35 ms`). On `100,000+` battery designs or nodal LP/MIP co-optimization, a multi-threaded C/Rust/C++ engine with Rayon/OpenMP or a commercial MILP solver (HiGHS/Gurobi) beats a single-threaded raw Mach-O cleanly.
   - **Maintainability:** Hand-scheduled 32-register AArch64 assembly requires explicit instruction-level verification (`tests/test_binary_hygiene.py`) on every change; for rapidly iterating economic specifications, prototype in `baselines/python/oracle.py` or `baselines/c/curtailment_c_simd.c` first.

---

## Primary Data Sources & Reproducibility

All pinned datasets in `data/manifest.json` originate from official public CAISO and U.S. EIA releases:
1. **CAISO Production & Curtailments Data (5-min):** [2024](https://www.caiso.com/documents/production-and-curtailments-data-2024.xlsx) & [2025](https://www.caiso.com/documents/production-and-curtailments-data-2025.xlsx)
2. **CAISO Monthly Wind & Solar Curtailment History (2014–Nov 2026):** [`curtailments-monthly.csv`](https://www.caiso.com/content/charts/curtailments-monthly.csv)
3. **CAISO OASIS Day-Ahead Hourly LMPs (`PRC_LMP`, `TH_SP15_GEN-APND`):** [`oasis.caiso.com/oasisapi/SingleZip`](https://oasis.caiso.com/oasisapi/SingleZip)
4. **U.S. EIA Form EIA-930 Hourly Electric Grid Monitor (2025 `CISO`):** [`EIA930_BALANCE_2025_Jan_Jun.csv`](https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2025_Jan_Jun.csv) & [`Jul_Dec.csv`](https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2025_Jul_Dec.csv)

## Quickstart & Local Verification

```bash
# Run all 6 hardened local verification gates (read-only manifest verify,
# rebuild ARM64 + C baselines, disassembly/leak hygiene, Class A parity +
# deterministic exit codes, ruff lint, and benchmark/chart receipt checks):
bash scripts/verify.sh

# Run the standalone zero-libc ARM64 binary directly:
./dist/curtailment_arm64 data/caiso_2024.bin /tmp/caiso_2024_out.bin

# Re-run interleaved hardware benchmarks & regenerate charts:
python3 scripts/benchmark.py --native-reps 15 --warmup 5
python3 scripts/plot_benchmark.py

# Refresh raw primary-source downloads from CAISO/OASIS/EIA-930 (mutually exclusive with --verify):
python3 scripts/fetch_data.py --refresh
```

## License

MIT License — Md Deluair Hossen (`deluair@users.noreply.github.com`).
