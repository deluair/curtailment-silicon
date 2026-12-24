#!/usr/bin/env python3
"""Interleaved multi-rep benchmark & empirical CAISO curtailment receipt generator.

Writes `data/benchmark_results.json` directly from measured Apple Silicon hardware runs:
  - Interleaved rotating-order trials (after warm-up) across `dist/curtailment_arm64`,
    `build/curtailment_c_simd` (fair `-O3 -mcpu=native` NEON-C), and `build/curtailment_c`
    (Scalar-C `-O3 -fno-tree-vectorize -fno-slp-vectorize`).
  - Independent vectorized NumPy oracle AND idiomatic pure-Python per-design dispatch
    benchmarks on the exact same CAISO 2024 (`8,784h x 64 scen x 1,024 batteries`) and
    CAISO Spring 2025 (`3,624h x 64 scen x 1,024 batteries`) panels.
  - SHA-256 receipts for ALL 3 native binaries, live `CNTFRQ_EL0` recording per binary,
    Class A parity verification, and complete empirical CAISO curtailment, Hirth (2013)
    value-factor cannibalization, and 1,024-design battery capture tables.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.python.oracle import run_oracle  # noqa: E402
from silicon.protocol import CurtailmentInput, unpack_input, unpack_output  # noqa: E402

BIN_ARM = REPO_ROOT / "dist" / "curtailment_arm64"
BIN_SIMD = REPO_ROOT / "build" / "curtailment_c_simd"
BIN_SCALAR = REPO_ROOT / "build" / "curtailment_c"


def _cmd_out(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _max_block_rel_err(a: np.ndarray, b: np.ndarray) -> float:
    if b.ndim == 2:
        scale = np.maximum(np.max(np.abs(b), axis=0, keepdims=True), 1.0)
    else:
        scale = np.maximum(np.abs(b), 1.0)
    return float(np.max(np.abs(a - b) / scale))


def _max_elem_rel_err(a: np.ndarray, b: np.ndarray) -> float:
    scale = np.maximum(np.abs(b), 1e-12)
    return float(np.max(np.abs(a - b) / scale))


def _parity_class(err: float) -> str:
    if err < 1e-12:
        return "A"
    if err < 1e-9:
        return "B"
    if err < 1e-6:
        return "C"
    return "FAIL"


def _run_native_timed(binary: pathlib.Path, in_path: pathlib.Path, out_path: pathlib.Path) -> tuple[float, float, int]:
    t0 = time.perf_counter()
    subprocess.run([str(binary), str(in_path), str(out_path)], check=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    o = unpack_output(out_path.read_bytes())
    return o.elapsed_ns / 1e6, wall_ms, o.cntfrq_hz


def _bench_interleaved(in_path: pathlib.Path, native_reps: int, warmup: int) -> dict[str, dict[str, Any]]:
    engines = [
        ("arm64", BIN_ARM),
        ("neon_c", BIN_SIMD),
        ("scalar_c", BIN_SCALAR),
    ]
    compute_ms: dict[str, list[float]] = {k: [] for k, _ in engines}
    wall_ms: dict[str, list[float]] = {k: [] for k, _ in engines}
    freqs: dict[str, int] = {}

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        for _ in range(warmup):
            for k, b in engines:
                _run_native_timed(b, in_path, tdp / f"w_{k}.out")

        for rep in range(native_reps):
            order = engines[rep % len(engines) :] + engines[: rep % len(engines)]
            for k, b in order:
                c_ms, w_ms, freq = _run_native_timed(b, in_path, tdp / f"r_{k}.out")
                compute_ms[k].append(c_ms)
                wall_ms[k].append(w_ms)
                freqs[k] = freq

    summary: dict[str, dict[str, Any]] = {}
    for k, _ in engines:
        vals = compute_ms[k]
        wvals = wall_ms[k]
        summary[k] = {
            "median_ms": round(float(statistics.median(vals)), 4),
            "mean_ms": round(float(statistics.mean(vals)), 4),
            "stdev_ms": round(float(statistics.stdev(vals)) if len(vals) > 1 else 0.0, 4),
            "min_ms": round(float(min(vals)), 4),
            "max_ms": round(float(max(vals)), 4),
            "wall_median_ms": round(float(statistics.median(wvals)), 4),
            "overhead_median_ms": round(float(statistics.median([w - c for w, c in zip(wvals, vals)])), 4),
            "cntfrq_hz": int(freqs[k]),
            "reps": len(vals),
            "trials_ms": [round(v, 4) for v in vals],
        }
    return summary


def _bench_pure_python_dispatch(in_path: pathlib.Path, n_sample_designs: int = 32) -> dict[str, float]:
    """Measure standard Python per-design battery dispatch loop (extrapolated linearly from 32 designs)."""
    inp = unpack_input(in_path.read_bytes())
    c_eff = (inp.system_curt_mw + inp.curt_local_weight * inp.local_curt_mw).tolist()
    nl = (inp.load_mw - inp.solar_gen_mw - inp.wind_gen_mw).tolist()
    pr = inp.price_usd.tolist()
    n_batt = len(inp.p_max)
    k = min(n_sample_designs, n_batt)

    t0 = time.perf_counter()
    for j in range(k):
        pm = float(inp.p_max[j])
        em = float(inp.e_max[j])
        ec = float(inp.eta_c[j])
        iec = 1.0 / ec
        ed = float(inp.eta_d[j])
        ied = 1.0 / ed
        th = float(inp.theta_dis[j])
        soc = rec = tdis = arb = 0.0
        peak = -1e300
        for ct, nlv, pt in zip(c_eff, nl, pr):
            if ct > 0.0:
                hr = (em - soc) * iec
                ch = ct if ct < (pm if pm < hr else hr) else (pm if pm < hr else hr)
                soc = soc + ch * ec
                if soc > em:
                    soc = em
                rec += ch
                arb -= ch * pt
                if nlv > peak:
                    peak = nlv
            else:
                need = nlv - th
                if need < 0.0:
                    need = 0.0
                want = need if need < pm else pm
                avail = soc * ed
                dis = want if want < avail else avail
                soc = soc - dis * ied
                if soc < 0.0:
                    soc = 0.0
                tdis += dis
                arb += dis * pt
                nla = nlv - dis
                if nla > peak:
                    peak = nla
    sample_ms = (time.perf_counter() - t0) * 1000.0
    full_ms = sample_ms * (n_batt / k)
    return {
        "scope": "battery_dispatch_only_32_design_extrapolated",
        "sample_designs": k,
        "sample_ms": round(sample_ms, 2),
        "extrapolated_full_1024_ms": round(full_ms, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run curtailment-silicon interleaved benchmarks & emit JSON receipt.")
    ap.add_argument("--native-reps", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--numpy-reps", type=int, default=5)
    args = ap.parse_args()

    in_2024 = REPO_ROOT / "data" / "caiso_2024.bin"
    in_2024_sys = REPO_ROOT / "data" / "caiso_2024_sysonly.bin"
    in_2025 = REPO_ROOT / "data" / "caiso_2025_spring.bin"

    # 1. Binary receipts for ALL 3 native binaries
    otool_lines = _cmd_out(["otool", "-tvj", str(BIN_ARM)]).splitlines()
    instr_cnt = sum(1 for ln in otool_lines if ln.startswith("0000"))
    neon_cnt = sum(1 for ln in otool_lines if ".2d" in ln)
    otool_l = _cmd_out(["otool", "-l", str(BIN_ARM)])
    text_sz = const_sz = 0
    cur_sect = ""
    for ln in otool_l.splitlines():
        s = ln.strip()
        if s.startswith("sectname "):
            cur_sect = s.split()[1]
        elif s.startswith("size "):
            val = int(s.split()[1], 16)
            if cur_sect == "__text":
                text_sz = val
            elif cur_sect == "__const":
                const_sz = val

    binaries_meta = {
        "arm64": {
            "path": "dist/curtailment_arm64",
            "total_bytes": BIN_ARM.stat().st_size,
            "code_bytes": text_sz,
            "rodata_bytes": const_sz,
            "instruction_count": instr_cnt,
            "neon_2d_count": neon_cnt,
            "sha256": _sha256_file(BIN_ARM),
        },
        "neon_c": {
            "path": "build/curtailment_c_simd",
            "total_bytes": BIN_SIMD.stat().st_size,
            "sha256": _sha256_file(BIN_SIMD),
        },
        "scalar_c": {
            "path": "build/curtailment_c",
            "total_bytes": BIN_SCALAR.stat().st_size,
            "sha256": _sha256_file(BIN_SCALAR),
        },
    }

    # 2. Interleaved native benchmarks on CAISO 2024 (8,784h) & CAISO Spring 2025 (3,624h)
    print(f"Benchmarking CAISO 2024 full year ({args.native_reps} interleaved reps, {args.warmup} warmups) ...")
    bench_2024 = _bench_interleaved(in_2024, args.native_reps, args.warmup)
    print(f"Benchmarking CAISO Spring 2025 ({args.native_reps} interleaved reps, {args.warmup} warmups) ...")
    bench_2025 = _bench_interleaved(in_2025, args.native_reps, args.warmup)

    # 3. Vectorized NumPy oracle & Pure-Python per-design benchmarks
    inp_2024 = unpack_input(in_2024.read_bytes())
    inp_2025 = unpack_input(in_2025.read_bytes())

    np_2024_ms: list[float] = []
    ref_2024 = None
    for _ in range(args.numpy_reps):
        t0 = time.perf_counter()
        ref_2024 = run_oracle(inp_2024)
        np_2024_ms.append((time.perf_counter() - t0) * 1000.0)
    assert ref_2024 is not None

    np_2025_ms: list[float] = []
    ref_2025 = None
    for _ in range(args.numpy_reps):
        t0 = time.perf_counter()
        ref_2025 = run_oracle(inp_2025)
        np_2025_ms.append((time.perf_counter() - t0) * 1000.0)
    assert ref_2025 is not None

    py_2024 = _bench_pure_python_dispatch(in_2024, n_sample_designs=32)
    py_2025 = _bench_pure_python_dispatch(in_2025, n_sample_designs=32)

    # 4. Run shipped binaries once to extract exact empirical outputs & verify Class A parity
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        out_2024_arm = tdp / "arm_2024.out"
        out_2024_simd = tdp / "simd_2024.out"
        out_2024_scal = tdp / "scal_2024.out"
        out_2024_sys = tdp / "arm_2024_sys.out"
        out_2025_arm = tdp / "arm_2025.out"

        subprocess.run([str(BIN_ARM), str(in_2024), str(out_2024_arm)], check=True)
        subprocess.run([str(BIN_SIMD), str(in_2024), str(out_2024_simd)], check=True)
        subprocess.run([str(BIN_SCALAR), str(in_2024), str(out_2024_scal)], check=True)
        subprocess.run([str(BIN_ARM), str(in_2024_sys), str(out_2024_sys)], check=True)
        subprocess.run([str(BIN_ARM), str(in_2025), str(out_2025_arm)], check=True)

        o24 = unpack_output(out_2024_arm.read_bytes())
        o24_simd = unpack_output(out_2024_simd.read_bytes())
        o24_scal = unpack_output(out_2024_scal.read_bytes())
        o24_sys = unpack_output(out_2024_sys.read_bytes())
        o25 = unpack_output(out_2025_arm.read_bytes())

    def _pair_err(x: Any, y: Any) -> float:
        return max(
            _max_block_rel_err(x.summary_vec, y.summary_vec),
            _max_block_rel_err(x.diurnal, y.diurnal),
            _max_block_rel_err(x.seasonal, y.seasonal),
            _max_block_rel_err(x.scenarios, y.scenarios),
            _max_block_rel_err(x.batteries, y.batteries),
        )

    def _pair_elem_err(x: Any, y: Any) -> float:
        return max(
            _max_elem_rel_err(x.summary_vec, y.summary_vec),
            _max_elem_rel_err(x.diurnal, y.diurnal),
            _max_elem_rel_err(x.seasonal, y.seasonal),
            _max_elem_rel_err(x.scenarios, y.scenarios),
            _max_elem_rel_err(x.batteries, y.batteries),
        )

    err_24_oracle = _pair_err(o24, ref_2024)
    err_24_oracle_elem = _pair_elem_err(o24, ref_2024)
    err_25_oracle = _pair_err(o25, ref_2025)
    err_25_oracle_elem = _pair_elem_err(o25, ref_2025)
    err_24_simd_oracle = _pair_err(o24_simd, ref_2024)
    err_24_simd_oracle_elem = _pair_elem_err(o24_simd, ref_2024)
    err_24_scal_oracle = _pair_err(o24_scal, ref_2024)
    err_24_scal_oracle_elem = _pair_elem_err(o24_scal, ref_2024)
    err_24_simd = _pair_err(o24, o24_simd)
    err_24_simd_elem = _pair_elem_err(o24, o24_simd)
    err_24_scal = _pair_err(o24, o24_scal)
    err_24_scal_elem = _pair_elem_err(o24, o24_scal)

    # 4b. Matched seasonal control: Jan-May 2024 (months 0..4, 3,648 hours in leap year 2024)
    m24_jm = inp_2024.month_idx < 5
    inp_2024_jm = CurtailmentInput(
        year=2024,
        has_battery_obs=inp_2024.has_battery_obs,
        price_floor=inp_2024.price_floor,
        price_cap=inp_2024.price_cap,
        min_net_load_mw=inp_2024.min_net_load_mw,
        curt_local_weight=inp_2024.curt_local_weight,
        load_mw=inp_2024.load_mw[m24_jm],
        solar_gen_mw=inp_2024.solar_gen_mw[m24_jm],
        wind_gen_mw=inp_2024.wind_gen_mw[m24_jm],
        solar_curt_mw=inp_2024.solar_curt_mw[m24_jm],
        wind_curt_mw=inp_2024.wind_curt_mw[m24_jm],
        local_curt_mw=inp_2024.local_curt_mw[m24_jm],
        system_curt_mw=inp_2024.system_curt_mw[m24_jm],
        price_usd=inp_2024.price_usd[m24_jm],
        battery_obs_mw=inp_2024.battery_obs_mw[m24_jm],
        hour_of_day=inp_2024.hour_of_day[m24_jm],
        month_idx=inp_2024.month_idx[m24_jm],
        alpha_solar=inp_2024.alpha_solar[:1],
        alpha_wind=inp_2024.alpha_wind[:1],
        p_max=inp_2024.p_max[:1],
        e_max=inp_2024.e_max[:1],
        eta_c=inp_2024.eta_c[:1],
        eta_d=inp_2024.eta_d[:1],
        theta_dis=inp_2024.theta_dis[:1],
    )
    ref_2024_jm = run_oracle(inp_2024_jm)

    # 4c. UTC-aligned EIA-930 CISO Jan-May 2025 battery/Other telemetry & correlation receipts
    c25_rows = list(csv.DictReader((REPO_ROOT / "data" / "caiso_2025_spring_hourly.csv").open(encoding="utf-8")))
    eia_rows = {
        (r["date"], int(r["hour_ending"])): r
        for r in csv.DictReader((REPO_ROOT / "data" / "caiso_2025_eia930_hourly.csv").open(encoding="utf-8"))
    }
    b_obs_25 = np.array([float(r["battery_obs_mw"]) for r in c25_rows], dtype=np.float64)
    p_25 = np.array([float(r["price_usd"]) for r in c25_rows], dtype=np.float64)
    chg_25 = np.maximum(-b_obs_25, 0.0)
    dis_25 = np.maximum(b_obs_25, 0.0)
    tot_chg_25 = float(np.sum(chg_25))
    tot_dis_25 = float(np.sum(dis_25))
    neg_chg_25 = float(np.sum(chg_25[p_25 < 0.0]))
    w_chg_p = float(np.sum(chg_25 * p_25) / tot_chg_25) if tot_chg_25 > 0 else 0.0
    w_dis_p = float(np.sum(dis_25 * p_25) / tot_dis_25) if tot_dis_25 > 0 else 0.0
    pk_chg_i = int(np.argmax(chg_25))
    pk_dis_i = int(np.argmax(dis_25))

    # Correlations between CAISO OASIS and UTC-aligned EIA-930 (matched observed hours)
    matched_idx = [i for i, r in enumerate(c25_rows) if (r["date"], int(r["hour_ending"])) in eia_rows]
    eia_sol = np.array([float(eia_rows[(c25_rows[i]["date"], int(c25_rows[i]["hour_ending"]))]["solar_mw"]) for i in matched_idx], dtype=np.float64)
    eia_ld = np.array([float(eia_rows[(c25_rows[i]["date"], int(c25_rows[i]["hour_ending"]))]["demand_mw"]) for i in matched_idx], dtype=np.float64)
    caiso_sol = np.array([float(c25_rows[i]["solar_gen_mw"]) for i in matched_idx], dtype=np.float64)
    caiso_ld = np.array([float(c25_rows[i]["load_mw"]) for i in matched_idx], dtype=np.float64)
    win_mask = np.array([int(c25_rows[i]["month_idx"]) < 2 for i in matched_idx], dtype=bool)
    dst_mask = np.array([int(c25_rows[i]["month_idx"]) >= 2 for i in matched_idx], dtype=bool)

    def _ts_label(row: dict[str, str]) -> str:
        return f"{row['date']} HE{int(row['hour_ending']):02d}"

    eia_battery_details = {
        "total_charge_twh": round(tot_chg_25 / 1e6, 4),
        "neg_price_charge_twh": round(neg_chg_25 / 1e6, 4),
        "neg_price_charge_share_pct": round(100.0 * neg_chg_25 / tot_chg_25, 2),
        "weighted_charge_lmp_usd": round(w_chg_p, 2),
        "total_discharge_twh": round(tot_dis_25 / 1e6, 4),
        "weighted_discharge_lmp_usd": round(w_dis_p, 2),
        "arbitrage_spread_usd": round(w_dis_p - w_chg_p, 2),
        "peak_charge_mw": round(float(chg_25[pk_chg_i]), 1),
        "peak_charge_timestamp_pt": _ts_label(c25_rows[pk_chg_i]),
        "peak_charge_lmp_usd": round(float(p_25[pk_chg_i]), 2),
        "peak_discharge_mw": round(float(dis_25[pk_dis_i]), 1),
        "peak_discharge_timestamp_pt": _ts_label(c25_rows[pk_dis_i]),
        "peak_discharge_lmp_usd": round(float(p_25[pk_dis_i]), 2),
        "winter_solar_corr_jan_feb": round(float(np.corrcoef(caiso_sol[win_mask], eia_sol[win_mask])[0, 1]), 6),
        "dst_solar_corr_mar_may": round(float(np.corrcoef(caiso_sol[dst_mask], eia_sol[dst_mask])[0, 1]), 6),
        "full_solar_corr": round(float(np.corrcoef(caiso_sol, eia_sol)[0, 1]), 6),
        "full_load_corr": round(float(np.corrcoef(caiso_ld, eia_ld)[0, 1]), 6),
        "interpolated_dst_hours": {"2024": ["2024-03-10 HE03"], "2025": ["2025-03-09 HE03"]},
    }

    # 4d. Battery dispatch-rule diagnostics on CAISO 2024 (no-discharge-during-curtailment rule & 353 MW ceiling)
    c24_rows = list(csv.DictReader((REPO_ROOT / "data" / "caiso_2024_hourly.csv").open(encoding="utf-8")))
    nl_24 = inp_2024.load_mw - inp_2024.solar_gen_mw - inp_2024.wind_gen_mw
    ceff_24 = inp_2024.system_curt_mw + inp_2024.curt_local_weight * inp_2024.local_curt_mw
    p65_24 = float(np.quantile(nl_24, 0.65))
    pk_hr_idx = int(np.argmax(nl_24))
    prev_hr_idx = pk_hr_idx - 1
    # Trace exact 12 GW / 48 GWh / RTE 85% / P65 battery discharge at peak hour
    design_rows_pre = list(csv.DictReader((REPO_ROOT / "data" / "battery_design_grid.csv").open(encoding="utf-8")))
    idx_12gw_4h = next(
        i for i, d in enumerate(design_rows_pre)
        if abs(float(d["p_max_mw"]) - 12000.0) < 1e-6
        and abs(float(d["duration_h"]) - 4.0) < 1e-6
        and abs(float(d["rte"]) - 0.85) < 1e-6
        and abs(float(d["theta_quantile"]) - 0.65) < 1e-6
    )
    soc_tr = 0.0
    pm_tr = float(inp_2024.p_max[idx_12gw_4h])
    em_tr = float(inp_2024.e_max[idx_12gw_4h])
    ec_tr = float(inp_2024.eta_c[idx_12gw_4h])
    ed_tr = float(inp_2024.eta_d[idx_12gw_4h])
    th_tr = float(inp_2024.theta_dis[idx_12gw_4h])
    he20_dis_mw = 0.0
    for t_i in range(len(nl_24)):
        ct = float(ceff_24[t_i])
        nlv = float(nl_24[t_i])
        if ct > 0.0:
            soc_next = min(em_tr, soc_tr + min(ct, pm_tr) * ec_tr)
            soc_tr = soc_next
        else:
            want = min(pm_tr, max(nlv - th_tr, 0.0))
            draw_soc = min(want / ed_tr, soc_tr)
            soc_tr -= draw_soc
            dis = draw_soc * ed_tr
            if t_i == pk_hr_idx:
                he20_dis_mw = dis

    # Incremental marginal recovery for 1 GW 2h -> 4h (RTE=0.85, P65, All Curtailment)
    idx_1gw_2h = next(
        i for i, d in enumerate(design_rows_pre)
        if abs(float(d["p_max_mw"]) - 1000.0) < 1e-6
        and abs(float(d["duration_h"]) - 2.0) < 1e-6
        and abs(float(d["rte"]) - 0.85) < 1e-6
        and abs(float(d["theta_quantile"]) - 0.65) < 1e-6
    )
    idx_1gw_4h = next(
        i for i, d in enumerate(design_rows_pre)
        if abs(float(d["p_max_mw"]) - 1000.0) < 1e-6
        and abs(float(d["duration_h"]) - 4.0) < 1e-6
        and abs(float(d["rte"]) - 0.85) < 1e-6
        and abs(float(d["theta_quantile"]) - 0.65) < 1e-6
    )
    inc_marg_1gw_2h_4h = float((o24.batteries[idx_1gw_4h][0] - o24.batteries[idx_1gw_2h][0]) / 2000.0)

    battery_dispatch_diag = {
        "total_hours": int(len(nl_24)),
        "curtailment_hours_no_discharge": int(np.sum(ceff_24 > 0.0)),
        "curtailment_hours_above_p65": int(np.sum((ceff_24 > 0.0) & (nl_24 > p65_24))),
        "peak_net_load_timestamp_pt": _ts_label(c24_rows[pk_hr_idx]),
        "peak_net_load_mw": round(float(nl_24[pk_hr_idx]), 2),
        "binding_prev_hour_timestamp_pt": _ts_label(c24_rows[prev_hr_idx]),
        "binding_prev_hour_net_load_mw": round(float(nl_24[prev_hr_idx]), 2),
        "binding_prev_hour_curt_mwh": round(float(ceff_24[prev_hr_idx]), 2),
        "peak_shaving_ceiling_mw": round(float(nl_24[pk_hr_idx] - nl_24[prev_hr_idx]), 2),
        "design_12gw_4h_p65_peak_hour_discharge_mw": round(he20_dis_mw, 1),
        "incremental_marginal_1gw_2h_to_4h_mwh_per_mwh": round(inc_marg_1gw_2h_4h, 2),
    }

    # 5. Extract empirical tables (monthly trend 2023-2026, 2024 diurnal, 2024 seasonal, Hirth sweep, Battery Pareto)
    monthly_annual: dict[str, dict[str, Any]] = {}
    with (REPO_ROOT / "data" / "caiso_curtailments_monthly.csv").open(encoding="utf-8") as f:
        rdr = csv.reader(f)
        next(rdr)
        for row in rdr:
            if len(row) >= 2 and row[0].strip():
                yr = row[0].strip().split("/")[-1]
                val = float(row[1].strip())
                rec = monthly_annual.setdefault(yr, {"months": 0, "total_mwh": 0.0, "peak_month_mwh": 0.0})
                rec["months"] += 1
                rec["total_mwh"] += val
                rec["peak_month_mwh"] = max(rec["peak_month_mwh"], val)
    for yr, rec in monthly_annual.items():
        rec["total_mwh"] = round(rec["total_mwh"], 1)
        rec["peak_month_mwh"] = round(rec["peak_month_mwh"], 1)

    # Key Hirth diagonal scenarios (alpha_solar == alpha_wind == 0.50..3.00)
    hirth_diag = []
    for k in range(len(inp_2024.alpha_solar)):
        a_s = float(inp_2024.alpha_solar[k])
        a_w = float(inp_2024.alpha_wind[k])
        if abs(a_s - a_w) < 1e-9:
            r = o24.scenarios[k]
            hirth_diag.append(
                {
                    "scale": a_s,
                    "vre_potential_twh": round(float(r[0]) / 1e6, 3),
                    "vre_delivered_twh": round(float(r[1]) / 1e6, 3),
                    "surplus_curt_twh": round(float(r[2]) / 1e6, 3),
                    "curt_rate_pct": round(float(r[3]) * 100.0, 2),
                    "vre_penetration_pct": round(float(r[4]) * 100.0, 2),
                    "zero_curt_hour_pct": round(float(r[5]) * 100.0, 2),
                    "max_ramp_3h_mw": round(float(r[6]), 1),
                    "capture_price_fixed_usd": round(float(r[7]), 2),
                    "vf_fixed": round(float(r[8]), 4),
                    "vf_merit_adj": round(float(r[9]), 4),
                }
            )

    # Pure solar sweep (alpha_wind == 1.0)
    hirth_solar_only = []
    for k in range(len(inp_2024.alpha_solar)):
        if abs(float(inp_2024.alpha_wind[k]) - 1.0) < 1e-9:
            r = o24.scenarios[k]
            hirth_solar_only.append(
                {
                    "alpha_solar": float(inp_2024.alpha_solar[k]),
                    "surplus_curt_twh": round(float(r[2]) / 1e6, 3),
                    "curt_rate_pct": round(float(r[3]) * 100.0, 2),
                    "vre_penetration_pct": round(float(r[4]) * 100.0, 2),
                    "max_ramp_3h_mw": round(float(r[6]), 1),
                    "vf_fixed": round(float(r[8]), 4),
                    "vf_merit_adj": round(float(r[9]), 4),
                }
            )

    # Selected canonical battery designs (RTE=0.85, theta=P65, durations 2h/4h/8h across P_max)
    design_rows = list(csv.DictReader((REPO_ROOT / "data" / "battery_design_grid.csv").open(encoding="utf-8")))
    batt_highlights = []
    for idx, d in enumerate(design_rows):
        rte = float(d["rte"])
        q = float(d["theta_quantile"])
        dur = float(d["duration_h"])
        pmax = float(d["p_max_mw"])
        if abs(rte - 0.85) < 1e-6 and abs(q - 0.65) < 1e-6 and dur in (2.0, 4.0, 8.0) and pmax in (1000.0, 3000.0, 6000.0, 12000.0):
            b_all = o24.batteries[idx]
            b_sys = o24_sys.batteries[idx]
            batt_highlights.append(
                {
                    "design_id": idx,
                    "p_max_mw": pmax,
                    "duration_h": dur,
                    "e_max_mwh": pmax * dur,
                    "rte": rte,
                    "theta_mw": float(d["theta_dis_mw"]),
                    "recovered_twh_all": round(float(b_all[0]) / 1e6, 4),
                    "recovery_pct_all": round(float(b_all[2]) * 100.0, 2),
                    "avg_recovered_mwh_per_mwh_all": round(float(b_all[3]), 2),
                    "peak_shaving_mw_all": round(float(b_all[6]), 1),
                    "net_arb_musd_all": round(float(b_all[7]) / 1e6, 2),
                    "recovered_twh_sysonly": round(float(b_sys[0]) / 1e6, 4),
                    "recovery_pct_sysonly": round(float(b_sys[2]) * 100.0, 2),
                }
            )

    # Compute speedups cleanly
    arm24 = bench_2024["arm64"]["median_ms"]
    simd24 = bench_2024["neon_c"]["median_ms"]
    scal24 = bench_2024["scalar_c"]["median_ms"]
    np24_med = float(statistics.median(np_2024_ms))
    py24_full = py_2024["extrapolated_full_1024_ms"]

    arm25 = bench_2025["arm64"]["median_ms"]
    simd25 = bench_2025["neon_c"]["median_ms"]
    scal25 = bench_2025["scalar_c"]["median_ms"]
    np25_med = float(statistics.median(np_2025_ms))
    py25_full = py_2025["extrapolated_full_1024_ms"]

    cpu_brand = _cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"])
    clang_ver = _cmd_out(["clang", "--version"]).splitlines()[0]

    payload = {
        "schema_version": 1,
        "hardware": {
            "cpu": cpu_brand,
            "arch": platform.machine(),
            "os": f"macOS {platform.mac_ver()[0]}",
            "compiler": clang_ver,
            "cntfrq_hz": bench_2024["arm64"]["cntfrq_hz"],
        },
        "binaries": binaries_meta,
        "parity": {
            "caiso_2024_vs_oracle_max_rel_err": err_24_oracle,
            "caiso_2024_vs_oracle_max_elem_rel_err": err_24_oracle_elem,
            "caiso_2024_vs_oracle_class": _parity_class(err_24_oracle),
            "caiso_2025_vs_oracle_max_rel_err": err_25_oracle,
            "caiso_2025_vs_oracle_max_elem_rel_err": err_25_oracle_elem,
            "caiso_2025_vs_oracle_class": _parity_class(err_25_oracle),
            "neon_c_vs_oracle_max_rel_err": err_24_simd_oracle,
            "neon_c_vs_oracle_max_elem_rel_err": err_24_simd_oracle_elem,
            "neon_c_vs_oracle_class": _parity_class(err_24_simd_oracle),
            "scalar_c_vs_oracle_max_rel_err": err_24_scal_oracle,
            "scalar_c_vs_oracle_max_elem_rel_err": err_24_scal_oracle_elem,
            "scalar_c_vs_oracle_class": _parity_class(err_24_scal_oracle),
            "arm64_vs_neon_c_max_rel_err": err_24_simd,
            "arm64_vs_neon_c_max_elem_rel_err": err_24_simd_elem,
            "arm64_vs_neon_c_class": _parity_class(err_24_simd),
            "arm64_vs_scalar_c_max_rel_err": err_24_scal,
            "arm64_vs_scalar_c_max_elem_rel_err": err_24_scal_elem,
            "arm64_vs_scalar_c_class": _parity_class(err_24_scal),
        },
        "benchmarks": {
            "caiso_2024_full_year": {
                "workload": {"n_hours": 8784, "n_scen": 64, "n_batt": 1024, "battery_hours": 8784 * 1024},
                "native": bench_2024,
                "numpy_vectorized": {
                    "median_ms": round(np24_med, 3),
                    "reps": len(np_2024_ms),
                    "trials_ms": [round(v, 3) for v in np_2024_ms],
                },
                "python_per_design": py_2024,
                "speedups": {
                    "arm64_vs_neon_c": round(simd24 / arm24, 2),
                    "arm64_vs_scalar_c": round(scal24 / arm24, 2),
                    "arm64_vs_numpy": round(np24_med / arm24, 2),
                    "arm64_vs_python_loop": round(py24_full / arm24, 1),
                },
                "throughput_m_battery_hours_per_sec": {
                    "arm64": round((8784 * 1024 / 1e6) / (arm24 / 1000.0), 1),
                    "neon_c": round((8784 * 1024 / 1e6) / (simd24 / 1000.0), 1),
                    "scalar_c": round((8784 * 1024 / 1e6) / (scal24 / 1000.0), 1),
                },
            },
            "caiso_2025_spring": {
                "workload": {"n_hours": 3624, "n_scen": 64, "n_batt": 1024, "battery_hours": 3624 * 1024},
                "native": bench_2025,
                "numpy_vectorized": {
                    "median_ms": round(np25_med, 3),
                    "reps": len(np_2025_ms),
                    "trials_ms": [round(v, 3) for v in np_2025_ms],
                },
                "python_per_design": py_2025,
                "speedups": {
                    "arm64_vs_neon_c": round(simd25 / arm25, 2),
                    "arm64_vs_scalar_c": round(scal25 / arm25, 2),
                    "arm64_vs_numpy": round(np25_med / arm25, 2),
                    "arm64_vs_python_loop": round(py25_full / arm25, 1),
                },
            },
        },
        "empirical": {
            "caiso_2024_summary": {k: round(v, 6) for k, v in o24.summary.items()},
            "caiso_2024_jan_may_summary": {
                "n_hours": int(np.sum(m24_jm)),
                **{k: round(v, 6) for k, v in ref_2024_jm.summary.items()},
            },
            "caiso_2025_spring_summary": {k: round(v, 6) for k, v in o25.summary.items()},
            "caiso_2025_eia_battery_details": eia_battery_details,
            "battery_dispatch_diagnostics_2024": battery_dispatch_diag,
            "caiso_2024_diurnal": [[round(float(x), 4) for x in row] for row in o24.diurnal],
            "caiso_2024_seasonal": [[round(float(x), 4) for x in row] for row in o24.seasonal],
            "caiso_annual_curtailment_history": {
                yr: monthly_annual[yr] for yr in sorted(monthly_annual.keys()) if int(yr) >= 2015
            },
            "hirth_diagonal_sweep_2024": hirth_diag,
            "hirth_solar_only_sweep_2024": hirth_solar_only,
            "battery_highlights_2024": batt_highlights,
        },
    }

    out_json = REPO_ROOT / "data" / "benchmark_results.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {out_json} | CAISO 2024: ARM64={arm24:.3f} ms vs NEON-C={simd24:.3f} ms ({simd24/arm24:.2f}x), "
        f"Scalar-C={scal24:.3f} ms ({scal24/arm24:.2f}x), NumPy={np24_med:.2f} ms ({np24_med/arm24:.1f}x), "
        f"Python={py24_full:.0f} ms ({py24_full/arm24:.0f}x) | Parity={_parity_class(err_24_oracle)} ({err_24_oracle:.2e})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
