"""Canonical CURT0001 / CRTO0001 binary protocol for curtailment-silicon.

Shared across the raw ARM64+NEON kernel (`dist/curtailment_arm64`), matched
NEON-C (`baselines/c/curtailment_c_simd.c`), Scalar-C (`baselines/c/curtailment_c.c`),
data pipeline (`scripts/fetch_data.py`), NumPy oracle (`baselines/python/oracle.py`),
and test/benchmark suites.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

INPUT_MAGIC = b"CURT0001"
OUTPUT_MAGIC = b"CRTO0001"
PROTOCOL_VERSION = 1

INPUT_HDR_BYTES = 128
OUTPUT_HDR_BYTES = 1024

MIN_HOURS = 24
MAX_HOURS = 200_000
MAX_SCEN = 512
MAX_BATT = 8_192

N_SUMMARY_DOUBLES = 40
DIURNAL_HOURS = 24
DIURNAL_COLS = 8
SEASONAL_MONTHS = 12
SEASONAL_COLS = 8
SCEN_COLS = 10
BATT_COLS = 8

# Deterministic exit codes (enforced identically across ARM64, NEON-C, Scalar-C)
EXIT_OK = 0
EXIT_BAD_ARGC = 1
EXIT_IO_ERROR = 2
EXIT_BAD_INPUT = 3
EXIT_OUTPUT_OPEN_OR_ALIAS = 4
EXIT_OUTPUT_WRITE = 5
EXIT_MMAP_FAIL = 6
EXIT_NONFINITE_OUTPUT = 7

SUMMARY_FIELDS: tuple[str, ...] = (
    "total_load_mwh",
    "total_solar_gen_mwh",
    "total_wind_gen_mwh",
    "total_solar_curt_mwh",
    "total_wind_curt_mwh",
    "total_curt_mwh",
    "total_local_curt_mwh",
    "total_system_curt_mwh",
    "solar_curt_rate",
    "wind_curt_rate",
    "total_curt_rate",
    "local_curt_share",
    "system_curt_share",
    "baseload_price_usd",
    "solar_capture_price_usd",
    "wind_capture_price_usd",
    "solar_value_factor",
    "wind_value_factor",
    "curt_val_net_usd",
    "curt_val_pos_usd",
    "curt_val_neg_usd",
    "curt_mwh_at_neg_price",
    "curt_mwh_at_pos_price",
    "neg_price_hours",
    "curt_hours",
    "obs_peak_net_load_mw",
    "obs_min_net_load_mw",
    "obs_max_ramp_3h_mw",
    "ols_price_slope_usd_per_mw",
    "ols_price_r2",
    "batt_obs_charge_mwh",
    "batt_obs_discharge_mwh",
    "batt_obs_charge_price_usd",
    "batt_obs_discharge_price_usd",
    "batt_obs_peak_discharge_mw",
    "batt_obs_peak_charge_mw",
    "total_eff_curt_mwh",
    "reserved_37",
    "reserved_38",
    "reserved_39",
)
assert len(SUMMARY_FIELDS) == N_SUMMARY_DOUBLES

DIURNAL_COL_NAMES: tuple[str, ...] = (
    "solar_gen_mwh",
    "wind_gen_mwh",
    "solar_curt_mwh",
    "wind_curt_mwh",
    "mean_net_load_mw",
    "mean_price_usd",
    "mean_batt_obs_mw",
    "hour_count",
)

SEASONAL_COL_NAMES: tuple[str, ...] = (
    "solar_gen_mwh",
    "wind_gen_mwh",
    "solar_curt_mwh",
    "wind_curt_mwh",
    "local_curt_mwh",
    "system_curt_mwh",
    "curt_val_net_usd",
    "curt_neg_mwh",
)

SCEN_COL_NAMES: tuple[str, ...] = (
    "vre_potential_mwh",
    "vre_delivered_mwh",
    "surplus_curt_mwh",
    "curt_rate",
    "vre_penetration_share",
    "zero_curt_hour_share",
    "max_ramp_3h_mw",
    "capture_price_fixed_usd",
    "vf_fixed",
    "vf_merit_adj",
)

BATT_COL_NAMES: tuple[str, ...] = (
    "recovered_mwh",
    "remaining_curt_mwh",
    "recovery_rate",
    "avg_recovered_mwh_per_mwh_cap",
    "total_discharged_mwh",
    "peak_net_load_after_mw",
    "peak_shaving_mw",
    "net_arbitrage_usd",
)


def expected_input_bytes(n_hours: int, n_scen: int, n_batt: int) -> int:
    # 9 f64 arrays of length n_hours + 2 u32 arrays of length n_hours (aligned to 8 bytes via 2*n_hours*4)
    # + 2 f64 arrays of length n_scen + 5 f64 arrays of length n_batt
    return INPUT_HDR_BYTES + (9 * 8 + 2 * 4) * n_hours + (2 * 8) * n_scen + (5 * 8) * n_batt


def expected_output_bytes(n_scen: int, n_batt: int) -> int:
    return (
        OUTPUT_HDR_BYTES
        + DIURNAL_HOURS * DIURNAL_COLS * 8
        + SEASONAL_MONTHS * SEASONAL_COLS * 8
        + n_scen * SCEN_COLS * 8
        + n_batt * BATT_COLS * 8
    )


@dataclass
class CurtailmentInput:
    year: int
    has_battery_obs: int
    price_floor: float
    price_cap: float
    min_net_load_mw: float
    curt_local_weight: float
    load_mw: np.ndarray
    solar_gen_mw: np.ndarray
    wind_gen_mw: np.ndarray
    solar_curt_mw: np.ndarray
    wind_curt_mw: np.ndarray
    local_curt_mw: np.ndarray
    system_curt_mw: np.ndarray
    price_usd: np.ndarray
    battery_obs_mw: np.ndarray
    hour_of_day: np.ndarray
    month_idx: np.ndarray
    alpha_solar: np.ndarray
    alpha_wind: np.ndarray
    p_max: np.ndarray
    e_max: np.ndarray
    eta_c: np.ndarray
    eta_d: np.ndarray
    theta_dis: np.ndarray


@dataclass
class CurtailmentOutput:
    n_hours: int
    n_scen: int
    n_batt: int
    elapsed_ns: int
    cntfrq_hz: int
    elapsed_ticks: int
    summary: dict[str, float]
    summary_vec: np.ndarray
    diurnal: np.ndarray
    seasonal: np.ndarray
    scenarios: np.ndarray
    batteries: np.ndarray


def pack_input(inp: CurtailmentInput, flags: int = 0) -> bytes:
    n_hours = int(len(inp.load_mw))
    n_scen = int(len(inp.alpha_solar))
    n_batt = int(len(inp.p_max))

    hdr = struct.pack(
        "<8sIIIIIIIIQ4d48s",
        INPUT_MAGIC,
        PROTOCOL_VERSION,
        flags,
        n_hours,
        n_scen,
        n_batt,
        int(inp.year),
        int(inp.has_battery_obs),
        0,
        0,
        float(inp.price_floor),
        float(inp.price_cap),
        float(inp.min_net_load_mw),
        float(inp.curt_local_weight),
        b"\x00" * 48,
    )
    assert len(hdr) == INPUT_HDR_BYTES

    def f64(a: np.ndarray, n: int) -> bytes:
        arr = np.ascontiguousarray(a, dtype="<f8")
        assert arr.shape == (n,), f"Expected shape ({n},), got {arr.shape}"
        return arr.tobytes()

    def u32(a: np.ndarray, n: int) -> bytes:
        arr = np.ascontiguousarray(a, dtype="<u4")
        assert arr.shape == (n,), f"Expected shape ({n},), got {arr.shape}"
        return arr.tobytes()

    blob = b"".join(
        [
            hdr,
            f64(inp.load_mw, n_hours),
            f64(inp.solar_gen_mw, n_hours),
            f64(inp.wind_gen_mw, n_hours),
            f64(inp.solar_curt_mw, n_hours),
            f64(inp.wind_curt_mw, n_hours),
            f64(inp.local_curt_mw, n_hours),
            f64(inp.system_curt_mw, n_hours),
            f64(inp.price_usd, n_hours),
            f64(inp.battery_obs_mw, n_hours),
            u32(inp.hour_of_day, n_hours),
            u32(inp.month_idx, n_hours),
            f64(inp.alpha_solar, n_scen),
            f64(inp.alpha_wind, n_scen),
            f64(inp.p_max, n_batt),
            f64(inp.e_max, n_batt),
            f64(inp.eta_c, n_batt),
            f64(inp.eta_d, n_batt),
            f64(inp.theta_dis, n_batt),
        ]
    )
    assert len(blob) == expected_input_bytes(n_hours, n_scen, n_batt)
    return blob


def unpack_input(raw: bytes) -> CurtailmentInput:
    if len(raw) < INPUT_HDR_BYTES:
        raise ValueError("Input buffer shorter than 128-byte header")
    (
        magic,
        ver,
        _flags,
        n_hours,
        n_scen,
        n_batt,
        year,
        has_batt,
        _r0,
        _r1,
        p_floor,
        p_cap,
        min_nl,
        loc_w,
        _pad,
    ) = struct.unpack("<8sIIIIIIIIQ4d48s", raw[:INPUT_HDR_BYTES])
    if magic != INPUT_MAGIC or ver != PROTOCOL_VERSION:
        raise ValueError(f"Bad CURT0001 header: magic={magic!r}, version={ver}")
    exp = expected_input_bytes(n_hours, n_scen, n_batt)
    if len(raw) != exp:
        raise ValueError(f"Input size mismatch: got {len(raw)}, expected {exp}")

    off = INPUT_HDR_BYTES

    def take_f64(n: int) -> np.ndarray:
        nonlocal off
        arr = np.frombuffer(raw, dtype="<f8", count=n, offset=off).copy()
        off += n * 8
        return arr

    def take_u32(n: int) -> np.ndarray:
        nonlocal off
        arr = np.frombuffer(raw, dtype="<u4", count=n, offset=off).copy()
        off += n * 4
        return arr

    load_mw = take_f64(n_hours)
    solar_gen_mw = take_f64(n_hours)
    wind_gen_mw = take_f64(n_hours)
    solar_curt_mw = take_f64(n_hours)
    wind_curt_mw = take_f64(n_hours)
    local_curt_mw = take_f64(n_hours)
    system_curt_mw = take_f64(n_hours)
    price_usd = take_f64(n_hours)
    battery_obs_mw = take_f64(n_hours)
    hour_of_day = take_u32(n_hours)
    month_idx = take_u32(n_hours)
    alpha_solar = take_f64(n_scen)
    alpha_wind = take_f64(n_scen)
    p_max = take_f64(n_batt)
    e_max = take_f64(n_batt)
    eta_c = take_f64(n_batt)
    eta_d = take_f64(n_batt)
    theta_dis = take_f64(n_batt)
    assert off == len(raw)

    return CurtailmentInput(
        year=year,
        has_battery_obs=has_batt,
        price_floor=p_floor,
        price_cap=p_cap,
        min_net_load_mw=min_nl,
        curt_local_weight=loc_w,
        load_mw=load_mw,
        solar_gen_mw=solar_gen_mw,
        wind_gen_mw=wind_gen_mw,
        solar_curt_mw=solar_curt_mw,
        wind_curt_mw=wind_curt_mw,
        local_curt_mw=local_curt_mw,
        system_curt_mw=system_curt_mw,
        price_usd=price_usd,
        battery_obs_mw=battery_obs_mw,
        hour_of_day=hour_of_day,
        month_idx=month_idx,
        alpha_solar=alpha_solar,
        alpha_wind=alpha_wind,
        p_max=p_max,
        e_max=e_max,
        eta_c=eta_c,
        eta_d=eta_d,
        theta_dis=theta_dis,
    )


def unpack_output(raw: bytes) -> CurtailmentOutput:
    if len(raw) < OUTPUT_HDR_BYTES:
        raise ValueError("Output buffer shorter than 1024-byte header")
    magic, ver, _flags, n_hours, n_scen, n_batt, _res = struct.unpack("<8sIIIIII", raw[:32])
    if magic != OUTPUT_MAGIC or ver != PROTOCOL_VERSION:
        raise ValueError(f"Bad CRTO0001 output header: magic={magic!r}, version={ver}")
    elapsed_ns, cntfrq_hz, elapsed_ticks, _res2 = struct.unpack("<QQQQ", raw[32:64])
    exp = expected_output_bytes(n_scen, n_batt)
    if len(raw) != exp:
        raise ValueError(f"Output size mismatch: got {len(raw)}, expected {exp}")

    summary_vec = np.frombuffer(raw, dtype="<f8", count=N_SUMMARY_DOUBLES, offset=64).copy()
    summary = {name: float(summary_vec[i]) for i, name in enumerate(SUMMARY_FIELDS)}

    off = OUTPUT_HDR_BYTES
    diurnal = np.frombuffer(raw, dtype="<f8", count=DIURNAL_HOURS * DIURNAL_COLS, offset=off).reshape(
        DIURNAL_HOURS, DIURNAL_COLS
    ).copy()
    off += DIURNAL_HOURS * DIURNAL_COLS * 8

    seasonal = np.frombuffer(raw, dtype="<f8", count=SEASONAL_MONTHS * SEASONAL_COLS, offset=off).reshape(
        SEASONAL_MONTHS, SEASONAL_COLS
    ).copy()
    off += SEASONAL_MONTHS * SEASONAL_COLS * 8

    scenarios = np.frombuffer(raw, dtype="<f8", count=n_scen * SCEN_COLS, offset=off).reshape(
        n_scen, SCEN_COLS
    ).copy()
    off += n_scen * SCEN_COLS * 8

    batteries = np.frombuffer(raw, dtype="<f8", count=n_batt * BATT_COLS, offset=off).reshape(
        n_batt, BATT_COLS
    ).copy()
    off += n_batt * BATT_COLS * 8
    assert off == len(raw)

    return CurtailmentOutput(
        n_hours=n_hours,
        n_scen=n_scen,
        n_batt=n_batt,
        elapsed_ns=elapsed_ns,
        cntfrq_hz=cntfrq_hz,
        elapsed_ticks=elapsed_ticks,
        summary=summary,
        summary_vec=summary_vec,
        diurnal=diurnal,
        seasonal=seasonal,
        scenarios=scenarios,
        batteries=batteries,
    )
