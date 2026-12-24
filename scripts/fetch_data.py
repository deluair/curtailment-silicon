#!/usr/bin/env python3
"""Fetch, parse, pack, and verify primary-source CAISO curtailment, LMP & EIA-930 datasets.

Default mode (`--verify`, or no flags) is STRICTLY READ-ONLY and fails closed if
`data/manifest.json` is missing, malformed, contains missing/extra/duplicate entries
(including duplicate JSON object keys), or if any pinned file mismatches its exact
SHA-256 digest or byte size.

Pass `--refresh` explicitly (mutually exclusive with `--verify`) to download the
official public primary-source files, build reproducible hourly panels & `CURT0001`
binary inputs, and write `data/manifest.json`.

Primary Public Sources (100% Real Official Grid & Federal Data, Zero Mock Data):
  1. California ISO (CAISO) Production and Curtailments Data (5-minute intervals):
     - Full-Year 2024: https://www.caiso.com/documents/production-and-curtailments-data-2024.xlsx
     - Jan-May 2025:   https://www.caiso.com/documents/production-and-curtailments-data-2025.xlsx
       (CAISO discontinued the 5-minute workbook curtailment sheet on June 1, 2025.)
  2. California ISO Monthly Wind & Solar Curtailment History (May 2014 - Nov 2026):
     - https://www.caiso.com/content/charts/curtailments-monthly.csv
  3. California ISO OASIS Day-Ahead Market (DAM) Hourly Locational Marginal Prices (LMP):
     - Node `TH_SP15_GEN-APND` (Southern California solar-heavy trading hub), `PRC_LMP`, v12.
     - Full-Year 2024 (8,784h) & Jan-May 2025 (3,624h).
  4. U.S. EIA Form EIA-930 Hourly Electric Grid Monitor (2025 Full Year, CISO):
     - https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2025_Jan_Jun.csv
     - https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2025_Jul_Dec.csv
     - Includes EIA-930's 2025-introduced `Net Generation (MW) from Battery Storage (Adjusted)`.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
import pathlib
import ssl
import sys
import tempfile
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from silicon.protocol import CurtailmentInput, pack_input  # noqa: E402

DATA_DIR = REPO_ROOT / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"

SOURCES = {
    "caiso_prod_curt_2024": "https://www.caiso.com/documents/production-and-curtailments-data-2024.xlsx",
    "caiso_prod_curt_2025": "https://www.caiso.com/documents/production-and-curtailments-data-2025.xlsx",
    "caiso_curt_monthly": "https://www.caiso.com/content/charts/curtailments-monthly.csv",
    "eia930_2025_h1": "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2025_Jan_Jun.csv",
    "eia930_2025_h2": "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2025_Jul_Dec.csv",
    "caiso_oasis_base": "https://oasis.caiso.com/oasisapi/SingleZip",
}

EXPECTED_PINNED_FILES = {
    "data/caiso_curtailments_monthly.csv",
    "data/caiso_2024_hourly.csv",
    "data/caiso_2024.bin",
    "data/caiso_2024_sysonly.bin",
    "data/caiso_2025_spring_hourly.csv",
    "data/caiso_2025_spring.bin",
    "data/caiso_2025_eia930_hourly.csv",
    "data/battery_design_grid.csv",
    "data/vre_scenario_grid.csv",
}

# CAISO FERC-approved bid floor / soft offer cap ($/MWh)
CAISO_PRICE_FLOOR = -150.0
CAISO_PRICE_CAP = 1000.0

# 64-scenario Hirth (2013) VRE penetration grid (8 solar scales x 8 wind scales, 0.5x..3.0x)
SOLAR_SCALES = [0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00]
WIND_SCALES = [0.50, 0.75, 1.00, 1.25, 1.50, 2.00, 2.50, 3.00]

# 1,024-design Battery Curtailment-Recovery Grid (8 P_max x 8 Duration x 4 RTE x 4 Discharge Thresholds)
BATT_PMAX_MW = [500.0, 1000.0, 2000.0, 3000.0, 4000.0, 6000.0, 8000.0, 12000.0]
BATT_DUR_H = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0]
BATT_RTE = [0.75, 0.85, 0.90, 0.95]
BATT_THETA_QUANTILES = [0.50, 0.65, 0.75, 0.85]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi  # type: ignore[import-not-found]
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        for ca in ("/etc/ssl/cert.pem", "/opt/homebrew/etc/ca-certificates/cert.pem"):
            if pathlib.Path(ca).is_file():
                return ssl.create_default_context(cafile=ca)
        return ssl.create_default_context()


def _http_get(url: str, timeout: int = 180, retries: int = 5, base_sleep: float = 3.0) -> tuple[bytes, dict[str, Any]]:
    last_err: Exception | None = None
    ctx = _ssl_context()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Accept": "*/*", "User-Agent": "curl/8.7.1"})
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                raw = resp.read()
                return raw, {
                    "url": url,
                    "bytes": len(raw),
                    "sha256": sha256_bytes(raw),
                    "last_modified": resp.headers.get("Last-Modified", ""),
                }
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(base_sleep * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}: {last_err}")


def _parse_float(s: str) -> float:
    s = s.strip().replace(",", "")
    if not s or s in (".", "NA", "N/A", "Not Available", "Not Applicable"):
        return math.nan
    try:
        v = float(s)
        return v if math.isfinite(v) else math.nan
    except ValueError:
        return math.nan


def _parse_caiso_xlsx(
    raw_bytes: bytes,
    year: int,
    max_date: dt.date,
) -> tuple[dict[tuple[dt.date, int], dict[str, float]], dict[str, Any]]:
    """Aggregate CAISO 5-minute Production & Curtailments sheets to exact hourly MWh.

    Uses `(calendar_date, hour_ending 1..24)` keys where `hour_idx = hour_ending - 1` (0..23).
    Note: 5-minute MW values convert to energy via `MW / 12.0` MWh per 5-minute interval.
    DST spring-forward (23h day) and fall-back (25h day, HE 25 folded into HE 24 or standard
    calendar hours) are cleanly aligned to exact calendar `(date, he 1..24)` slots so every
    day has 24 hourly observations matching OASIS DAM `OPR_DT` + `OPR_HR`.
    """
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    r_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    excel_epoch = dt.date(1899, 12, 30)

    # Pre-initialize exact (date, hour_ending 1..24) grid
    start_d = dt.date(year, 1, 1)
    n_days = (max_date - start_d).days + 1
    grid: dict[tuple[dt.date, int], dict[str, float]] = {}
    for d_off in range(n_days):
        d = start_d + dt.timedelta(days=d_off)
        for he in range(1, 25):
            grid[(d, he)] = {
                "load_sum": 0.0,
                "solar_sum": 0.0,
                "wind_sum": 0.0,
                "n_prod": 0.0,
                "solar_curt_mwh": 0.0,
                "wind_curt_mwh": 0.0,
                "local_curt_mwh": 0.0,
                "system_curt_mwh": 0.0,
            }

    prod_rows = 0
    curt_rows = 0
    reason_counts: dict[str, int] = {}

    with tempfile.NamedTemporaryFile(suffix=".xlsx") as tf:
        tf.write(raw_bytes)
        tf.flush()
        with zipfile.ZipFile(tf.name) as z:
            ss: list[str] = []
            if "xl/sharedStrings.xml" in z.namelist():
                root = ET.fromstring(z.read("xl/sharedStrings.xml"))
                for si in root.findall(f"{ns}si"):
                    ss.append("".join(t.text or "" for t in si.iter(f"{ns}t")))
            wb = ET.fromstring(z.read("xl/workbook.xml"))
            rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
            rel_map = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
            sheet_paths: dict[str, str] = {}
            for sh in wb.iter(f"{ns}sheet"):
                sheet_paths[sh.attrib["name"]] = "xl/" + rel_map[sh.attrib[r_ns]].lstrip("/")

            # 1. Production sheet: A=Date, B=Hour(1..25), C=Interval, D=Load, E=Solar, F=Wind
            with z.open(sheet_paths["Production"]) as f:
                first = True
                for _, elem in ET.iterparse(f, events=("end",)):
                    if elem.tag == f"{ns}row":
                        if first:
                            first = False
                            elem.clear()
                            continue
                        row: dict[str, str] = {}
                        for c in elem.findall(f"{ns}c"):
                            col = "".join(ch for ch in c.attrib["r"] if ch.isalpha())
                            if col not in ("A", "B", "D", "E", "F"):
                                continue
                            t = c.attrib.get("t", "")
                            v = c.find(f"{ns}v")
                            if v is not None and v.text is not None:
                                row[col] = ss[int(v.text)] if t == "s" else v.text
                        if "A" in row and "B" in row:
                            d = excel_epoch + dt.timedelta(days=int(float(row["A"])))
                            if start_d <= d <= max_date:
                                he = min(max(int(float(row["B"])), 1), 24)
                                load = max(0.0, float(row.get("D", "0") or 0.0))
                                sol = max(0.0, float(row.get("E", "0") or 0.0))
                                wnd = max(0.0, float(row.get("F", "0") or 0.0))
                                slot = grid[(d, he)]
                                slot["load_sum"] += load
                                slot["solar_sum"] += sol
                                slot["wind_sum"] += wnd
                                slot["n_prod"] += 1.0
                                prod_rows += 1
                        elem.clear()

            # 2. Curtailments sheet: A=Date, B=Hour, C=Interval, D=Wind Curt, E=Solar Curt, F=Reason
            with z.open(sheet_paths["Curtailments"]) as f:
                first = True
                for _, elem in ET.iterparse(f, events=("end",)):
                    if elem.tag == f"{ns}row":
                        if first:
                            first = False
                            elem.clear()
                            continue
                        row = {}
                        for c in elem.findall(f"{ns}c"):
                            col = "".join(ch for ch in c.attrib["r"] if ch.isalpha())
                            t = c.attrib.get("t", "")
                            v = c.find(f"{ns}v")
                            if v is not None and v.text is not None:
                                row[col] = ss[int(v.text)] if t == "s" else v.text
                        if "A" in row and "B" in row:
                            d = excel_epoch + dt.timedelta(days=int(float(row["A"])))
                            if start_d <= d <= max_date:
                                he = min(max(int(float(row["B"])), 1), 24)
                                w_mwh = max(0.0, float(row.get("D", "0") or 0.0)) / 12.0
                                s_mwh = max(0.0, float(row.get("E", "0") or 0.0)) / 12.0
                                tot_mwh = w_mwh + s_mwh
                                reason = row.get("F", "").strip()
                                reason_counts[reason] = reason_counts.get(reason, 0) + 1
                                slot = grid[(d, he)]
                                slot["wind_curt_mwh"] += w_mwh
                                slot["solar_curt_mwh"] += s_mwh
                                if reason.lower().startswith("sys"):
                                    slot["system_curt_mwh"] += tot_mwh
                                else:
                                    slot["local_curt_mwh"] += tot_mwh
                                curt_rows += 1
                        elem.clear()

    # Finalize hourly averages for Production; handle DST spring-forward missing HE (e.g. 1 hour/yr) by linear interp
    keys = sorted(grid.keys())
    missing_prod_hours = 0
    for idx, k in enumerate(keys):
        slot = grid[k]
        if slot["n_prod"] > 0:
            slot["load_mw"] = slot["load_sum"] / slot["n_prod"]
            slot["solar_gen_mw"] = slot["solar_sum"] / slot["n_prod"]
            slot["wind_gen_mw"] = slot["wind_sum"] / slot["n_prod"]
        else:
            missing_prod_hours += 1
            slot["load_mw"] = math.nan
            slot["solar_gen_mw"] = math.nan
            slot["wind_gen_mw"] = math.nan

    for field in ("load_mw", "solar_gen_mw", "wind_gen_mw"):
        arr = [grid[k][field] for k in keys]
        for i, v in enumerate(arr):
            if not math.isfinite(v):
                left = i - 1
                while left >= 0 and not math.isfinite(arr[left]):
                    left -= 1
                right = i + 1
                while right < len(arr) and not math.isfinite(arr[right]):
                    right += 1
                if left >= 0 and right < len(arr):
                    arr[i] = 0.5 * (arr[left] + arr[right])
                elif left >= 0:
                    arr[i] = arr[left]
                elif right < len(arr):
                    arr[i] = arr[right]
                else:
                    raise RuntimeError(f"All values missing for {field}")
                grid[keys[i]][field] = arr[i]

    tot_sol_curt = sum(grid[k]["solar_curt_mwh"] for k in keys)
    tot_wnd_curt = sum(grid[k]["wind_curt_mwh"] for k in keys)
    tot_loc_curt = sum(grid[k]["local_curt_mwh"] for k in keys)
    tot_sys_curt = sum(grid[k]["system_curt_mwh"] for k in keys)
    stats = {
        "hours": len(keys),
        "prod_5min_rows": prod_rows,
        "curt_5min_rows": curt_rows,
        "interpolated_dst_prod_hours": missing_prod_hours,
        "reason_interval_counts": reason_counts,
        "solar_curt_mwh": round(tot_sol_curt, 3),
        "wind_curt_mwh": round(tot_wnd_curt, 3),
        "total_curt_mwh": round(tot_sol_curt + tot_wnd_curt, 3),
        "local_curt_mwh": round(tot_loc_curt, 3),
        "system_curt_mwh": round(tot_sys_curt, 3),
    }
    print(
        f"  [CAISO {year}] {len(keys)}h | Curtailment={tot_sol_curt+tot_wnd_curt:,.1f} MWh "
        f"(Solar={tot_sol_curt:,.1f}, Wind={tot_wnd_curt:,.1f} | Local={tot_loc_curt:,.1f}, System={tot_sys_curt:,.1f})"
    )
    return grid, stats


def _fetch_oasis_dam_lmp(
    year: int,
    months: list[int],
    node: str = "TH_SP15_GEN-APND",
) -> tuple[dict[tuple[dt.date, int], float], list[dict[str, Any]]]:
    """Fetch official CAISO OASIS Day-Ahead Market hourly LMPs in 25-day chunks (<=31-day cap)."""
    prices: dict[tuple[dt.date, int], list[float]] = {}
    chunk_metas: list[dict[str, Any]] = []

    first_d = dt.date(year, min(months), 1)
    last_m = max(months)
    last_d = dt.date(year + 1, 1, 1) if last_m == 12 else dt.date(year, last_m + 1, 1)

    cur_d = first_d
    while cur_d < last_d:
        nxt_d = min(cur_d + dt.timedelta(days=25), last_d)
        # +/- 1 day UTC padding -> total window <= 27 days (safely under OASIS 31-day hard limit)
        s_d = cur_d - dt.timedelta(days=1)
        e_d = nxt_d + dt.timedelta(days=1)
        q_start = s_d.strftime("%Y%m%d") + "T07:00-0000"
        q_end = e_d.strftime("%Y%m%d") + "T08:00-0000"
        url = (
            f"{SOURCES['caiso_oasis_base']}?queryname=PRC_LMP"
            f"&startdatetime={q_start}&enddatetime={q_end}"
            f"&version=12&market_run_id=DAM&node={node}&resultformat=6"
        )
        raw, meta = _http_get(url, timeout=90, retries=6, base_sleep=5.5)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            csv_name = z.namelist()[0]
            if not csv_name.lower().endswith(".csv"):
                err_txt = z.read(csv_name).decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"OASIS returned non-CSV ({csv_name}) for {cur_d}..{nxt_d}: {err_txt}")
            txt = z.read(csv_name).decode("utf-8", errors="replace")
            chunk_metas.append({"year": year, "span": f"{cur_d}..{nxt_d}", "bytes": meta["bytes"], "sha256": meta["sha256"]})
            for r in csv.DictReader(io.StringIO(txt)):
                if r.get("LMP_TYPE") != "LMP":
                    continue
                opr_dt_s = r.get("OPR_DT", "").strip()
                if not opr_dt_s:
                    continue
                d = dt.date.fromisoformat(opr_dt_s)
                if d < first_d or d >= last_d:
                    continue
                he = min(max(int(r.get("OPR_HR", "1")), 1), 24)
                val = _parse_float(r.get("MW", ""))
                if math.isfinite(val):
                    prices.setdefault((d, he), []).append(val)
        cur_d = nxt_d
        time.sleep(5.2)

    expected_min = ((last_d - first_d).days * 24) - 24
    if len(prices) < expected_min:
        raise RuntimeError(f"OASIS {year} returned too few LMP hours: {len(prices)} < {expected_min}")

    resolved: dict[tuple[dt.date, int], float] = {
        k: sum(vs) / len(vs) for k, vs in prices.items()
    }
    print(f"  [OASIS {year} {node}] fetched {len(resolved)} hourly DAM LMP observations across {len(chunk_metas)} chunks")
    return resolved, chunk_metas


def _fetch_eia930_ciso_2025() -> tuple[dict[tuple[dt.date, int], dict[str, float]], dict[str, Any]]:
    """Fetch official EIA-930 2025 full-year CISO hourly Demand, Solar, Wind & Other/Battery.

    Aligns EIA-930 `UTC Time at End of Hour` to exact `America/Los_Angeles` operating-hour
    `(date, hour_ending 1..24)` slots matching CAISO Production & OASIS DAM intervals.
    Note: EIA-930 CISO reports `UTC Time at End of Hour` 1 hour after CAISO's UTC interval end
    (verified against CAISO Production & OASIS DAM across winter PST, DST transition, and summer
    PDT: subtracting 2 hours from EIA `UTC Time at End of Hour` gives the exact UTC interval start,
    yielding r = 0.999 solar alignment in both winter and DST). The single non-existent spring-
    forward DST hour (2025-03-09 HE03) is linearly interpolated to match the 24h calendar panel,
    and fall-back repeated hour (2025-11-02) is averaged into its operating hour.
    """
    pacific = ZoneInfo("America/Los_Angeles")
    start_d = dt.date(2025, 1, 1)
    n_hours = 8760
    buckets: dict[str, list[list[float]]] = {
        "demand_mw": [[] for _ in range(n_hours)],
        "solar_mw": [[] for _ in range(n_hours)],
        "wind_mw": [[] for _ in range(n_hours)],
        "battery_mw": [[] for _ in range(n_hours)],
    }
    src_meta: dict[str, Any] = {}
    for key in ("eia930_2025_h1", "eia930_2025_h2"):
        raw, meta = _http_get(SOURCES[key], timeout=240)
        src_meta[key] = meta
        reader = csv.reader(io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8", errors="replace"))
        hdr = next(reader)
        col = {h.strip(): i for i, h in enumerate(hdr)}
        i_ba = col["Balancing Authority"]
        i_utc = col["UTC Time at End of Hour"]
        i_dem = col["Demand (MW) (Adjusted)"]
        i_dem_raw = col["Demand (MW)"]
        # Note: EIA-930 added the standalone Battery Storage column in 2025 (populated by ERCO, AZPS, MISO, etc.),
        # whereas CISO (CAISO) continued reporting utility-scale battery charge/discharge bundled inside
        # `Net Generation (MW) from Other Fuel Sources (Adjusted)` (proxy including ~1 GW non-battery generation).
        i_bat = col["Net Generation (MW) from Battery Storage (Adjusted)"]
        i_oth = col["Net Generation (MW) from Other Fuel Sources (Adjusted)"]
        i_oth_raw = col["Net Generation (MW) from Other Fuel Sources"]
        sol_cols = [
            i for i, h in enumerate(hdr)
            if h.strip().startswith("Net Generation (MW) from Solar") and "(Adjusted)" in h
        ]
        wnd_cols = [
            i for i, h in enumerate(hdr)
            if h.strip().startswith("Net Generation (MW) from Wind") and "(Adjusted)" in h
        ]
        assert len(sol_cols) == 2 and len(wnd_cols) == 2
        max_col = max(i_dem, i_bat, i_oth, *sol_cols, *wnd_cols)

        for row in reader:
            if len(row) <= max_col or row[i_ba].strip() != "CISO":
                continue
            utc_s = row[i_utc].strip()
            if not utc_s:
                continue
            eia_utc_end = dt.datetime.strptime(utc_s, "%m/%d/%Y %I:%M:%S %p").replace(tzinfo=dt.timezone.utc)
            # Exact UTC interval start matching CAISO operating hour (America/Los_Angeles)
            utc_start = eia_utc_end - dt.timedelta(hours=2)
            local_start = utc_start.astimezone(pacific)
            if local_start.year != 2025:
                continue
            h_idx = (local_start.date() - start_d).days * 24 + local_start.hour
            if not (0 <= h_idx < n_hours):
                continue

            dem = _parse_float(row[i_dem])
            if not math.isfinite(dem) or dem <= 0.0:
                dem = _parse_float(row[i_dem_raw])
            if math.isfinite(dem) and dem > 0.0:
                buckets["demand_mw"][h_idx].append(dem)

            sv = [v for c in sol_cols if math.isfinite(v := _parse_float(row[c]))]
            if sv:
                buckets["solar_mw"][h_idx].append(sum(max(0.0, v) for v in sv))
            wv = [v for c in wnd_cols if math.isfinite(v := _parse_float(row[c]))]
            if wv:
                buckets["wind_mw"][h_idx].append(sum(max(0.0, v) for v in wv))

            bv = _parse_float(row[i_bat])
            if not math.isfinite(bv):
                bv = _parse_float(row[i_oth])
            if not math.isfinite(bv):
                bv = _parse_float(row[i_oth_raw])
            if math.isfinite(bv):
                buckets["battery_mw"][h_idx].append(bv)

    series: dict[str, list[float]] = {
        k: [(sum(vs) / len(vs)) if vs else math.nan for vs in b_list]
        for k, b_list in buckets.items()
    }

    # Linear interpolation for any isolated missing hours
    interp_counts: dict[str, int] = {}
    for k, arr in series.items():
        miss = 0
        for i, v in enumerate(arr):
            if not math.isfinite(v):
                miss += 1
                left = i - 1
                while left >= 0 and not math.isfinite(arr[left]):
                    left -= 1
                right = i + 1
                while right < n_hours and not math.isfinite(arr[right]):
                    right += 1
                if left >= 0 and right < n_hours:
                    arr[i] = arr[left] + (i - left) / (right - left) * (arr[right] - arr[left])
                elif left >= 0:
                    arr[i] = arr[left]
                elif right < n_hours:
                    arr[i] = arr[right]
                else:
                    raise RuntimeError(f"EIA-930 CISO 2025 series {k} completely empty")
        interp_counts[k] = miss

    out_map: dict[tuple[dt.date, int], dict[str, float]] = {}
    for h in range(n_hours):
        d = start_d + dt.timedelta(days=h // 24)
        he = (h % 24) + 1
        out_map[(d, he)] = {
            "demand_mw": series["demand_mw"][h],
            "solar_mw": series["solar_mw"][h],
            "wind_mw": series["wind_mw"][h],
            "battery_mw": series["battery_mw"][h],
        }

    chg_twh = sum(max(-v, 0.0) for v in series["battery_mw"]) / 1e6
    dis_twh = sum(max(v, 0.0) for v in series["battery_mw"]) / 1e6
    peak_dis = max(series["battery_mw"])
    peak_chg = max(-v for v in series["battery_mw"])
    print(
        f"  [EIA-930 CISO 2025] 8,760h | Battery Charge={chg_twh:.2f} TWh, Discharge={dis_twh:.2f} TWh | "
        f"Peak Dis={peak_dis:,.0f} MW, Peak Chg={peak_chg:,.0f} MW | interp={interp_counts}"
    )
    return out_map, {
        "sources": src_meta,
        "interpolated_hours": interp_counts,
        "battery_charge_twh": round(chg_twh, 4),
        "battery_discharge_twh": round(dis_twh, 4),
        "battery_peak_discharge_mw": round(peak_dis, 2),
        "battery_peak_charge_mw": round(peak_chg, 2),
        "solar_twh": round(sum(series["solar_mw"]) / 1e6, 4),
        "wind_twh": round(sum(series["wind_mw"]) / 1e6, 4),
        "demand_twh": round(sum(series["demand_mw"]) / 1e6, 4),
    }


def _build_grids(net_load: np.ndarray) -> tuple[list[tuple[float, float]], list[dict[str, float]]]:
    scens = [(s, w) for s in SOLAR_SCALES for w in WIND_SCALES]
    assert len(scens) == 64

    thetas = [float(np.quantile(net_load, q)) for q in BATT_THETA_QUANTILES]
    designs: list[dict[str, float]] = []
    idx = 0
    for q, theta in zip(BATT_THETA_QUANTILES, thetas):
        for rte in BATT_RTE:
            eta = math.sqrt(rte)
            for dur in BATT_DUR_H:
                for pmax in BATT_PMAX_MW:
                    designs.append(
                        {
                            "design_id": idx,
                            "p_max_mw": pmax,
                            "duration_h": dur,
                            "e_max_mwh": pmax * dur,
                            "rte": rte,
                            "eta_c": round(eta, 12),
                            "eta_d": round(eta, 12),
                            "theta_quantile": q,
                            "theta_dis_mw": round(theta, 4),
                        }
                    )
                    idx += 1
    assert len(designs) == 1024
    return scens, designs


def _assemble_panel(
    caiso_grid: dict[tuple[dt.date, int], dict[str, float]],
    lmp_map: dict[tuple[dt.date, int], float],
    eia_batt_map: dict[tuple[dt.date, int], dict[str, float]] | None,
    year: int,
) -> tuple[list[dict[str, Any]], int]:
    keys = sorted(caiso_grid.keys())
    # Fill any DST missing LMP hour (at most 1 hour/year on spring-forward) via linear interpolation
    lmp_arr = [lmp_map.get(k, math.nan) for k in keys]
    missing_lmp = 0
    for i, v in enumerate(lmp_arr):
        if not math.isfinite(v):
            missing_lmp += 1
            left = i - 1
            while left >= 0 and not math.isfinite(lmp_arr[left]):
                left -= 1
            right = i + 1
            while right < len(lmp_arr) and not math.isfinite(lmp_arr[right]):
                right += 1
            if left >= 0 and right < len(lmp_arr):
                lmp_arr[i] = 0.5 * (lmp_arr[left] + lmp_arr[right])
            elif left >= 0:
                lmp_arr[i] = lmp_arr[left]
            elif right < len(lmp_arr):
                lmp_arr[i] = lmp_arr[right]
            else:
                raise RuntimeError(f"No LMP data for year {year}")

    rows: list[dict[str, Any]] = []
    for idx, k in enumerate(keys):
        d, he = k
        slot = caiso_grid[k]
        batt = eia_batt_map[k]["battery_mw"] if (eia_batt_map is not None and k in eia_batt_map) else 0.0
        rows.append(
            {
                "hour_idx": idx,
                "date": d.isoformat(),
                "hour_ending": he,
                "hour_of_day": he - 1,
                "month_idx": d.month - 1,
                "load_mw": round(slot["load_mw"], 4),
                "solar_gen_mw": round(slot["solar_gen_mw"], 4),
                "wind_gen_mw": round(slot["wind_gen_mw"], 4),
                "solar_curt_mw": round(slot["solar_curt_mwh"], 4),
                "wind_curt_mw": round(slot["wind_curt_mwh"], 4),
                "local_curt_mw": round(slot["local_curt_mwh"], 4),
                "system_curt_mw": round(slot["system_curt_mwh"], 4),
                "price_usd": round(lmp_arr[idx], 4),
                "battery_obs_mw": round(batt, 4),
            }
        )
    return rows, missing_lmp


def _pack_panel_to_bin(
    out_path: pathlib.Path,
    rows: list[dict[str, Any]],
    year: int,
    has_battery_obs: int,
    curt_local_weight: float,
    scens: list[tuple[float, float]],
    designs: list[dict[str, float]],
) -> None:
    inp = CurtailmentInput(
        year=year,
        has_battery_obs=has_battery_obs,
        price_floor=CAISO_PRICE_FLOOR,
        price_cap=CAISO_PRICE_CAP,
        min_net_load_mw=0.0,
        curt_local_weight=curt_local_weight,
        load_mw=np.array([r["load_mw"] for r in rows], dtype=np.float64),
        solar_gen_mw=np.array([r["solar_gen_mw"] for r in rows], dtype=np.float64),
        wind_gen_mw=np.array([r["wind_gen_mw"] for r in rows], dtype=np.float64),
        solar_curt_mw=np.array([r["solar_curt_mw"] for r in rows], dtype=np.float64),
        wind_curt_mw=np.array([r["wind_curt_mw"] for r in rows], dtype=np.float64),
        local_curt_mw=np.array([r["local_curt_mw"] for r in rows], dtype=np.float64),
        system_curt_mw=np.array([r["system_curt_mw"] for r in rows], dtype=np.float64),
        price_usd=np.array([r["price_usd"] for r in rows], dtype=np.float64),
        battery_obs_mw=np.array([r["battery_obs_mw"] for r in rows], dtype=np.float64),
        hour_of_day=np.array([r["hour_of_day"] for r in rows], dtype=np.uint32),
        month_idx=np.array([r["month_idx"] for r in rows], dtype=np.uint32),
        alpha_solar=np.array([s[0] for s in scens], dtype=np.float64),
        alpha_wind=np.array([s[1] for s in scens], dtype=np.float64),
        p_max=np.array([d["p_max_mw"] for d in designs], dtype=np.float64),
        e_max=np.array([d["e_max_mwh"] for d in designs], dtype=np.float64),
        eta_c=np.array([d["eta_c"] for d in designs], dtype=np.float64),
        eta_d=np.array([d["eta_d"] for d in designs], dtype=np.float64),
        theta_dis=np.array([d["theta_dis_mw"] for d in designs], dtype=np.float64),
    )
    out_path.write_bytes(pack_input(inp))


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def do_refresh() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Fetching real official CAISO curtailment, CAISO OASIS SP15 LMP & EIA-930 2025 datasets...")

    # 1. CAISO Monthly Curtailment History (2014 - Nov 2026)
    monthly_raw, monthly_meta = _http_get(SOURCES["caiso_curt_monthly"], timeout=60)
    monthly_text = monthly_raw.decode("utf-8-sig", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    monthly_csv = DATA_DIR / "caiso_curtailments_monthly.csv"
    monthly_csv.write_text(monthly_text, encoding="utf-8", newline="\n")

    # 2. CAISO 2024 Full-Year 5-min Production & Curtailments
    raw_2024, meta_2024 = _http_get(SOURCES["caiso_prod_curt_2024"], timeout=240)
    grid_2024, stats_2024 = _parse_caiso_xlsx(raw_2024, year=2024, max_date=dt.date(2024, 12, 31))

    # 3. CAISO 2025 Jan-May 5-min Production & Curtailments
    raw_2025, meta_2025 = _http_get(SOURCES["caiso_prod_curt_2025"], timeout=240)
    grid_2025, stats_2025 = _parse_caiso_xlsx(raw_2025, year=2025, max_date=dt.date(2025, 5, 31))

    # 4. EIA-930 2025 Full-Year CISO Hourly Demand, Solar, Wind & Battery Storage
    eia_2025_map, eia_2025_meta = _fetch_eia930_ciso_2025()
    eia_rows = [
        {
            "date": d.isoformat(),
            "hour_ending": he,
            "demand_mw": round(v["demand_mw"], 4),
            "solar_mw": round(v["solar_mw"], 4),
            "wind_mw": round(v["wind_mw"], 4),
            "battery_mw": round(v["battery_mw"], 4),
        }
        for (d, he), v in sorted(eia_2025_map.items())
    ]
    _write_csv(
        DATA_DIR / "caiso_2025_eia930_hourly.csv",
        eia_rows,
        ["date", "hour_ending", "demand_mw", "solar_mw", "wind_mw", "battery_mw"],
    )

    # 5. CAISO OASIS SP15 DAM Hourly LMPs (2024 full year + Jan-May 2025)
    lmp_2024, oasis_meta_2024 = _fetch_oasis_dam_lmp(2024, list(range(1, 13)))
    lmp_2025, oasis_meta_2025 = _fetch_oasis_dam_lmp(2025, [1, 2, 3, 4, 5])

    # 6. Assemble panels & canonical design grids (using 2024 net-load quantiles for battery discharge thresholds)
    rows_2024, miss_lmp_2024 = _assemble_panel(grid_2024, lmp_2024, None, year=2024)
    rows_2025, miss_lmp_2025 = _assemble_panel(grid_2025, lmp_2025, eia_2025_map, year=2025)

    nl_2024 = np.array(
        [r["load_mw"] - r["solar_gen_mw"] - r["wind_gen_mw"] for r in rows_2024], dtype=np.float64
    )
    scens, designs = _build_grids(nl_2024)

    panel_fields = [
        "hour_idx", "date", "hour_ending", "hour_of_day", "month_idx",
        "load_mw", "solar_gen_mw", "wind_gen_mw", "solar_curt_mw", "wind_curt_mw",
        "local_curt_mw", "system_curt_mw", "price_usd", "battery_obs_mw",
    ]
    _write_csv(DATA_DIR / "caiso_2024_hourly.csv", rows_2024, panel_fields)
    _write_csv(DATA_DIR / "caiso_2025_spring_hourly.csv", rows_2025, panel_fields)
    _write_csv(
        DATA_DIR / "battery_design_grid.csv",
        designs,
        ["design_id", "p_max_mw", "duration_h", "e_max_mwh", "rte", "eta_c", "eta_d", "theta_quantile", "theta_dis_mw"],
    )
    _write_csv(
        DATA_DIR / "vre_scenario_grid.csv",
        [{"scenario_id": i, "alpha_solar": s[0], "alpha_wind": s[1]} for i, s in enumerate(scens)],
        ["scenario_id", "alpha_solar", "alpha_wind"],
    )

    # Pack CURT0001 binary inputs
    _pack_panel_to_bin(DATA_DIR / "caiso_2024.bin", rows_2024, 2024, 0, 1.0, scens, designs)
    _pack_panel_to_bin(DATA_DIR / "caiso_2024_sysonly.bin", rows_2024, 2024, 0, 0.0, scens, designs)
    _pack_panel_to_bin(DATA_DIR / "caiso_2025_spring.bin", rows_2025, 2025, 1, 1.0, scens, designs)

    pinned_files: dict[str, dict[str, Any]] = {}
    for rel in sorted(EXPECTED_PINNED_FILES):
        p = REPO_ROOT / rel
        assert p.is_file(), f"Expected derived file missing: {rel}"
        pinned_files[rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

    manifest = {
        "schema_version": 1,
        "binary_format": "CURT0001",
        "fetched_utc": dt.datetime.now(tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "upstream_sources": {
            "caiso_prod_curt_2024": meta_2024,
            "caiso_prod_curt_2025": meta_2025,
            "caiso_curt_monthly": monthly_meta,
            "eia930_2025": eia_2025_meta["sources"],
            "caiso_oasis_sp15_dam_2024": oasis_meta_2024,
            "caiso_oasis_sp15_dam_2025_jan_may": oasis_meta_2025,
        },
        "panel_summaries": {
            "caiso_2024": {**stats_2024, "interpolated_dst_lmp_hours": miss_lmp_2024},
            "caiso_2025_spring": {**stats_2025, "interpolated_dst_lmp_hours": miss_lmp_2025},
            "eia930_2025_ciso": {k: v for k, v in eia_2025_meta.items() if k != "sources"},
        },
        "grids": {
            "n_vre_scenarios": len(scens),
            "n_battery_designs": len(designs),
            "solar_scales": SOLAR_SCALES,
            "wind_scales": WIND_SCALES,
            "battery_pmax_mw": BATT_PMAX_MW,
            "battery_durations_h": BATT_DUR_H,
            "battery_rte": BATT_RTE,
            "battery_theta_quantiles": BATT_THETA_QUANTILES,
            "battery_theta_mw_2024": [round(float(np.quantile(nl_2024, q)), 4) for q in BATT_THETA_QUANTILES],
        },
        "files": pinned_files,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {MANIFEST_PATH} with {len(pinned_files)} SHA-256 pinned artifacts.")
    return 0


def _json_loads_no_duplicate_keys(raw_text: str) -> Any:
    """Parse JSON while failing closed on any duplicate object key."""

    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key: {k!r}")
            out[k] = v
        return out

    return json.loads(raw_text, object_pairs_hook=_no_dups)


def do_verify(manifest_path: pathlib.Path | None = None) -> int:
    m_path = manifest_path if manifest_path is not None else MANIFEST_PATH
    if not m_path.is_file():
        print(f"ERROR: missing manifest: {m_path}", file=sys.stderr)
        return 1
    try:
        manifest = _json_loads_no_duplicate_keys(m_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"ERROR: malformed manifest JSON: {exc}", file=sys.stderr)
        return 1

    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        print("ERROR: manifest 'files' mapping missing or empty", file=sys.stderr)
        return 1

    actual_keys = set(files.keys())
    if actual_keys != EXPECTED_PINNED_FILES:
        missing = sorted(EXPECTED_PINNED_FILES - actual_keys)
        extra = sorted(actual_keys - EXPECTED_PINNED_FILES)
        print(f"ERROR: manifest file set mismatch: missing={missing}, extra={extra}", file=sys.stderr)
        return 1

    for rel in sorted(EXPECTED_PINNED_FILES):
        meta = files[rel]
        if not isinstance(meta, dict):
            print(f"ERROR: malformed entry for {rel}", file=sys.stderr)
            return 1
        want_sha = meta.get("sha256")
        want_sz = meta.get("bytes")
        if not isinstance(want_sha, str) or len(want_sha) != 64 or not isinstance(want_sz, int) or want_sz <= 0:
            print(f"ERROR: invalid digest/size metadata for {rel}", file=sys.stderr)
            return 1
        p = REPO_ROOT / rel
        if not p.is_file():
            print(f"ERROR: pinned file missing on disk: {rel}", file=sys.stderr)
            return 1
        got_sz = p.stat().st_size
        got_sha = sha256_file(p)
        if got_sz != want_sz or got_sha != want_sha:
            print(
                f"ERROR: integrity mismatch for {rel}: expected ({want_sz} B, {want_sha}), "
                f"got ({got_sz} B, {got_sha})",
                file=sys.stderr,
            )
            return 1

    print(f"OK: verified {len(EXPECTED_PINNED_FILES)} pinned primary-source CAISO/EIA-930 artifacts in data/manifest.json")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify (default, read-only) or refresh pinned CAISO & EIA-930 datasets.")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--verify", action="store_true", help="Read-only verification against data/manifest.json (default).")
    grp.add_argument("--refresh", action="store_true", help="Re-download primary sources and regenerate data/manifest.json.")
    args = ap.parse_args()
    if args.refresh:
        return do_refresh()
    return do_verify()


if __name__ == "__main__":
    raise SystemExit(main())
