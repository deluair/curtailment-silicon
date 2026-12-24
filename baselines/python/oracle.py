"""Independent pure-NumPy FP64 reference oracle for curtailment-silicon.

Implements the exact CAISO curtailment accounting, Hirth (2013) VRE penetration
& cannibalization sweep, and 1,024-design greedy battery curtailment-recovery
sweep directly in Python/NumPy for Class A (< 1e-12) parity verification and
head-to-head Python/NumPy benchmarking.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from silicon.protocol import (  # noqa: E402
    BATT_COLS,
    DIURNAL_COLS,
    DIURNAL_HOURS,
    N_SUMMARY_DOUBLES,
    SCEN_COLS,
    SEASONAL_COLS,
    SEASONAL_MONTHS,
    SUMMARY_FIELDS,
    CurtailmentInput,
    CurtailmentOutput,
)


def run_oracle(inp: CurtailmentInput) -> CurtailmentOutput:
    """Run independent pure-NumPy reference implementation on CurtailmentInput."""
    t_len = int(len(inp.load_mw))
    n_scen = int(len(inp.alpha_solar))
    n_batt = int(len(inp.p_max))

    load = inp.load_mw.astype(np.float64, copy=False)
    g_sol = inp.solar_gen_mw.astype(np.float64, copy=False)
    g_wnd = inp.wind_gen_mw.astype(np.float64, copy=False)
    c_sol = inp.solar_curt_mw.astype(np.float64, copy=False)
    c_wnd = inp.wind_curt_mw.astype(np.float64, copy=False)
    c_loc = inp.local_curt_mw.astype(np.float64, copy=False)
    c_sys = inp.system_curt_mw.astype(np.float64, copy=False)
    price = inp.price_usd.astype(np.float64, copy=False)
    batt_obs = inp.battery_obs_mw.astype(np.float64, copy=False)
    hod = inp.hour_of_day.astype(np.int64, copy=False)
    mon = inp.month_idx.astype(np.int64, copy=False)

    c_tot = c_sol + c_wnd
    net_load = load - g_sol - g_wnd
    s_pot = g_sol + c_sol
    w_pot = g_wnd + c_wnd
    c_eff = c_sys + float(inp.curt_local_weight) * c_loc

    # ---------------- Part 1: Curtailment Accounting, Valuation & Profiles ----------------
    tot_load = float(np.sum(load))
    tot_sol_g = float(np.sum(g_sol))
    tot_wnd_g = float(np.sum(g_wnd))
    tot_sol_c = float(np.sum(c_sol))
    tot_wnd_c = float(np.sum(c_wnd))
    tot_c = tot_sol_c + tot_wnd_c
    tot_loc_c = float(np.sum(c_loc))
    tot_sys_c = float(np.sum(c_sys))
    tot_eff_c = float(np.sum(c_eff))

    sol_curt_rate = tot_sol_c / (tot_sol_g + tot_sol_c) if (tot_sol_g + tot_sol_c) > 0.0 else 0.0
    wnd_curt_rate = tot_wnd_c / (tot_wnd_g + tot_wnd_c) if (tot_wnd_g + tot_wnd_c) > 0.0 else 0.0
    tot_curt_rate = tot_c / (tot_sol_g + tot_wnd_g + tot_c) if (tot_sol_g + tot_wnd_g + tot_c) > 0.0 else 0.0
    loc_share = tot_loc_c / tot_c if tot_c > 0.0 else 0.0
    sys_share = tot_sys_c / tot_c if tot_c > 0.0 else 0.0

    p_base = float(np.mean(price))
    p_cap_sol = float(np.dot(g_sol, price)) / tot_sol_g if tot_sol_g > 0.0 else 0.0
    p_cap_wnd = float(np.dot(g_wnd, price)) / tot_wnd_g if tot_wnd_g > 0.0 else 0.0
    vf_sol = p_cap_sol / p_base if p_base != 0.0 else 0.0
    vf_wnd = p_cap_wnd / p_base if p_base != 0.0 else 0.0

    curt_val_net = float(np.dot(price, c_tot))
    curt_val_pos = float(np.dot(np.maximum(price, 0.0), c_tot))
    curt_val_neg = float(np.dot(np.minimum(price, 0.0), c_tot))
    neg_mask = price < 0.0
    curt_mwh_neg = float(np.sum(c_tot[neg_mask]))
    curt_mwh_pos = float(np.sum(c_tot[~neg_mask]))
    neg_price_hours = float(np.sum(neg_mask))
    curt_hours = float(np.sum(c_tot > 0.0))

    obs_peak_nl = float(np.max(net_load))
    obs_min_nl = float(np.min(net_load))
    obs_max_ramp_3h = float(max(0.0, float(np.max(net_load[3:] - net_load[:-3])))) if t_len >= 4 else 0.0

    nl_mean = float(np.mean(net_load))
    dn = net_load - nl_mean
    dp = price - p_base
    s_nn = float(np.dot(dn, dn))
    s_np = float(np.dot(dn, dp))
    s_pp = float(np.dot(dp, dp))
    ols_beta = s_np / s_nn if s_nn > 1e-12 else 0.0
    ols_r2 = (s_np * s_np) / (s_nn * s_pp) if (s_nn > 1e-12 and s_pp > 1e-12) else 0.0

    chg_obs = np.maximum(-batt_obs, 0.0)
    dis_obs = np.maximum(batt_obs, 0.0)
    batt_chg_mwh = float(np.sum(chg_obs))
    batt_dis_mwh = float(np.sum(dis_obs))
    batt_chg_p = float(np.dot(chg_obs, price)) / batt_chg_mwh if batt_chg_mwh > 0.0 else 0.0
    batt_dis_p = float(np.dot(dis_obs, price)) / batt_dis_mwh if batt_dis_mwh > 0.0 else 0.0
    batt_peak_dis = float(np.max(dis_obs))
    batt_peak_chg = float(np.max(chg_obs))

    summary_vec = np.zeros(N_SUMMARY_DOUBLES, dtype=np.float64)
    vals = [
        tot_load, tot_sol_g, tot_wnd_g, tot_sol_c, tot_wnd_c, tot_c, tot_loc_c, tot_sys_c,
        sol_curt_rate, wnd_curt_rate, tot_curt_rate, loc_share, sys_share,
        p_base, p_cap_sol, p_cap_wnd, vf_sol, vf_wnd,
        curt_val_net, curt_val_pos, curt_val_neg, curt_mwh_neg, curt_mwh_pos,
        neg_price_hours, curt_hours,
        obs_peak_nl, obs_min_nl, obs_max_ramp_3h, ols_beta, ols_r2,
        batt_chg_mwh, batt_dis_mwh, batt_chg_p, batt_dis_p, batt_peak_dis, batt_peak_chg,
        tot_eff_c, 0.0, 0.0, 0.0,
    ]
    summary_vec[:] = vals
    summary = {name: float(summary_vec[i]) for i, name in enumerate(SUMMARY_FIELDS)}

    # 24-hour diurnal profile
    diurnal = np.zeros((DIURNAL_HOURS, DIURNAL_COLS), dtype=np.float64)
    for h in range(DIURNAL_HOURS):
        m = hod == h
        cnt = int(np.sum(m))
        diurnal[h, 0] = float(np.sum(g_sol[m]))
        diurnal[h, 1] = float(np.sum(g_wnd[m]))
        diurnal[h, 2] = float(np.sum(c_sol[m]))
        diurnal[h, 3] = float(np.sum(c_wnd[m]))
        if cnt > 0:
            diurnal[h, 4] = float(np.mean(net_load[m]))
            diurnal[h, 5] = float(np.mean(price[m]))
            diurnal[h, 6] = float(np.mean(batt_obs[m]))
        diurnal[h, 7] = float(cnt)

    # 12-month seasonal profile
    seasonal = np.zeros((SEASONAL_MONTHS, SEASONAL_COLS), dtype=np.float64)
    for m_idx in range(SEASONAL_MONTHS):
        m = mon == m_idx
        seasonal[m_idx, 0] = float(np.sum(g_sol[m]))
        seasonal[m_idx, 1] = float(np.sum(g_wnd[m]))
        seasonal[m_idx, 2] = float(np.sum(c_sol[m]))
        seasonal[m_idx, 3] = float(np.sum(c_wnd[m]))
        seasonal[m_idx, 4] = float(np.sum(c_loc[m]))
        seasonal[m_idx, 5] = float(np.sum(c_sys[m]))
        seasonal[m_idx, 6] = float(np.dot(price[m], c_tot[m]))
        seasonal[m_idx, 7] = float(np.sum(c_tot[m & neg_mask]))

    # ---------------- Part 2: Hirth (2013) VRE Penetration & Cannibalization Sweep ----------------
    scenarios = np.zeros((n_scen, SCEN_COLS), dtype=np.float64)
    min_nl = float(inp.min_net_load_mw)
    p_floor = float(inp.price_floor)
    p_cap = float(inp.price_cap)
    for k in range(n_scen):
        a_s = float(inp.alpha_solar[k])
        a_w = float(inp.alpha_wind[k])
        v = a_s * s_pot + a_w * w_pot
        r_raw = load - v
        u = np.maximum(min_nl - r_raw, 0.0)
        r_clamp = r_raw + u
        d = np.maximum(v - u, 0.0)

        sum_v = float(np.sum(v))
        sum_d = float(np.sum(d))
        sum_u = float(np.sum(u))
        curt_r = sum_u / sum_v if sum_v > 0.0 else 0.0
        pen_share = sum_d / tot_load if tot_load > 0.0 else 0.0
        zero_share = float(np.sum(u <= 0.0)) / float(t_len)
        ramp_3h = float(max(0.0, float(np.max(r_clamp[3:] - r_clamp[:-3])))) if t_len >= 4 else 0.0

        cap_fixed = float(np.dot(d, price)) / sum_d if sum_d > 0.0 else 0.0
        vf_fixed = cap_fixed / p_base if p_base != 0.0 else 0.0

        p_adj = np.clip(price + ols_beta * (r_clamp - net_load), p_floor, p_cap)
        p_base_adj = float(np.mean(p_adj))
        cap_adj = float(np.dot(d, p_adj)) / sum_d if sum_d > 0.0 else 0.0
        vf_adj = cap_adj / p_base_adj if p_base_adj != 0.0 else 0.0

        scenarios[k] = [
            sum_v, sum_d, sum_u, curt_r, pen_share, zero_share,
            ramp_3h, cap_fixed, vf_fixed, vf_adj,
        ]

    # ---------------- Part 3: 1,024-Design Greedy Battery Curtailment-Recovery Sweep ----------------
    # Vectorized across all n_batt designs per hour t (idiomatic NumPy — fast & exact!)
    p_max = inp.p_max.astype(np.float64, copy=False)
    e_max = inp.e_max.astype(np.float64, copy=False)
    eta_c = inp.eta_c.astype(np.float64, copy=False)
    eta_d = inp.eta_d.astype(np.float64, copy=False)
    theta = inp.theta_dis.astype(np.float64, copy=False)
    inv_eta_c = 1.0 / eta_c
    inv_eta_d = 1.0 / eta_d

    soc = np.zeros(n_batt, dtype=np.float64)
    rec = np.zeros(n_batt, dtype=np.float64)
    tot_dis = np.zeros(n_batt, dtype=np.float64)
    peak_nl_after = np.full(n_batt, -1e300, dtype=np.float64)
    net_arb = np.zeros(n_batt, dtype=np.float64)

    for t in range(t_len):
        ct = float(c_eff[t])
        nl = float(net_load[t])
        pt = float(price[t])
        if ct > 0.0:
            headroom = (e_max - soc) * inv_eta_c
            ch = np.minimum(ct, np.minimum(p_max, headroom))
            soc = np.minimum(e_max, soc + ch * eta_c)
            rec += ch
            net_arb -= ch * pt
            peak_nl_after = np.maximum(peak_nl_after, nl)
        else:
            need = np.maximum(nl - theta, 0.0)
            want = np.minimum(need, p_max)
            avail = soc * eta_d
            dis = np.minimum(want, avail)
            soc = np.maximum(0.0, soc - dis * inv_eta_d)
            tot_dis += dis
            net_arb += dis * pt
            peak_nl_after = np.maximum(peak_nl_after, nl - dis)

    batteries = np.zeros((n_batt, BATT_COLS), dtype=np.float64)
    batteries[:, 0] = rec
    batteries[:, 1] = np.maximum(0.0, tot_eff_c - rec)
    batteries[:, 2] = rec / tot_eff_c if tot_eff_c > 0.0 else 0.0
    batteries[:, 3] = np.where(e_max > 0.0, rec / e_max, 0.0)
    batteries[:, 4] = tot_dis
    batteries[:, 5] = peak_nl_after
    batteries[:, 6] = obs_peak_nl - peak_nl_after
    batteries[:, 7] = net_arb

    return CurtailmentOutput(
        n_hours=t_len,
        n_scen=n_scen,
        n_batt=n_batt,
        elapsed_ns=0,
        cntfrq_hz=0,
        elapsed_ticks=0,
        summary=summary,
        summary_vec=summary_vec,
        diurnal=diurnal,
        seasonal=seasonal,
        scenarios=scenarios,
        batteries=batteries,
    )
