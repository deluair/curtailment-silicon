#!/usr/bin/env python3
"""Raw Apple Silicon ARM64+NEON Mach-O executable builder for `curtailment-silicon`.

Emits `dist/curtailment_arm64` directly from raw 32-bit AArch64+NEON machine-code
words (zero clang, zero as, zero ld, zero libc/libm imports, direct XNU `svc #0x80`
syscalls, inline SHA-256 `LC_CODE_SIGNATURE`).

Microarchitectural highlights:
  - Part 1: 128-bit NEON `.2d` accounting, signed curtailment valuation, observed
    EIA-930 battery statistics, centered two-pass OLS merit-order price slope,
    diurnal (24h) & seasonal (12m) profiles, and AoS hot-stream packing.
  - Part 2: Fused 4-scenario (`2 x .2d`) zero-spill NEON Hirth (2013) VRE
    penetration & cannibalization sweep with an L1-resident 4-slot ring buffer
    for exact 3-hour evening duck-curve ramps.
  - Part 3: Fused 8-design (`4 x .2d`) zero-spill NEON battery curtailment-recovery
    sweep saturating all 4 Apple Silicon FP64 NEON pipes with `LDP`/`STP` Q-register
    streaming over a 24-byte/hour fused AoS time-series stream.
"""

from __future__ import annotations

import pathlib
import struct
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from silicon.arm64 import FP, SP, XZR, Arm64Asm  # noqa: E402
from silicon.macho import emit_macho_arm64  # noqa: E402
from silicon.protocol import (  # noqa: E402
    DIURNAL_COLS,
    DIURNAL_HOURS,
    EXIT_BAD_ARGC,
    EXIT_BAD_INPUT,
    EXIT_MMAP_FAIL,
    EXIT_NONFINITE_OUTPUT,
    EXIT_OK,
    INPUT_HDR_BYTES,
    MAX_BATT,
    MAX_HOURS,
    MAX_SCEN,
    MIN_HOURS,
    N_SUMMARY_DOUBLES,
    OUTPUT_HDR_BYTES,
    PROTOCOL_VERSION,
    SCEN_COLS,
    SEASONAL_COLS,
    SEASONAL_MONTHS,
)
from silicon.runtime_helpers import (  # noqa: E402
    emit_check_f64_array_finite_subroutine,
    emit_exit,
    emit_mmap_anon,
    emit_read_file_private_subroutine,
    emit_write_file_no_toctou_subroutine,
)

# Callee-saved / persistent state frame layout at [FP + off] (FP = x29 points to 512-byte state struct)
ST_IN_BUF = 0
ST_IN_SZ = 8
ST_IN_DEV = 16
ST_IN_INO = 24
ST_OUT_PATH = 32
ST_OUT_BUF = 40
ST_OUT_SZ = 48
ST_SCRATCH = 56
ST_T = 64
ST_S = 72
ST_B = 80
ST_FREQ = 88
ST_TSTART = 96
# Input array pointers
ST_P_LOAD = 104
ST_P_GSOL = 112
ST_P_GWND = 120
ST_P_CSOL = 128
ST_P_CWND = 136
ST_P_CLOC = 144
ST_P_CSYS = 152
ST_P_PRICE = 160
ST_P_BOBS = 168
ST_P_HOD = 176
ST_P_MON = 184
ST_P_ASOL = 192
ST_P_AWND = 200
ST_P_PMAX = 208
ST_P_EMAX = 216
ST_P_ETAC = 224
ST_P_ETAD = 232
ST_P_THETA = 240
# Scratch array pointers
ST_P_NL = 248
ST_P_CTOT = 256
ST_P_CEFF = 264
ST_P_SPOT = 272
ST_P_WPOT = 280
ST_P_IEC = 288
ST_P_IED = 296
ST_P_HOT2 = 304  # 5 doubles/hour = 40 bytes/hour: (s_pot, w_pot, load, nl, price)
ST_P_HOT3 = 312  # 3 doubles/hour = 24 bytes/hour: (c_eff, nl, price)
# Output section pointers
ST_P_SUMM = 320
ST_P_DIUR = 328
ST_P_SEAS = 336
ST_P_SCEN = 344
ST_P_BATT = 352
# Header config & Part 1 scalars
ST_PFLOOR = 360
ST_PCAP = 368
ST_MINNL = 376
ST_LOCW = 384
ST_TOT_LOAD = 392
ST_PBASE = 400
ST_INV_T = 408
ST_OLS_BETA = 416
ST_OBS_PEAK_NL = 424
ST_TOT_EFF_C = 432
ST_NL_MEAN = 440
ST_IN_YEAR = 448
ST_HAS_BATT = 456

STATE_BYTES = 512


def _add_constants(asm: Arm64Asm) -> None:
    asm.add_f64x2_const("c_zero_2d", 0.0, 0.0)
    asm.add_f64x2_const("c_one_2d", 1.0, 1.0)
    asm.add_f64x2_const("c_neg_big_2d", -1e300, -1e300)
    asm.add_f64x2_const("c_pos_big_2d", 1e300, 1e300)
    asm.add_f64_const("c_zero", 0.0)
    asm.add_f64_const("c_one", 1.0)
    asm.add_f64_const("c_eps12", 1e-12)
    asm.add_f64_const("c_neg_big", -1e300)
    asm.add_f64_const("c_pos_big", 1e300)


def _emit_hsum_2d(asm: Arm64Asm, dd: int, vn: int) -> None:
    """dd = vn.d[0] + vn.d[1]."""
    asm.faddp_d(dd, vn)


def _emit_hmax_2d(asm: Arm64Asm, dd: int, vn: int, tmp: int) -> None:
    """dd = max(vn.d[0], vn.d[1])."""
    asm.ext_v16b(tmp, vn, vn, 8)
    asm.fmax_d(dd, vn, tmp)


def _emit_hmin_2d(asm: Arm64Asm, dd: int, vn: int, tmp: int) -> None:
    """dd = min(vn.d[0], vn.d[1])."""
    asm.ext_v16b(tmp, vn, vn, 8)
    asm.fmin_d(dd, vn, tmp)


def _emit_entry_and_validation(asm: Arm64Asm) -> None:
    asm.label("_main")
    # macOS LC_MAIN entry: x0 = argc, x1 = argv
    asm.cmp_imm(0, 3)
    asm.b_cond("eq", "_argc_ok")
    emit_exit(asm, EXIT_BAD_ARGC)
    asm.label("_argc_ok")

    # Allocate 512-byte persistent state struct at [SP+16..527] so FP = SP + 16 (avoids `mov fp, sp`)
    asm.sub_imm(SP, SP, STATE_BYTES + 16)
    asm.add_imm(FP, SP, 16)

    # Save argv[1] (x19) and argv[2] (out_path)
    asm.ldr(19, 1, 8)   # argv[1] = in_path
    asm.ldr(20, 1, 16)  # argv[2] = out_path
    asm.str(20, FP, ST_OUT_PATH)

    # Read entire input file into private anonymous RAM (eliminates mmap TOCTOU)
    asm.mov(0, 19)
    asm.movz(1, INPUT_HDR_BYTES)
    asm.bl("_read_file_private")
    asm.str(0, FP, ST_IN_BUF)
    asm.str(1, FP, ST_IN_SZ)
    asm.str(2, FP, ST_IN_DEV)
    asm.str(3, FP, ST_IN_INO)
    asm.mov(19, 0)  # x19 = in_buf
    asm.mov(20, 1)  # x20 = in_sz

    # Validate magic == "CURT0001"
    magic_val = struct.unpack("<Q", b"CURT0001")[0]
    asm.ldr(9, 19, 0)
    asm.mov_imm64(10, magic_val)
    asm.cmp(9, 10)
    asm.b_cond("eq", "_magic_ok")
    emit_exit(asm, EXIT_BAD_INPUT)
    asm.label("_magic_ok")

    # Validate version == 1 and flags == 0
    asm.ldr_w(9, 19, 8)
    asm.cmp_imm(9, PROTOCOL_VERSION)
    asm.b_cond("eq", "_ver_ok")
    emit_exit(asm, EXIT_BAD_INPUT)
    asm.label("_ver_ok")
    asm.ldr_w(9, 19, 12)
    asm.cbz(9, "_flags_ok")
    emit_exit(asm, EXIT_BAD_INPUT)
    asm.label("_flags_ok")

    # Load and bounds-check T (n_hours), S (n_scen), B (n_batt)
    asm.ldr_w(21, 19, 16)  # x21 = T
    asm.ldr_w(22, 19, 20)  # x22 = S
    asm.ldr_w(23, 19, 24)  # x23 = B
    asm.ldr_w(9, 19, 28)
    asm.str(9, FP, ST_IN_YEAR)
    asm.ldr_w(9, 19, 32)
    asm.str(9, FP, ST_HAS_BATT)

    asm.cmp_imm(21, MIN_HOURS)
    asm.b_cond("lo", "_bad_inp")
    asm.mov_imm64(9, MAX_HOURS)
    asm.cmp(21, 9)
    asm.b_cond("hi", "_bad_inp")
    asm.cmp_imm(22, 1)
    asm.b_cond("lo", "_bad_inp")
    asm.cmp_imm(22, MAX_SCEN)
    asm.b_cond("hi", "_bad_inp")
    asm.cmp_imm(23, 1)
    asm.b_cond("lo", "_bad_inp")
    asm.mov_imm64(9, MAX_BATT)
    asm.cmp(23, 9)
    asm.b_cond("hi", "_bad_inp")

    asm.str(21, FP, ST_T)
    asm.str(22, FP, ST_S)
    asm.str(23, FP, ST_B)

    # Validate header floats (4 doubles at in_buf + 48): finite + floor <= cap + 0 <= loc_w <= 1
    asm.add_imm(0, 19, 48)
    asm.movz(1, 4)
    asm.bl("_check_f64_finite_in")

    asm.ldr_d(0, 19, 48)  # price_floor
    asm.ldr_d(1, 19, 56)  # price_cap
    asm.ldr_d(2, 19, 64)  # min_net_load_mw
    asm.ldr_d(3, 19, 72)  # curt_local_weight
    asm.str_d(0, FP, ST_PFLOOR)
    asm.str_d(1, FP, ST_PCAP)
    asm.str_d(2, FP, ST_MINNL)
    asm.str_d(3, FP, ST_LOCW)

    asm.fcmp_d(0, 1)
    asm.b_cond("gt", "_bad_inp")
    asm.ldr_d_lit(4, "c_zero")
    asm.ldr_d_lit(5, "c_one")
    asm.fcmp_d(3, 4)
    asm.b_cond("mi", "_bad_inp")
    asm.fcmp_d(3, 5)
    asm.b_cond("gt", "_bad_inp")

    # Verify exact file size == 128 + 80*T + 16*S + 40*B
    asm.movz(9, 80)
    asm.mul(10, 21, 9)
    asm.lsl_imm(11, 22, 4)  # 16*S
    asm.add(10, 10, 11)
    asm.movz(9, 40)
    asm.madd(10, 23, 9, 10)
    asm.add_imm(10, 10, INPUT_HDR_BYTES)
    asm.cmp(20, 10)
    asm.b_cond("ne", "_bad_inp")

    # Compute & store exact pointers to every input array
    asm.add_imm(9, 19, INPUT_HDR_BYTES)
    asm.lsl_imm(10, 21, 3)  # T * 8
    asm.lsl_imm(11, 21, 2)  # T * 4
    asm.lsl_imm(12, 22, 3)  # S * 8
    asm.lsl_imm(13, 23, 3)  # B * 8

    for off_slot in (
        ST_P_LOAD, ST_P_GSOL, ST_P_GWND, ST_P_CSOL, ST_P_CWND,
        ST_P_CLOC, ST_P_CSYS, ST_P_PRICE, ST_P_BOBS,
    ):
        asm.str(9, FP, off_slot)
        asm.add(9, 9, 10)

    asm.str(9, FP, ST_P_HOD)
    asm.add(9, 9, 11)
    asm.str(9, FP, ST_P_MON)
    asm.add(9, 9, 11)

    asm.str(9, FP, ST_P_ASOL)
    asm.add(9, 9, 12)
    asm.str(9, FP, ST_P_AWND)
    asm.add(9, 9, 12)

    for off_slot in (ST_P_PMAX, ST_P_EMAX, ST_P_ETAC, ST_P_ETAD, ST_P_THETA):
        asm.str(9, FP, off_slot)
        asm.add(9, 9, 13)

    # Strict finiteness check on all input FP64 arrays (9*T, 2*S, 5*B)
    asm.ldr(0, FP, ST_P_LOAD)
    asm.movz(9, 9)
    asm.mul(1, 21, 9)
    asm.bl("_check_f64_finite_in")

    asm.ldr(0, FP, ST_P_ASOL)
    asm.lsl_imm(1, 22, 1)
    asm.bl("_check_f64_finite_in")

    asm.ldr(0, FP, ST_P_PMAX)
    asm.movz(9, 5)
    asm.mul(1, 23, 9)
    asm.bl("_check_f64_finite_in")

    # Domain validation: non-negative hourly physical quantities (load..sys_curt = 7*T doubles)
    asm.ldr(9, FP, ST_P_LOAD)
    asm.movz(10, 7)
    asm.mul(11, 21, 10)
    asm.ldr_d_lit(4, "c_zero")
    asm.label("_val_hr_loop")
    asm.cbz(11, "_val_hr_done")
    asm.ldr_d_post(0, 9, 8)
    asm.fcmp_d(0, 4)
    asm.b_cond("mi", "_bad_inp")
    asm.sub_imm(11, 11, 1)
    asm.b("_val_hr_loop")
    asm.label("_val_hr_done")

    # Domain validation: hour_of_day < 24 and month_idx < 12
    asm.ldr(9, FP, ST_P_HOD)
    asm.ldr(10, FP, ST_P_MON)
    asm.mov(11, 21)
    asm.label("_val_idx_loop")
    asm.cbz(11, "_val_idx_done")
    asm.ldr_w_post(12, 9, 4)
    asm.cmp_imm(12, 24)
    asm.b_cond("hs", "_bad_inp")
    asm.ldr_w_post(13, 10, 4)
    asm.cmp_imm(13, 12)
    asm.b_cond("hs", "_bad_inp")
    asm.sub_imm(11, 11, 1)
    asm.b("_val_idx_loop")
    asm.label("_val_idx_done")

    # Domain validation: alpha_solar, alpha_wind >= 0 (2*S doubles)
    asm.ldr(9, FP, ST_P_ASOL)
    asm.lsl_imm(11, 22, 1)
    asm.label("_val_sc_loop")
    asm.cbz(11, "_val_sc_done")
    asm.ldr_d_post(0, 9, 8)
    asm.fcmp_d(0, 4)
    asm.b_cond("mi", "_bad_inp")
    asm.sub_imm(11, 11, 1)
    asm.b("_val_sc_loop")
    asm.label("_val_sc_done")

    # Domain validation: p_max >= 0, e_max >= 0, theta_dis >= 0, 0 < eta_c <= 1, 0 < eta_d <= 1
    asm.ldr(9, FP, ST_P_PMAX)
    asm.ldr(10, FP, ST_P_EMAX)
    asm.ldr(12, FP, ST_P_ETAC)
    asm.ldr(13, FP, ST_P_ETAD)
    asm.ldr(14, FP, ST_P_THETA)
    asm.mov(11, 23)
    asm.ldr_d_lit(5, "c_one")
    asm.label("_val_bt_loop")
    asm.cbz(11, "_val_bt_done")
    asm.ldr_d_post(0, 9, 8)
    asm.fcmp_d(0, 4)
    asm.b_cond("mi", "_bad_inp")
    asm.ldr_d_post(0, 10, 8)
    asm.fcmp_d(0, 4)
    asm.b_cond("mi", "_bad_inp")
    asm.ldr_d_post(0, 14, 8)
    asm.fcmp_d(0, 4)
    asm.b_cond("mi", "_bad_inp")
    asm.ldr_d_post(0, 12, 8)  # eta_c
    asm.fcmp_d(0, 4)
    asm.b_cond("ls", "_bad_inp")  # <= 0
    asm.fcmp_d(0, 5)
    asm.b_cond("gt", "_bad_inp")  # > 1
    asm.ldr_d_post(0, 13, 8)  # eta_d
    asm.fcmp_d(0, 4)
    asm.b_cond("ls", "_bad_inp")
    asm.fcmp_d(0, 5)
    asm.b_cond("gt", "_bad_inp")
    asm.sub_imm(11, 11, 1)
    asm.b("_val_bt_loop")
    asm.label("_val_bt_done")

    # Allocate zero-initialized anonymous output buffer via SYS_mmap
    # out_sz = 1024 + 24*8*8 + 12*8*8 + S*10*8 + B*8*8
    fixed_out = OUTPUT_HDR_BYTES + DIURNAL_HOURS * DIURNAL_COLS * 8 + SEASONAL_MONTHS * SEASONAL_COLS * 8
    asm.movz(9, SCEN_COLS * 8)
    asm.mul(10, 22, 9)
    asm.lsl_imm(11, 23, 6)  # B * 64
    asm.add(10, 10, 11)
    asm.mov_imm64(9, fixed_out)
    asm.add(10, 10, 9)
    asm.str(10, FP, ST_OUT_SZ)
    emit_mmap_anon(asm, 10, 24, err_code=EXIT_MMAP_FAIL)
    asm.str(24, FP, ST_OUT_BUF)

    # Set output section pointers
    asm.add_imm(9, 24, 64)
    asm.str(9, FP, ST_P_SUMM)
    asm.add_imm(9, 24, OUTPUT_HDR_BYTES)
    asm.str(9, FP, ST_P_DIUR)
    asm.add_imm(9, 9, DIURNAL_HOURS * DIURNAL_COLS * 8)
    asm.str(9, FP, ST_P_SEAS)
    asm.add_imm(9, 9, SEASONAL_MONTHS * SEASONAL_COLS * 8)
    asm.str(9, FP, ST_P_SCEN)
    asm.movz(10, SCEN_COLS * 8)
    asm.madd(9, 22, 10, 9)
    asm.str(9, FP, ST_P_BATT)

    # Allocate scratch buffer: (13*T + 2*B + 32) doubles (5 SoA + 5*T hot2 + 3*T hot3 + 2*B inv_eta)
    asm.movz(9, 13 * 8)
    asm.mul(10, 21, 9)
    asm.lsl_imm(11, 23, 4)  # 2*B*8
    asm.add(10, 10, 11)
    asm.add_imm(10, 10, 512)
    emit_mmap_anon(asm, 10, 25, err_code=EXIT_MMAP_FAIL)
    asm.str(25, FP, ST_SCRATCH)

    # Partition scratch pointers (all 16-byte aligned by padding T to even where needed)
    asm.add_imm(10, 21, 1)
    asm.mov_imm64(11, ~1)
    asm.and_r(10, 10, 11)
    asm.lsl_imm(10, 10, 3)  # T_even * 8 (multiple of 16)
    asm.mov(9, 25)
    for off_slot in (ST_P_NL, ST_P_CTOT, ST_P_CEFF, ST_P_SPOT, ST_P_WPOT):
        asm.str(9, FP, off_slot)
        asm.add(9, 9, 10)
    asm.str(9, FP, ST_P_HOT2)
    asm.movz(11, 40)  # 5 doubles = 40 B/hr
    asm.madd(9, 21, 11, 9)
    # 16-byte align
    asm.add_imm(9, 9, 15)
    asm.mov_imm64(11, ~15)
    asm.and_r(9, 9, 11)
    asm.str(9, FP, ST_P_HOT3)
    asm.movz(11, 24)  # 3 doubles = 24 B/hr
    asm.madd(9, 21, 11, 9)
    asm.add_imm(9, 9, 15)
    asm.mov_imm64(11, ~15)
    asm.and_r(9, 9, 11)
    asm.add_imm(12, 23, 1)
    asm.mov_imm64(11, ~1)
    asm.and_r(12, 12, 11)
    asm.lsl_imm(12, 12, 3)  # B_even * 8
    asm.str(9, FP, ST_P_IEC)
    asm.add(9, 9, 12)
    asm.str(9, FP, ST_P_IED)

    asm.b("_start_timer")

    asm.label("_bad_inp")
    emit_exit(asm, EXIT_BAD_INPUT)

    # Read hardware frequency and start cycle counter right before compute begins
    asm.label("_start_timer")
    asm.mrs_cntfrq(9)
    asm.str(9, FP, ST_FREQ)
    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, FP, ST_TSTART)


def _emit_part1_accounting(asm: Arm64Asm) -> None:
    """Part 1: NEON .2d accounting, signed valuation, hot-stream packing, diurnal/seasonal & OLS."""
    # Accumulators in stack frame [SP - 384 .. SP - 1] (24 Q-vectors = 384 B) to stay clean
    # Actually we can keep 22 NEON accumulators LIVE in v0..v21!
    # Wait: let's keep 20 live accumulators in v0..v19 + v20=zero, v21=one, v22=loc_w, v23..v31=temps!
    # We have 27 vector accumulators total, so store 7 rare battery-obs accums on [SP+0..111]
    # and keep the 20 main accounting accums in v0..v19!
    asm.sub_imm(SP, SP, 128)  # [SP+0..111]: 7 Q-accums for battery_obs (chg, dis, chgv, disv, pkd, pkc, reserved)
    asm.ldr_q_lit(20, "c_zero_2d")
    for off in range(0, 112, 16):
        asm.str_q(20, SP, off)

    asm.ldr_q_lit(21, "c_one_2d")
    asm.ldr_d(22, FP, ST_LOCW)
    asm.dup_2d_elem0(22, 22)

    # v0..v19 live accumulators:
    # v0=ld, v1=gs, v2=gw, v3=cs, v4=cw, v5=cl, v6=cy, v7=ce, v8=p, v9=nl,
    # v10=gsp, v11=gwp, v12=vn, v13=vp, v14=vng, v15=mn, v16=mp, v17=nh, v18=ch,
    # v19=pk_nl (init -1e300), [SP+96]=mn_nl (init +1e300)
    for r in range(19):
        asm.eor_v16b(r, r, r)
    asm.ldr_q_lit(19, "c_neg_big_2d")
    asm.ldr_q_lit(23, "c_pos_big_2d")
    asm.str_q(23, SP, 96)  # mn_nl

    # Pointers for NEON 2-wide pass (x0..x17)
    asm.ldr(0, FP, ST_P_LOAD)
    asm.ldr(1, FP, ST_P_GSOL)
    asm.ldr(2, FP, ST_P_GWND)
    asm.ldr(3, FP, ST_P_CSOL)
    asm.ldr(4, FP, ST_P_CWND)
    asm.ldr(5, FP, ST_P_CLOC)
    asm.ldr(6, FP, ST_P_CSYS)
    asm.ldr(7, FP, ST_P_PRICE)
    asm.ldr(8, FP, ST_P_BOBS)
    asm.ldr(9, FP, ST_P_NL)
    asm.ldr(10, FP, ST_P_CTOT)
    asm.ldr(11, FP, ST_P_CEFF)
    asm.ldr(12, FP, ST_P_SPOT)
    asm.ldr(13, FP, ST_P_WPOT)
    asm.ldr(14, FP, ST_P_HOT2)
    asm.ldr(15, FP, ST_P_HOT3)
    asm.ldr(16, FP, ST_T)  # remaining hours

    asm.label("_p1_vloop")
    asm.cmp_imm(16, 2)
    asm.b_cond("lo", "_p1_tail")

    asm.ldr_q_post(23, 0, 16)  # ld
    asm.ldr_q_post(24, 1, 16)  # gs
    asm.ldr_q_post(25, 2, 16)  # gw
    asm.ldr_q_post(26, 3, 16)  # cs
    asm.ldr_q_post(27, 4, 16)  # cw

    # Accumulate ld, gs, gw, cs, cw
    asm.fadd_2d(0, 0, 23)
    asm.fadd_2d(1, 1, 24)
    asm.fadd_2d(2, 2, 25)
    asm.fadd_2d(3, 3, 26)
    asm.fadd_2d(4, 4, 27)

    # s_pot = gs + cs -> v28; w_pot = gw + cw -> v29
    asm.fadd_2d(28, 24, 26)
    asm.fadd_2d(29, 25, 27)
    asm.str_q_post(28, 12, 16)
    asm.str_q_post(29, 13, 16)

    # nl = ld - gs - gw -> v30; c_tot = cs + cw -> v31
    asm.fsub_2d(30, 23, 24)
    asm.fsub_2d(30, 30, 25)
    asm.fadd_2d(31, 26, 27)
    asm.str_q_post(30, 9, 16)
    asm.str_q_post(31, 10, 16)

    asm.fadd_2d(9, 9, 30)      # sum_nl
    asm.fmax_2d(19, 19, 30)    # pk_nl
    asm.ldr_q(26, SP, 96)
    asm.fmin_2d(26, 26, 30)    # mn_nl
    asm.str_q(26, SP, 96)

    # Load price -> v26; accumulate sum_p, sum_gsol_p, sum_gwnd_p, val_net
    asm.ldr_q_post(26, 7, 16)  # pt
    asm.fadd_2d(8, 8, 26)
    asm.fmla_2d(10, 24, 26)    # gsp
    asm.fmla_2d(11, 25, 26)    # gwp
    asm.fmla_2d(12, 26, 31)    # vn = pt * ct

    # Pack hot2 (40 B/hr x 2 hrs = 80 B): (s_pot, w_pot, load, nl, price)
    # Lane 0 -> [x14 + 0..39], Lane 1 -> [x14 + 40..79]
    asm.str_d(28, 14, 0)
    asm.str_d(29, 14, 8)
    asm.str_d(23, 14, 16)
    asm.str_d(30, 14, 24)
    asm.str_d(26, 14, 32)
    asm.ext_v16b(24, 28, 28, 8)
    asm.str_d(24, 14, 40)
    asm.ext_v16b(24, 29, 29, 8)
    asm.str_d(24, 14, 48)
    asm.ext_v16b(24, 23, 23, 8)
    asm.str_d(24, 14, 56)
    asm.ext_v16b(24, 30, 30, 8)
    asm.str_d(24, 14, 64)
    asm.ext_v16b(24, 26, 26, 8)
    asm.str_d(24, 14, 72)
    asm.add_imm(14, 14, 80)

    # Signed price valuation & counts (v26=pt, v31=ct, v20=0, v21=1)
    asm.fmax_2d(24, 26, 20)    # max(pt, 0)
    asm.fmin_2d(25, 26, 20)    # min(pt, 0)
    asm.fmla_2d(13, 24, 31)    # val_pos
    asm.fmla_2d(14, 25, 31)    # val_neg

    asm.fcmgt_2d(24, 20, 26)   # mask: 0 > pt  <=> pt < 0
    asm.orr_v16b(25, 24, 24)
    asm.bsl_16b(25, 31, 20)    # pt<0 ? ct : 0
    asm.fadd_2d(15, 15, 25)    # mwh_neg
    asm.orr_v16b(25, 24, 24)
    asm.bsl_16b(25, 20, 31)    # pt<0 ? 0 : ct
    asm.fadd_2d(16, 16, 25)    # mwh_pos
    asm.bsl_16b(24, 21, 20)    # pt<0 ? 1 : 0
    asm.fadd_2d(17, 17, 24)    # neg_hrs

    asm.fcmgt_2d(24, 31, 20)   # ct > 0
    asm.bsl_16b(24, 21, 20)
    asm.fadd_2d(18, 18, 24)    # curt_hrs

    # Load local_curt -> v24, system_curt -> v25; c_eff = cy + loc_w * cl -> v27
    asm.ldr_q_post(24, 5, 16)
    asm.ldr_q_post(25, 6, 16)
    asm.fadd_2d(5, 5, 24)
    asm.fadd_2d(6, 6, 25)
    asm.orr_v16b(27, 25, 25)
    asm.fmla_2d(27, 22, 24)    # ce
    asm.fadd_2d(7, 7, 27)
    asm.str_q_post(27, 11, 16)

    # Pack hot3 (24 B/hr x 2 hrs = 48 B): (c_eff, nl, price)
    asm.str_d(27, 15, 0)
    asm.str_d(30, 15, 8)
    asm.str_d(26, 15, 16)
    asm.ext_v16b(24, 27, 27, 8)
    asm.str_d(24, 15, 24)
    asm.ext_v16b(24, 30, 30, 8)
    asm.str_d(24, 15, 32)
    asm.ext_v16b(24, 26, 26, 8)
    asm.str_d(24, 15, 40)
    asm.add_imm(15, 15, 48)

    # Observed battery stats (v26 still holds pt!)
    asm.ldr_q_post(24, 8, 16)  # bo
    asm.fmax_2d(25, 24, 20)    # bdis = max(bo, 0)
    asm.fneg_2d(27, 24)
    asm.fmax_2d(27, 27, 20)    # bchg = max(-bo, 0)
    asm.ldp_q(28, 29, SP, 0)   # chg, dis
    asm.fadd_2d(28, 28, 27)
    asm.fadd_2d(29, 29, 25)
    asm.stp_q(28, 29, SP, 0)
    asm.ldp_q(28, 29, SP, 32)  # chgv, disv
    asm.fmla_2d(28, 27, 26)
    asm.fmla_2d(29, 25, 26)
    asm.stp_q(28, 29, SP, 32)
    asm.ldp_q(28, 29, SP, 64)  # pkd, pkc
    asm.fmax_2d(28, 28, 25)
    asm.fmax_2d(29, 29, 27)
    asm.stp_q(28, 29, SP, 64)

    asm.sub_imm(16, 16, 2)
    asm.b("_p1_vloop")

    # Reduce 2-lane vector accumulators to scalar BEFORE odd-T scalar tail
    # (on ARM64, scalar `fadd dN, ...` zeroes lane 1 of vN!)
    asm.label("_p1_tail")
    for r in range(19):
        _emit_hsum_2d(asm, r, r)
    _emit_hmax_2d(asm, 19, 19, 28)  # d19 = obs_peak_nl
    asm.ldr_q(23, SP, 96)
    _emit_hmin_2d(asm, 23, 23, 28)  # d23 = obs_min_nl
    asm.str_d(23, SP, 96)
    asm.ldp_q(24, 25, SP, 0)
    _emit_hsum_2d(asm, 24, 24)
    _emit_hsum_2d(asm, 25, 25)
    asm.str_d(24, SP, 0)
    asm.str_d(25, SP, 16)
    asm.ldp_q(24, 25, SP, 32)
    _emit_hsum_2d(asm, 24, 24)
    _emit_hsum_2d(asm, 25, 25)
    asm.str_d(24, SP, 32)
    asm.str_d(25, SP, 48)
    asm.ldp_q(24, 25, SP, 64)
    _emit_hmax_2d(asm, 24, 24, 28)
    _emit_hmax_2d(asm, 25, 25, 28)
    asm.str_d(24, SP, 64)
    asm.str_d(25, SP, 80)

    # Scalar tail (at most 1 hour if T is odd)
    asm.cbz(16, "_p1_reduce")
    asm.ldr_d_post(23, 0, 8)  # ld
    asm.ldr_d_post(24, 1, 8)  # gs
    asm.ldr_d_post(25, 2, 8)  # gw
    asm.ldr_d_post(26, 3, 8)  # cs
    asm.ldr_d_post(27, 4, 8)  # cw
    asm.fadd_d(0, 0, 23)
    asm.fadd_d(1, 1, 24)
    asm.fadd_d(2, 2, 25)
    asm.fadd_d(3, 3, 26)
    asm.fadd_d(4, 4, 27)
    asm.fadd_d(28, 24, 26)
    asm.fadd_d(29, 25, 27)
    asm.str_d_post(28, 12, 8)
    asm.str_d_post(29, 13, 8)
    asm.fsub_d(30, 23, 24)
    asm.fsub_d(30, 30, 25)
    asm.fadd_d(31, 26, 27)
    asm.str_d_post(30, 9, 8)
    asm.str_d_post(31, 10, 8)
    asm.fadd_d(9, 9, 30)
    asm.fmax_d(19, 19, 30)
    asm.ldr_d(26, SP, 96)
    asm.fmin_d(26, 26, 30)
    asm.str_d(26, SP, 96)

    asm.ldr_d_post(26, 7, 8)  # pt
    asm.fadd_d(8, 8, 26)
    asm.fmadd_d(10, 24, 26, 10)
    asm.fmadd_d(11, 25, 26, 11)
    asm.fmadd_d(12, 26, 31, 12)

    # hot2 scalar
    asm.str_d(28, 14, 0)
    asm.str_d(29, 14, 8)
    asm.str_d(23, 14, 16)
    asm.str_d(30, 14, 24)
    asm.str_d(26, 14, 32)

    asm.fcmp_d(26, 20)
    asm.b_cond("mi", "_p1_tail_neg")
    asm.fmadd_d(13, 26, 31, 13)
    asm.fadd_d(16, 16, 31)
    asm.b("_p1_tail_p_done")
    asm.label("_p1_tail_neg")
    asm.fmadd_d(14, 26, 31, 14)
    asm.fadd_d(15, 15, 31)
    asm.fadd_d(17, 17, 21)
    asm.label("_p1_tail_p_done")

    asm.fcmp_d(31, 20)
    asm.b_cond("ls", "_p1_tail_c_done")
    asm.fadd_d(18, 18, 21)
    asm.label("_p1_tail_c_done")

    asm.ldr_d_post(24, 5, 8)  # cl
    asm.ldr_d_post(25, 6, 8)  # cy
    asm.fadd_d(5, 5, 24)
    asm.fadd_d(6, 6, 25)
    asm.fmadd_d(27, 22, 24, 25)
    asm.fadd_d(7, 7, 27)
    asm.str_d_post(27, 11, 8)

    # hot3 scalar
    asm.str_d(27, 15, 0)
    asm.str_d(30, 15, 8)
    asm.str_d(26, 15, 16)

    asm.ldr_d_post(24, 8, 8)  # bo
    asm.fmax_d(25, 24, 20)
    asm.fneg_d(27, 24)
    asm.fmax_d(27, 27, 20)
    asm.ldr_d(28, SP, 0)
    asm.fadd_d(28, 28, 27)
    asm.str_d(28, SP, 0)
    asm.ldr_d(29, SP, 16)
    asm.fadd_d(29, 29, 25)
    asm.str_d(29, SP, 16)
    asm.ldr_d(28, SP, 32)
    asm.fmadd_d(28, 27, 26, 28)
    asm.str_d(28, SP, 32)
    asm.ldr_d(29, SP, 48)
    asm.fmadd_d(29, 25, 26, 29)
    asm.str_d(29, SP, 48)
    asm.ldr_d(28, SP, 64)
    asm.fmax_d(28, 28, 25)
    asm.str_d(28, SP, 64)
    asm.ldr_d(29, SP, 80)
    asm.fmax_d(29, 29, 27)
    asm.str_d(29, SP, 80)

    # Store reduced scalars d0..d19 + stack battery accums into summary[0..36]
    asm.label("_p1_reduce")
    asm.ldr(19, FP, ST_P_SUMM)  # x19 = summary pointer
    asm.ldr_d(23, SP, 96)       # d23 = obs_min_nl

    # Store base totals into summary
    asm.str_d(0, 19, 0 * 8)    # tot_load
    asm.str_d(0, FP, ST_TOT_LOAD)
    asm.str_d(1, 19, 1 * 8)    # tot_sol_g
    asm.str_d(2, 19, 2 * 8)    # tot_wnd_g
    asm.str_d(3, 19, 3 * 8)    # tot_sol_c
    asm.str_d(4, 19, 4 * 8)    # tot_wnd_c
    asm.fadd_d(24, 3, 4)       # d24 = tot_c
    asm.str_d(24, 19, 5 * 8)
    asm.str_d(5, 19, 6 * 8)    # tot_loc_c
    asm.str_d(6, 19, 7 * 8)    # tot_sys_c
    asm.str_d(7, 19, 36 * 8)   # tot_eff_c
    asm.str_d(7, FP, ST_TOT_EFF_C)

    # Rates (safe divide against 0)
    asm.ldr_d_lit(20, "c_zero")
    # [8] solar_curt_rate = cs / (gs + cs)
    asm.fadd_d(25, 1, 3)
    asm.fmov_d(26, 20)
    asm.fcmp_d(25, 20)
    asm.b_cond("ls", "_r_sol_z")
    asm.fdiv_d(26, 3, 25)
    asm.label("_r_sol_z")
    asm.str_d(26, 19, 8 * 8)

    # [9] wind_curt_rate = cw / (gw + cw)
    asm.fadd_d(25, 2, 4)
    asm.fmov_d(26, 20)
    asm.fcmp_d(25, 20)
    asm.b_cond("ls", "_r_wnd_z")
    asm.fdiv_d(26, 4, 25)
    asm.label("_r_wnd_z")
    asm.str_d(26, 19, 9 * 8)

    # [10] total_curt_rate = tot_c / (gs + gw + tot_c)
    asm.fadd_d(25, 1, 2)
    asm.fadd_d(25, 25, 24)
    asm.fmov_d(26, 20)
    asm.fcmp_d(25, 20)
    asm.b_cond("ls", "_r_tot_z")
    asm.fdiv_d(26, 24, 25)
    asm.label("_r_tot_z")
    asm.str_d(26, 19, 10 * 8)

    # [11] local_curt_share, [12] system_curt_share
    asm.fmov_d(26, 20)
    asm.fmov_d(27, 20)
    asm.fcmp_d(24, 20)
    asm.b_cond("ls", "_r_sh_z")
    asm.fdiv_d(26, 5, 24)
    asm.fdiv_d(27, 6, 24)
    asm.label("_r_sh_z")
    asm.str_d(26, 19, 11 * 8)
    asm.str_d(27, 19, 12 * 8)

    # inv_T, p_base, nl_mean
    asm.ldr(9, FP, ST_T)
    asm.ucvtf_d_x(25, 9)
    asm.ldr_d_lit(21, "c_one")
    asm.fdiv_d(25, 21, 25)     # d25 = inv_T
    asm.str_d(25, FP, ST_INV_T)
    asm.fmul_d(26, 8, 25)      # d26 = p_base
    asm.str_d(26, FP, ST_PBASE)
    asm.str_d(26, 19, 13 * 8)
    asm.fmul_d(27, 9, 25)      # d27 = nl_mean
    asm.str_d(27, FP, ST_NL_MEAN)

    # [14] p_cap_sol, [15] p_cap_wnd
    asm.fmov_d(28, 20)
    asm.fcmp_d(1, 20)
    asm.b_cond("ls", "_pc_s_z")
    asm.fdiv_d(28, 10, 1)
    asm.label("_pc_s_z")
    asm.str_d(28, 19, 14 * 8)

    asm.fmov_d(29, 20)
    asm.fcmp_d(2, 20)
    asm.b_cond("ls", "_pc_w_z")
    asm.fdiv_d(29, 11, 2)
    asm.label("_pc_w_z")
    asm.str_d(29, 19, 15 * 8)

    # [16] vf_sol, [17] vf_wnd
    asm.fmov_d(30, 20)
    asm.fmov_d(31, 20)
    asm.fcmp_d(26, 20)
    asm.b_cond("eq", "_vf_z")
    asm.fdiv_d(30, 28, 26)
    asm.fdiv_d(31, 29, 26)
    asm.label("_vf_z")
    asm.str_d(30, 19, 16 * 8)
    asm.str_d(31, 19, 17 * 8)

    # [18..26] valuation & extrema
    asm.str_d(12, 19, 18 * 8)  # val_net
    asm.str_d(13, 19, 19 * 8)  # val_pos
    asm.str_d(14, 19, 20 * 8)  # val_neg
    asm.str_d(15, 19, 21 * 8)  # mwh_neg
    asm.str_d(16, 19, 22 * 8)  # mwh_pos
    asm.str_d(17, 19, 23 * 8)  # neg_hrs
    asm.str_d(18, 19, 24 * 8)  # curt_hrs
    asm.str_d(19, 19, 25 * 8)  # obs_peak_nl
    asm.str_d(19, FP, ST_OBS_PEAK_NL)
    asm.str_d(23, 19, 26 * 8)  # obs_min_nl

    # [30..35] battery_obs stats (already horizontally reduced to scalar in SP slots)
    asm.ldr_d(0, SP, 0)     # chg
    asm.ldr_d(1, SP, 16)    # dis
    asm.ldr_d(2, SP, 32)    # chgv
    asm.ldr_d(3, SP, 48)    # disv
    asm.ldr_d(4, SP, 64)    # pkd
    asm.ldr_d(5, SP, 80)    # pkc
    asm.str_d(0, 19, 30 * 8)
    asm.str_d(1, 19, 31 * 8)
    asm.fmov_d(28, 20)
    asm.fcmp_d(0, 20)
    asm.b_cond("ls", "_bc_p_z")
    asm.fdiv_d(28, 2, 0)
    asm.label("_bc_p_z")
    asm.str_d(28, 19, 32 * 8)
    asm.fmov_d(29, 20)
    asm.fcmp_d(1, 20)
    asm.b_cond("ls", "_bd_p_z")
    asm.fdiv_d(29, 3, 1)
    asm.label("_bd_p_z")
    asm.str_d(29, 19, 33 * 8)
    asm.str_d(4, 19, 34 * 8)
    asm.str_d(5, 19, 35 * 8)

    asm.add_imm(SP, SP, 128)  # free Part 1 scratch frame

    # ---- Pass 1B: Diurnal (24h), Seasonal (12m), and Observed 3-hour Ramp ----
    asm.ldr(0, FP, ST_P_GSOL)
    asm.ldr(1, FP, ST_P_GWND)
    asm.ldr(2, FP, ST_P_CSOL)
    asm.ldr(3, FP, ST_P_CWND)
    asm.ldr(4, FP, ST_P_CLOC)
    asm.ldr(5, FP, ST_P_CSYS)
    asm.ldr(6, FP, ST_P_NL)
    asm.ldr(7, FP, ST_P_PRICE)
    asm.ldr(8, FP, ST_P_BOBS)
    asm.ldr(9, FP, ST_P_CTOT)
    asm.ldr(10, FP, ST_P_HOD)
    asm.ldr(11, FP, ST_P_MON)
    asm.ldr(12, FP, ST_P_DIUR)
    asm.ldr(13, FP, ST_P_SEAS)
    asm.ldr(14, FP, ST_T)
    asm.movz(15, 0)  # t = 0
    asm.ldr_d_lit(10, "c_zero")  # d10 = obs_max_ramp3
    asm.ldr_d_lit(11, "c_zero")  # d11 = 0.0
    asm.ldr_d_lit(12, "c_one")   # d12 = 1.0

    asm.label("_p1b_loop")
    asm.cmp(15, 14)
    asm.b_cond("hs", "_p1b_done")

    asm.ldr_d_reg_lsl3(0, 0, 15)  # gs
    asm.ldr_d_reg_lsl3(1, 1, 15)  # gw
    asm.ldr_d_reg_lsl3(2, 2, 15)  # cs
    asm.ldr_d_reg_lsl3(3, 3, 15)  # cw
    asm.ldr_d_reg_lsl3(4, 6, 15)  # nl
    asm.ldr_d_reg_lsl3(5, 7, 15)  # pt
    asm.ldr_d_reg_lsl3(6, 8, 15)  # bo

    # Observed 3-hour ramp for t >= 3
    asm.cmp_imm(15, 3)
    asm.b_cond("lo", "_p1b_no_r3")
    asm.sub_imm(16, 15, 3)
    asm.ldr_d_reg_lsl3(7, 6, 16)
    asm.fsub_d(7, 4, 7)
    asm.fmax_d(10, 10, 7)
    asm.label("_p1b_no_r3")

    # Diurnal[hod[t]] (stride 8 doubles = 64 bytes = lsl #6)
    asm.ldr_w_reg_lsl2(16, 10, 15)
    asm.add(16, 12, 16, shift_lsl=6)
    for idx_c, d_src in ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 12)):
        asm.ldr_d(13, 16, idx_c * 8)
        asm.fadd_d(13, 13, d_src)
        asm.str_d(13, 16, idx_c * 8)

    # Seasonal[mon[t]] (stride 8 doubles = 64 bytes = lsl #6)
    asm.ldr_w_reg_lsl2(16, 11, 15)
    asm.add(16, 13, 16, shift_lsl=6)
    asm.ldr_d_reg_lsl3(7, 4, 15)  # cl
    asm.ldr_d_reg_lsl3(8, 5, 15)  # cy
    asm.ldr_d_reg_lsl3(9, 9, 15)  # ct
    for idx_c, d_src in ((0, 0), (1, 1), (2, 2), (3, 3), (4, 7), (5, 8)):
        asm.ldr_d(13, 16, idx_c * 8)
        asm.fadd_d(13, 13, d_src)
        asm.str_d(13, 16, idx_c * 8)
    asm.ldr_d(13, 16, 6 * 8)
    asm.fmadd_d(13, 5, 9, 13)     # pt * ct
    asm.str_d(13, 16, 6 * 8)
    asm.fcmp_d(5, 11)
    asm.b_cond("ge", "_p1b_not_neg")
    asm.ldr_d(13, 16, 7 * 8)
    asm.fadd_d(13, 13, 9)
    asm.str_d(13, 16, 7 * 8)
    asm.label("_p1b_not_neg")

    asm.add_imm(15, 15, 1)
    asm.b("_p1b_loop")
    asm.label("_p1b_done")

    asm.ldr(19, FP, ST_P_SUMM)
    asm.str_d(10, 19, 27 * 8)  # obs_max_ramp_3h_mw

    # Normalize diurnal means (cols 4, 5, 6 divided by col 7 count)
    asm.movz(15, 0)
    asm.label("_p1b_norm_loop")
    asm.cmp_imm(15, DIURNAL_HOURS)
    asm.b_cond("hs", "_p1b_norm_done")
    asm.add(16, 12, 15, shift_lsl=6)
    asm.ldr_d(0, 16, 7 * 8)
    asm.fcmp_d(0, 11)
    asm.b_cond("ls", "_p1b_norm_next")
    asm.fdiv_d(1, 12, 0)
    for col_i in (4, 5, 6):
        asm.ldr_d(2, 16, col_i * 8)
        asm.fmul_d(2, 2, 1)
        asm.str_d(2, 16, col_i * 8)
    asm.label("_p1b_norm_next")
    asm.add_imm(15, 15, 1)
    asm.b("_p1b_norm_loop")
    asm.label("_p1b_norm_done")

    # ---- Pass 1C: Centered Two-Pass OLS Merit-Order Slope in 4-Wide NEON (2x .2d = 4 hrs/iter) ----
    asm.ldr(0, FP, ST_P_NL)
    asm.ldr(1, FP, ST_P_PRICE)
    asm.ldr(2, FP, ST_T)
    asm.ldr_d(20, FP, ST_NL_MEAN)
    asm.dup_2d_elem0(20, 20)
    asm.ldr_d(21, FP, ST_PBASE)
    asm.dup_2d_elem0(21, 21)

    for r in range(6):
        asm.eor_v16b(r, r, r)  # v0,v1=s_nn; v2,v3=s_np; v4,v5=s_pp

    asm.label("_ols_loop4")
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", "_ols_tail")
    asm.ldp_q_post(10, 11, 0, 32)
    asm.ldp_q_post(12, 13, 1, 32)
    asm.fsub_2d(10, 10, 20)
    asm.fsub_2d(11, 11, 20)
    asm.fsub_2d(12, 12, 21)
    asm.fsub_2d(13, 13, 21)
    asm.fmla_2d(0, 10, 10)
    asm.fmla_2d(1, 11, 11)
    asm.fmla_2d(2, 10, 12)
    asm.fmla_2d(3, 11, 13)
    asm.fmla_2d(4, 12, 12)
    asm.fmla_2d(5, 13, 13)
    asm.sub_imm(2, 2, 4)
    asm.b("_ols_loop4")

    asm.label("_ols_tail")
    asm.fadd_2d(0, 0, 1)
    asm.fadd_2d(2, 2, 3)
    asm.fadd_2d(4, 4, 5)
    _emit_hsum_2d(asm, 0, 0)
    _emit_hsum_2d(asm, 2, 2)
    _emit_hsum_2d(asm, 4, 4)

    asm.label("_ols_scalar")
    asm.cbz(2, "_ols_done")
    asm.ldr_d_post(10, 0, 8)
    asm.ldr_d_post(12, 1, 8)
    asm.fsub_d(10, 10, 20)
    asm.fsub_d(12, 12, 21)
    asm.fmadd_d(0, 10, 10, 0)
    asm.fmadd_d(2, 10, 12, 2)
    asm.fmadd_d(4, 12, 12, 4)
    asm.sub_imm(2, 2, 1)
    asm.b("_ols_scalar")

    asm.label("_ols_done")
    asm.ldr_d_lit(6, "c_eps12")
    asm.ldr_d_lit(7, "c_zero")
    asm.fmov_d(8, 7)  # ols_beta = 0
    asm.fmov_d(9, 7)  # ols_r2 = 0
    asm.fcmp_d(0, 6)
    asm.b_cond("ls", "_ols_store")
    asm.fdiv_d(8, 2, 0)
    asm.fcmp_d(4, 6)
    asm.b_cond("ls", "_ols_store")
    asm.fmul_d(10, 2, 2)
    asm.fmul_d(11, 0, 4)
    asm.fdiv_d(9, 10, 11)
    asm.label("_ols_store")
    asm.ldr(19, FP, ST_P_SUMM)
    asm.str_d(8, 19, 28 * 8)
    asm.str_d(9, 19, 29 * 8)
    asm.str_d(8, FP, ST_OLS_BETA)


def _emit_part2_vre_sweep(asm: Arm64Asm) -> None:
    """Part 2: Fused 4-scenario (2x .2d) zero-spill NEON Hirth (2013) VRE sweep."""
    # 128-byte ring buffer at [SP+16..143] holds 4 slots of 2 Q-vectors (r_cl[0], r_cl[1]);
    # x7 = SP + 16 avoids any `add xN, sp, xM` (reg-31 = XZR) or `mov xN, sp` alias!
    asm.sub_imm(SP, SP, 208)
    asm.add_imm(7, SP, 16)

    asm.ldr(19, FP, ST_P_ASOL)
    asm.ldr(20, FP, ST_P_AWND)
    asm.ldr(21, FP, ST_P_SCEN)
    asm.ldr(22, FP, ST_S)
    asm.movz(23, 0)  # k = 0

    # Constant vectors in v20..v25 (persist across all scenario tiles!)
    asm.ldr_q_lit(20, "c_zero_2d")
    asm.ldr_q_lit(21, "c_one_2d")
    asm.ldr_d(22, FP, ST_MINNL)
    asm.dup_2d_elem0(22, 22)
    asm.ldr_d(23, FP, ST_OLS_BETA)
    asm.dup_2d_elem0(23, 23)
    asm.ldr_d(24, FP, ST_PFLOOR)
    asm.dup_2d_elem0(24, 24)
    asm.ldr_d(25, FP, ST_PCAP)
    asm.dup_2d_elem0(25, 25)

    asm.label("_p2_tile4")
    asm.sub(9, 22, 23)
    asm.cmp_imm(9, 4)
    asm.b_cond("lo", "_p2_tail")

    # Load 4 scenarios (2x .2d): v16,v17 = alpha_solar; v18,v19 = alpha_wind
    asm.add(9, 19, 23, shift_lsl=3)
    asm.ldp_q(16, 17, 9, 0)
    asm.add(9, 20, 23, shift_lsl=3)
    asm.ldp_q(18, 19, 9, 0)

    # Zero 16 accumulators v0..v15 (sv0..1, sd0..1, su0..1, zc0..1, f0..1, a0..1, pa0..1, r3_0..1)
    for r in range(16):
        asm.eor_v16b(r, r, r)

    asm.ldr(0, FP, ST_P_HOT2)  # 40 B/hr: [0]=s_pot, [8]=w_pot, [16]=load, [24]=nl, [32]=price
    asm.ldr(1, FP, ST_T)
    asm.movz(2, 0)  # t = 0

    asm.label("_p2_hr_loop")
    asm.cmp(2, 1)
    asm.b_cond("hs", "_p2_hr_done")

    # Load (s_pot, w_pot) -> v26, v27; compute v = as*s_pot + aw*w_pot -> v28, v29
    asm.ldp_d(26, 27, 0, 0)
    asm.dup_2d_elem0(26, 26)
    asm.dup_2d_elem0(27, 27)
    asm.fmul_2d(28, 16, 26)
    asm.fmul_2d(29, 17, 26)
    asm.fmla_2d(28, 18, 27)
    asm.fmla_2d(29, 19, 27)

    # sv += v
    asm.fadd_2d(0, 0, 28)
    asm.fadd_2d(1, 1, 29)

    # Load (load, nl) -> v26, v27; r_raw = load - v -> v30, v31
    asm.ldp_d(26, 27, 0, 16)
    asm.dup_2d_elem0(26, 26)
    asm.dup_2d_elem0(27, 27)
    asm.fsub_2d(30, 26, 28)
    asm.fsub_2d(31, 26, 29)

    # u = max(min_nl - r_raw, 0) -> v26 (lane 0-1), reuse v26/v27 carefully:
    # Save nl in stack? No! We can compute u0->v26, r_cl0->v30, d0->v28 first, OR keep nl at [x0+24]!
    # Even better: load nl later right before beta*(r_cl - nl) so v27 is FREE right now!
    asm.fsub_2d(26, 22, 30)   # min_nl - r_raw0
    asm.fsub_2d(27, 22, 31)   # min_nl - r_raw1
    asm.fmax_2d(26, 26, 20)   # u0
    asm.fmax_2d(27, 27, 20)   # u1
    asm.fadd_2d(4, 4, 26)     # su0
    asm.fadd_2d(5, 5, 27)     # su1

    # r_cl = r_raw + u -> v30, v31; d = max(v - u, 0) -> v28, v29
    asm.fadd_2d(30, 30, 26)   # r_cl0
    asm.fadd_2d(31, 31, 27)   # r_cl1
    asm.fsub_2d(28, 28, 26)
    asm.fsub_2d(29, 29, 27)
    asm.fmax_2d(28, 28, 20)   # d0
    asm.fmax_2d(29, 29, 20)   # d1
    asm.fadd_2d(2, 2, 28)     # sd0
    asm.fadd_2d(3, 3, 29)     # sd1

    # zc += (u <= 0 ? 1 : 0)  <=> (0 >= u)
    asm.fcmge_2d(26, 20, 26)
    asm.fcmge_2d(27, 20, 27)
    asm.bsl_16b(26, 21, 20)
    asm.bsl_16b(27, 21, 20)
    asm.fadd_2d(6, 6, 26)
    asm.fadd_2d(7, 7, 27)

    # Ring buffer 3-hour ramp: slot_cur = (t & 3) * 32
    asm.movz(3, 3)
    asm.and_r(4, 2, 3)
    asm.lsl_imm(4, 4, 5)  # slot_cur bytes (0, 32, 64, 96)
    asm.cmp_imm(2, 3)
    asm.b_cond("lo", "_p2_ring_store")
    # slot_prev = ((t - 3) & 3) * 32 == ((t + 1) & 3) * 32!
    asm.add_imm(5, 2, 1)
    asm.and_r(5, 5, 3)
    asm.lsl_imm(5, 5, 5)
    asm.add(6, 7, 5)
    asm.ldp_q(26, 27, 6, 0)   # r_cl[t-3]
    asm.fsub_2d(26, 30, 26)
    asm.fsub_2d(27, 31, 27)
    asm.fmax_2d(14, 14, 26)   # max_r3_0
    asm.fmax_2d(15, 15, 27)   # max_r3_1

    asm.label("_p2_ring_store")
    asm.add(6, 7, 4)
    asm.stp_q(30, 31, 6, 0)

    # Load (nl, price) from [x0 + 24], advance x0 by 40
    asm.ldp_d(26, 27, 0, 24)
    asm.add_imm(0, 0, 40)
    asm.dup_2d_elem0(26, 26)  # nl
    asm.dup_2d_elem0(27, 27)  # pt

    # sdp_fix += d * pt
    asm.fmla_2d(8, 28, 27)
    asm.fmla_2d(9, 29, 27)

    # p_adj = clip(pt + beta * (r_cl - nl), p_floor, p_cap)
    asm.fsub_2d(30, 30, 26)   # r_cl0 - nl
    asm.fsub_2d(31, 31, 26)   # r_cl1 - nl
    asm.orr_v16b(26, 27, 27)  # pt copy
    asm.fmla_2d(26, 23, 30)   # pt + beta*(r_cl0 - nl)
    asm.fmla_2d(27, 23, 31)   # pt + beta*(r_cl1 - nl)
    asm.fmax_2d(26, 26, 24)
    asm.fmax_2d(27, 27, 24)
    asm.fmin_2d(26, 26, 25)
    asm.fmin_2d(27, 27, 25)

    asm.fadd_2d(12, 12, 26)   # sp_adj0
    asm.fadd_2d(13, 13, 27)   # sp_adj1
    asm.fmla_2d(10, 28, 26)   # sdp_adj0
    asm.fmla_2d(11, 29, 27)   # sdp_adj1

    asm.add_imm(2, 2, 1)
    asm.b("_p2_hr_loop")

    # Store 4 scenario outputs (each 10 doubles = 80 B)
    asm.label("_p2_hr_done")
    # Dump 8 pairs of vectors to stack [SP+0..255]? We have 192 B, let's do 2 lanes at a time or unpack directly!
    # Unpack directly for pairs (0,1) then (2,3) using lane extraction!
    # Store v0..v15 into [SP+0..127] (first 8 vectors? No, 16 vectors = 256 B; let's just process group 0 (even regs) then group 1 (odd regs)!)
    # Even cleaner: store even regs (v0,v2,v4,v6,v8,v10,v12,v14) = 128 B at [SP+0..127] and write 2 scenarios,
    # then store odd regs (v1,v3,v5,v7,v9,v11,v13,v15) = 128 B at [SP+0..127] and write next 2 scenarios!
    for grp in (0, 1):
        for idx_v, reg in enumerate((0 + grp, 2 + grp, 4 + grp, 6 + grp, 8 + grp, 10 + grp, 12 + grp, 14 + grp)):
            asm.str_q(reg, SP, idx_v * 16)
        # Write 2 lanes (lane = 0, 1)
        for lane in (0, 1):
            off_l = lane * 8
            # Compute output pointer: scen_out + (k + grp*2 + lane) * 80
            asm.add_imm(9, 23, grp * 2 + lane)
            asm.movz(10, SCEN_COLS * 8)
            asm.madd(9, 9, 10, 21)

            asm.ldr_d(26, SP, 0 * 16 + off_l)  # sv
            asm.ldr_d(27, SP, 1 * 16 + off_l)  # sd
            asm.ldr_d(28, SP, 2 * 16 + off_l)  # su
            asm.ldr_d(29, SP, 3 * 16 + off_l)  # zc
            asm.ldr_d(30, SP, 7 * 16 + off_l)  # max_r3
            asm.str_d(26, 9, 0 * 8)
            asm.str_d(27, 9, 1 * 8)
            asm.str_d(28, 9, 2 * 8)

            # curt_rate = su / sv
            asm.fmov_d(31, 20)
            asm.fcmp_d(26, 20)
            lbl_cr = f"_p2_cr_{grp}_{lane}"
            asm.b_cond("ls", lbl_cr)
            asm.fdiv_d(31, 28, 26)
            asm.label(lbl_cr)
            asm.str_d(31, 9, 3 * 8)

            # pen_share = sd / tot_load
            asm.ldr_d(26, FP, ST_TOT_LOAD)
            asm.fmov_d(31, 20)
            asm.fcmp_d(26, 20)
            lbl_ps = f"_p2_ps_{grp}_{lane}"
            asm.b_cond("ls", lbl_ps)
            asm.fdiv_d(31, 27, 26)
            asm.label(lbl_ps)
            asm.str_d(31, 9, 4 * 8)

            # zero_curt_hour_share = zc * inv_T
            asm.ldr_d(26, FP, ST_INV_T)
            asm.fmul_d(31, 29, 26)
            asm.str_d(31, 9, 5 * 8)
            asm.str_d(30, 9, 6 * 8)  # max_ramp_3h_mw

            # cap_fix = sdp_fix / sd; vf_fixed = cap_fix / p_base
            asm.ldr_d(28, SP, 4 * 16 + off_l)  # sdp_fix
            asm.fmov_d(29, 20)
            asm.fcmp_d(27, 20)
            lbl_cf = f"_p2_cf_{grp}_{lane}"
            asm.b_cond("ls", lbl_cf)
            asm.fdiv_d(29, 28, 27)
            asm.label(lbl_cf)
            asm.str_d(29, 9, 7 * 8)

            asm.ldr_d(30, FP, ST_PBASE)
            asm.fmov_d(31, 20)
            asm.fcmp_d(30, 20)
            lbl_vff = f"_p2_vff_{grp}_{lane}"
            asm.b_cond("eq", lbl_vff)
            asm.fdiv_d(31, 29, 30)
            asm.label(lbl_vff)
            asm.str_d(31, 9, 8 * 8)

            # vf_merit_adj = (sdp_adj / sd) / (sp_adj * inv_T)
            asm.ldr_d(28, SP, 5 * 16 + off_l)  # sdp_adj
            asm.ldr_d(29, SP, 6 * 16 + off_l)  # sp_adj
            asm.fmul_d(29, 29, 26)             # pb_adj = sp_adj * inv_T
            asm.fmov_d(31, 20)
            asm.fcmp_d(27, 20)
            lbl_vfa = f"_p2_vfa_{grp}_{lane}"
            asm.b_cond("ls", lbl_vfa)
            asm.fcmp_d(29, 20)
            asm.b_cond("eq", lbl_vfa)
            asm.fdiv_d(30, 28, 27)
            asm.fdiv_d(31, 30, 29)
            asm.label(lbl_vfa)
            asm.str_d(31, 9, 9 * 8)

    asm.add_imm(23, 23, 4)
    asm.b("_p2_tile4")

    # Scalar tail for remaining S % 4 scenarios
    asm.label("_p2_tail")
    asm.cmp(23, 22)
    asm.b_cond("hs", "_p2_done")

    asm.ldr_d_reg_lsl3(16, 19, 23)  # as
    asm.ldr_d_reg_lsl3(18, 20, 23)  # aw
    for r in range(8):
        asm.fmov_d(r, 20)  # d0=sv, d1=sd, d2=su, d3=zc, d4=f, d5=a, d6=pa, d7=max_r3
    asm.ldr(0, FP, ST_P_HOT2)
    asm.ldr(1, FP, ST_T)
    asm.movz(2, 0)

    asm.label("_p2_t_loop")
    asm.cmp(2, 1)
    asm.b_cond("hs", "_p2_t_store")
    asm.ldp_d(8, 9, 0, 0)      # s_pot, w_pot
    asm.fmul_d(10, 16, 8)
    asm.fmadd_d(10, 18, 9, 10)  # v
    asm.fadd_d(0, 0, 10)
    asm.ldr_d(8, 0, 16)        # load
    asm.fsub_d(11, 8, 10)      # r_raw
    asm.fsub_d(12, 22, 11)     # min_nl - r_raw
    asm.fmax_d(12, 12, 20)     # u
    asm.fadd_d(2, 2, 12)
    asm.fadd_d(11, 11, 12)     # r_cl
    asm.fsub_d(10, 10, 12)
    asm.fmax_d(10, 10, 20)     # d
    asm.fadd_d(1, 1, 10)
    asm.fcmp_d(12, 20)
    asm.b_cond("gt", "_p2_t_nozc")
    asm.fadd_d(3, 3, 21)
    asm.label("_p2_t_nozc")

    # Ring buffer scalar (4 slots of 8 bytes at [x7+0..31] = [SP+16..47])
    asm.movz(3, 3)
    asm.and_r(4, 2, 3)
    asm.cmp_imm(2, 3)
    asm.b_cond("lo", "_p2_t_rstore")
    asm.add_imm(5, 2, 1)
    asm.and_r(5, 5, 3)
    asm.ldr_d_reg_lsl3(13, 7, 5)
    asm.fsub_d(13, 11, 13)
    asm.fmax_d(7, 7, 13)
    asm.label("_p2_t_rstore")
    asm.str_d_reg_lsl3(11, 7, 4)

    asm.ldp_d(8, 9, 0, 24)     # nl, pt
    asm.add_imm(0, 0, 40)
    asm.fmadd_d(4, 10, 9, 4)   # sdp_fix
    asm.fsub_d(11, 11, 8)      # r_cl - nl
    asm.fmadd_d(13, 23, 11, 9)  # pt + beta*(r_cl - nl)
    asm.fmax_d(13, 13, 24)
    asm.fmin_d(13, 13, 25)
    asm.fadd_d(6, 6, 13)
    asm.fmadd_d(5, 10, 13, 5)

    asm.add_imm(2, 2, 1)
    asm.b("_p2_t_loop")

    asm.label("_p2_t_store")
    asm.movz(10, SCEN_COLS * 8)
    asm.madd(9, 23, 10, 21)
    asm.str_d(0, 9, 0 * 8)
    asm.str_d(1, 9, 1 * 8)
    asm.str_d(2, 9, 2 * 8)
    asm.fmov_d(14, 20)
    asm.fcmp_d(0, 20)
    asm.b_cond("ls", "_p2_t_crz")
    asm.fdiv_d(14, 2, 0)
    asm.label("_p2_t_crz")
    asm.str_d(14, 9, 3 * 8)
    asm.ldr_d(15, FP, ST_TOT_LOAD)
    asm.fmov_d(14, 20)
    asm.fcmp_d(15, 20)
    asm.b_cond("ls", "_p2_t_psz")
    asm.fdiv_d(14, 1, 15)
    asm.label("_p2_t_psz")
    asm.str_d(14, 9, 4 * 8)
    asm.ldr_d(15, FP, ST_INV_T)
    asm.fmul_d(14, 3, 15)
    asm.str_d(14, 9, 5 * 8)
    asm.str_d(7, 9, 6 * 8)
    asm.fmov_d(14, 20)
    asm.fcmp_d(1, 20)
    asm.b_cond("ls", "_p2_t_cfz")
    asm.fdiv_d(14, 4, 1)
    asm.label("_p2_t_cfz")
    asm.str_d(14, 9, 7 * 8)
    asm.ldr_d(13, FP, ST_PBASE)
    asm.fmov_d(12, 20)
    asm.fcmp_d(13, 20)
    asm.b_cond("eq", "_p2_t_vffz")
    asm.fdiv_d(12, 14, 13)
    asm.label("_p2_t_vffz")
    asm.str_d(12, 9, 8 * 8)
    asm.fmul_d(13, 6, 15)  # pb_adj
    asm.fmov_d(12, 20)
    asm.fcmp_d(1, 20)
    asm.b_cond("ls", "_p2_t_vfaz")
    asm.fcmp_d(13, 20)
    asm.b_cond("eq", "_p2_t_vfaz")
    asm.fdiv_d(14, 5, 1)
    asm.fdiv_d(12, 14, 13)
    asm.label("_p2_t_vfaz")
    asm.str_d(12, 9, 9 * 8)

    asm.add_imm(23, 23, 1)
    asm.b("_p2_tail")

    asm.label("_p2_done")
    asm.add_imm(SP, SP, 208)


def _emit_part3_battery_sweep(asm: Arm64Asm) -> None:
    """Part 3: Fused 8-design (4x .2d) zero-spill NEON battery curtailment-recovery sweep.

    Saturates all 4 Apple Silicon FP64 NEON pipes:
      - v0..v3:   soc[0..3]
      - v4..v7:   rec[0..3]
      - v8..v11:  tot_dis[0..3]
      - v12..v15: peak_nl[0..3]
      - v16..v19: net_arb[0..3]
      - v20..v23: p_max[0..3] (live constant!)
      - v24:      zero (0.0, 0.0)
      - v25..v31: streaming & broadcast temps (zero stack spills!)
    """
    # 1. Precompute inv_eta_c and inv_eta_d in NEON .2d
    asm.ldr(0, FP, ST_P_ETAC)
    asm.ldr(1, FP, ST_P_ETAD)
    asm.ldr(2, FP, ST_P_IEC)
    asm.ldr(3, FP, ST_P_IED)
    asm.ldr(4, FP, ST_B)
    asm.ldr_q_lit(0, "c_one_2d")

    asm.label("_inv_vloop")
    asm.cmp_imm(4, 2)
    asm.b_cond("lo", "_inv_tail")
    asm.ldr_q_post(1, 0, 16)
    asm.ldr_q_post(2, 1, 16)
    asm.fdiv_2d(1, 0, 1)
    asm.fdiv_2d(2, 0, 2)
    asm.str_q_post(1, 2, 16)
    asm.str_q_post(2, 3, 16)
    asm.sub_imm(4, 4, 2)
    asm.b("_inv_vloop")

    asm.label("_inv_tail")
    asm.cbz(4, "_inv_done")
    asm.ldr_d_post(1, 0, 8)
    asm.ldr_d_post(2, 1, 8)
    asm.fdiv_d(1, 0, 1)
    asm.fdiv_d(2, 0, 2)
    asm.str_d_post(1, 2, 8)
    asm.str_d_post(2, 3, 8)
    asm.label("_inv_done")

    # 2. Allocate 400-byte 16-byte-aligned L1 tile parameter struct on stack;
    #   x24 = SP + 16 holds base of 384-byte tile struct:
    #   [x24+  0.. 63] e_max[0..3]
    #   [x24+ 64..127] inv_eta_c[0..3]
    #   [x24+128..191] eta_c[0..3]
    #   [x24+192..255] theta_dis[0..3]
    #   [x24+256..319] eta_d[0..3]
    #   [x24+320..383] inv_eta_d[0..3]
    asm.sub_imm(SP, SP, 400)
    asm.add_imm(24, SP, 16)

    asm.ldr(19, FP, ST_B)
    asm.movz(20, 0)  # j = 0
    asm.ldr(21, FP, ST_P_BATT)
    asm.ldr(22, FP, ST_T)
    asm.ldr(23, FP, ST_P_HOT3)  # 24 B/hr: [0]=c_eff, [8]=nl, [16]=price

    asm.ldr_q_lit(24, "c_zero_2d")

    asm.label("_p3_tile8")
    asm.sub(9, 19, 20)
    asm.cmp_imm(9, 8)
    asm.b_cond("lo", "_p3_tail")

    # Load p_max[j..j+7] into LIVE v20..v23
    asm.ldr(9, FP, ST_P_PMAX)
    asm.add(9, 9, 20, shift_lsl=3)
    asm.ldp_q(20, 21, 9, 0)
    asm.ldp_q(22, 23, 9, 32)

    # Stage 6 secondary parameter arrays into L1-resident [SP+0..383] via LDP Q / STP Q
    for src_slot, dst_off in (
        (ST_P_EMAX, 0),
        (ST_P_IEC, 64),
        (ST_P_ETAC, 128),
        (ST_P_THETA, 192),
        (ST_P_ETAD, 256),
        (ST_P_IED, 320),
    ):
        asm.ldr(9, FP, src_slot)
        asm.add(9, 9, 20, shift_lsl=3)
        asm.ldp_q(28, 29, 9, 0)
        asm.ldp_q(30, 31, 9, 32)
        asm.stp_q(28, 29, 24, dst_off)
        asm.stp_q(30, 31, 24, dst_off + 32)

    # Initialize live state v0..v19 (soc=0, rec=0, dis=0, peak=-1e300, arb=0)
    for r in range(12):
        asm.eor_v16b(r, r, r)
    asm.ldr_q_lit(12, "c_neg_big_2d")
    asm.orr_v16b(13, 12, 12)
    asm.orr_v16b(14, 12, 12)
    asm.orr_v16b(15, 12, 12)
    for r in range(16, 20):
        asm.eor_v16b(r, r, r)

    # Inner loop over T hours: ZERO stack spills, 4 independent FP64 NEON chains!
    asm.mov(0, 23)  # x0 = hot3 cursor
    asm.mov(1, 22)  # x1 = remaining hours

    asm.label("_p3_hr_loop")
    asm.ldp_d_post(27, 25, 0, 24)  # d27 = c_eff[t], d25 = nl[t]; x0 += 24 (price at [x0 - 8]!)
    asm.fcmp_d_zero(27)
    asm.b_cond("gt", "_p3_charge8")

    # ---- DISCHARGE PATH (c_eff == 0) ----
    # Algebraic 5-cycle critical path on soc:
    #   want      = min(max(nl - theta, 0), p_max)          (independent of soc!)
    #   draw_want = want * inv_eta_d                         (independent of soc!)
    #   soc_next  = max(0, soc - draw_want)                  (ONLY FSUB + FMAX on soc!)
    #   draw_soc  = soc - soc_next                           (off critical path)
    #   dis       = draw_soc * eta_d                         (off critical path)
    asm.dup_2d_elem0(25, 25)       # v25 = v_nl
    asm.ldp_q(28, 29, 24, 192)     # theta[0..1]
    asm.ldp_q(30, 31, 24, 224)     # theta[2..3]
    asm.fsub_2d(28, 25, 28)
    asm.fsub_2d(29, 25, 29)
    asm.fsub_2d(30, 25, 30)
    asm.fsub_2d(31, 25, 31)
    asm.fmax_2d(28, 28, 24)        # need[0..3]
    asm.fmax_2d(29, 29, 24)
    asm.fmax_2d(30, 30, 24)
    asm.fmax_2d(31, 31, 24)
    asm.fmin_2d(28, 28, 20)        # want[0..3]
    asm.fmin_2d(29, 29, 21)
    asm.fmin_2d(30, 30, 22)
    asm.fmin_2d(31, 31, 23)

    # draw_want = want * inv_eta_d; draw_soc = min(draw_want, soc); soc -= draw_soc (5-cycle critical path, ZERO fmax/orr!)
    asm.ldp_q(26, 27, 24, 320)     # inv_eta_d[0..1]
    asm.fmul_2d(28, 28, 26)
    asm.fmul_2d(29, 29, 27)
    asm.ldp_q(26, 27, 24, 352)     # inv_eta_d[2..3]
    asm.fmul_2d(30, 30, 26)
    asm.fmul_2d(31, 31, 27)

    asm.fmin_2d(28, 28, 0)         # draw_soc[0] = min(draw_want[0], soc[0])
    asm.fmin_2d(29, 29, 1)         # draw_soc[1]
    asm.fmin_2d(30, 30, 2)         # draw_soc[2]
    asm.fmin_2d(31, 31, 3)         # draw_soc[3]
    asm.fsub_2d(0, 0, 28)          # soc[0] -= draw_soc[0] (exact >= 0!)
    asm.fsub_2d(1, 1, 29)          # soc[1]
    asm.fsub_2d(2, 2, 30)          # soc[2]
    asm.fsub_2d(3, 3, 31)          # soc[3]

    # dis = draw_soc * eta_d (off soc critical path!)
    asm.ldp_q(26, 27, 24, 256)     # eta_d[0..1]
    asm.fmul_2d(28, 28, 26)
    asm.fmul_2d(29, 29, 27)
    asm.ldp_q(26, 27, 24, 288)     # eta_d[2..3]
    asm.fmul_2d(30, 30, 26)
    asm.fmul_2d(31, 31, 27)

    # tot_dis += dis; peak_nl = max(peak_nl, nl - dis); arb += dis * pt
    asm.fadd_2d(8, 8, 28)
    asm.fadd_2d(9, 9, 29)
    asm.fadd_2d(10, 10, 30)
    asm.fadd_2d(11, 11, 31)
    asm.fsub_2d(26, 25, 28)
    asm.fsub_2d(27, 25, 29)
    asm.fmax_2d(12, 12, 26)
    asm.fmax_2d(13, 13, 27)
    asm.fsub_2d(26, 25, 30)
    asm.fsub_2d(27, 25, 31)
    asm.ldur_d(25, 0, -8)          # price_usd[t]
    asm.fmax_2d(14, 14, 26)
    asm.fmax_2d(15, 15, 27)
    asm.dup_2d_elem0(25, 25)       # v25 = v_pt
    asm.fmla_2d(16, 28, 25)
    asm.fmla_2d(17, 29, 25)
    asm.fmla_2d(18, 30, 25)
    asm.fmla_2d(19, 31, 25)

    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", "_p3_hr_loop")
    asm.b("_p3_tile8_store")

    # ---- CHARGE PATH (c_eff > 0) ----
    # Algebraic 5-cycle critical path on soc:
    #   p_avail  = min(c_eff, p_max)                         (independent of soc!)
    #   add_cap  = p_avail * eta_c                           (independent of soc!)
    #   soc_next = min(e_max, soc + add_cap)                 (ONLY FADD + FMIN on soc!)
    #   ch       = (soc_next - soc) * inv_eta_c              (off critical path!)
    asm.label("_p3_charge8")
    asm.dup_2d_elem0(25, 25)       # v25 = v_nl
    asm.dup_2d_elem0(27, 27)       # v27 = v_ct
    asm.fmax_2d(12, 12, 25)
    asm.fmax_2d(13, 13, 25)
    asm.fmax_2d(14, 14, 25)
    asm.fmax_2d(15, 15, 25)

    # p_avail[0..3] = min(v_ct, p_max[0..3]) -> v28..v31
    asm.fmin_2d(28, 27, 20)
    asm.fmin_2d(29, 27, 21)
    asm.fmin_2d(30, 27, 22)
    asm.fmin_2d(31, 27, 23)

    # add_cap = p_avail * eta_c
    asm.ldp_q(25, 26, 24, 128)     # eta_c[0..1]
    asm.fmul_2d(28, 28, 25)
    asm.fmul_2d(29, 29, 26)
    asm.ldp_q(25, 26, 24, 160)     # eta_c[2..3]
    asm.fmul_2d(30, 30, 25)
    asm.fmul_2d(31, 31, 26)

    # Pair (0,1): soc_next = min(e_max, soc + add_cap); add_soc = soc_next - soc
    asm.ldp_q(25, 26, 24, 0)       # e_max[0..1]
    asm.fadd_2d(28, 0, 28)
    asm.fadd_2d(29, 1, 29)
    asm.fmin_2d(25, 25, 28)        # soc_next[0]
    asm.fmin_2d(26, 26, 29)        # soc_next[1]
    asm.fsub_2d(28, 25, 0)         # add_soc[0]
    asm.fsub_2d(29, 26, 1)         # add_soc[1]
    asm.orr_v16b(0, 25, 25)
    asm.orr_v16b(1, 26, 26)

    # Pair (2,3)
    asm.ldp_q(25, 26, 24, 32)      # e_max[2..3]
    asm.fadd_2d(30, 2, 30)
    asm.fadd_2d(31, 3, 31)
    asm.fmin_2d(25, 25, 30)        # soc_next[2]
    asm.fmin_2d(26, 26, 31)        # soc_next[3]
    asm.fsub_2d(30, 25, 2)         # add_soc[2]
    asm.fsub_2d(31, 26, 3)         # add_soc[3]
    asm.orr_v16b(2, 25, 25)
    asm.orr_v16b(3, 26, 26)

    # ch = add_soc * inv_eta_c (off soc critical path!)
    asm.ldp_q(25, 26, 24, 64)      # inv_eta_c[0..1]
    asm.fmul_2d(28, 28, 25)
    asm.fmul_2d(29, 29, 26)
    asm.ldp_q(25, 26, 24, 96)      # inv_eta_c[2..3]
    asm.ldur_d(27, 0, -8)          # price_usd[t]
    asm.fmul_2d(30, 30, 25)
    asm.fmul_2d(31, 31, 26)

    # rec += ch; arb -= ch * pt
    asm.dup_2d_elem0(27, 27)
    asm.fadd_2d(4, 4, 28)
    asm.fadd_2d(5, 5, 29)
    asm.fadd_2d(6, 6, 30)
    asm.fadd_2d(7, 7, 31)
    asm.fmls_2d(16, 28, 27)
    asm.fmls_2d(17, 29, 27)
    asm.fmls_2d(18, 30, 27)
    asm.fmls_2d(19, 31, 27)

    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", "_p3_hr_loop")

    # ---- Store 8 battery design outputs (reuse [SP+64..383], keeping e_max at [SP+0..63]!) ----
    asm.label("_p3_tile8_store")
    asm.stp_q(4, 5, 24, 64)        # rec[0..1]
    asm.stp_q(6, 7, 24, 96)        # rec[2..3]
    asm.stp_q(8, 9, 24, 128)       # dis[0..1]
    asm.stp_q(10, 11, 24, 160)     # dis[2..3]
    asm.stp_q(12, 13, 24, 192)     # pk[0..1]
    asm.stp_q(14, 15, 24, 224)     # pk[2..3]
    asm.stp_q(16, 17, 24, 256)     # arb[0..1]
    asm.stp_q(18, 19, 24, 288)     # arb[2..3]

    asm.ldr_d(25, FP, ST_TOT_EFF_C)
    asm.ldr_d(26, FP, ST_OBS_PEAK_NL)
    asm.movz(2, 0)  # lane = 0..7
    asm.label("_p3_st8_loop")
    asm.cmp_imm(2, 8)
    asm.b_cond("hs", "_p3_st8_done")

    asm.add(9, 20, 2)              # j + lane
    asm.add(9, 21, 9, shift_lsl=6)  # batt_out + (j+lane)*64
    asm.lsl_imm(3, 2, 3)           # lane * 8
    asm.add(4, 24, 3)
    asm.ldr_d(27, 4, 0)            # e_max
    asm.ldr_d(28, 4, 64)           # rec
    asm.ldr_d(29, 4, 128)          # tot_dis
    asm.ldr_d(30, 4, 192)          # pk
    asm.ldr_d(31, 4, 256)          # arb

    asm.str_d(28, 9, 0 * 8)        # [0] recovered_mwh
    asm.fsub_d(0, 25, 28)
    asm.fmax_d(0, 0, 24)
    asm.str_d(0, 9, 1 * 8)         # [1] remaining_curt_mwh

    # [2] recovery_rate
    asm.fmov_d(0, 24)
    asm.fcmp_d(25, 24)
    asm.b_cond("ls", "_p3_st8_rrz")
    asm.fdiv_d(0, 28, 25)
    asm.label("_p3_st8_rrz")
    asm.str_d(0, 9, 2 * 8)

    # [3] marginal_mwh_per_mwh_cap
    asm.fmov_d(0, 24)
    asm.fcmp_d(27, 24)
    asm.b_cond("ls", "_p3_st8_emz")
    asm.fdiv_d(0, 28, 27)
    asm.label("_p3_st8_emz")
    asm.str_d(0, 9, 3 * 8)

    asm.str_d(29, 9, 4 * 8)        # [4] total_discharged_mwh
    asm.str_d(30, 9, 5 * 8)        # [5] peak_net_load_after_mw
    asm.fsub_d(0, 26, 30)
    asm.str_d(0, 9, 6 * 8)         # [6] peak_shaving_mw
    asm.str_d(31, 9, 7 * 8)        # [7] net_arbitrage_usd

    asm.add_imm(2, 2, 1)
    asm.b("_p3_st8_loop")
    asm.label("_p3_st8_done")

    asm.add_imm(20, 20, 8)
    asm.b("_p3_tile8")

    # ---- Scalar tail for remaining B % 8 battery designs ----
    asm.label("_p3_tail")
    asm.cmp(20, 19)
    asm.b_cond("hs", "_p3_done")

    asm.ldr(9, FP, ST_P_PMAX)
    asm.ldr_d_reg_lsl3(10, 9, 20)   # pm
    asm.ldr(9, FP, ST_P_EMAX)
    asm.ldr_d_reg_lsl3(11, 9, 20)   # em
    asm.ldr(9, FP, ST_P_ETAC)
    asm.ldr_d_reg_lsl3(12, 9, 20)   # ec
    asm.ldr(9, FP, ST_P_IEC)
    asm.ldr_d_reg_lsl3(13, 9, 20)   # iec
    asm.ldr(9, FP, ST_P_ETAD)
    asm.ldr_d_reg_lsl3(14, 9, 20)   # ed
    asm.ldr(9, FP, ST_P_IED)
    asm.ldr_d_reg_lsl3(15, 9, 20)   # ied
    asm.ldr(9, FP, ST_P_THETA)
    asm.ldr_d_reg_lsl3(16, 9, 20)   # th

    asm.fmov_d(0, 24)               # soc
    asm.fmov_d(1, 24)               # rec
    asm.fmov_d(2, 24)               # tdis
    asm.ldr_d_lit(3, "c_neg_big")   # peak
    asm.fmov_d(4, 24)               # arb

    asm.mov(0, 23)
    asm.mov(1, 22)
    asm.label("_p3_t_loop")
    asm.ldp_d_post(5, 6, 0, 24)     # d5 = ct, d6 = nl
    asm.ldur_d(7, 0, -8)            # d7 = pt
    asm.fcmp_d_zero(5)
    asm.b_cond("gt", "_p3_t_ch")

    # discharge scalar
    asm.fsub_d(8, 6, 16)
    asm.fmax_d(8, 8, 24)
    asm.fmin_d(8, 8, 10)
    asm.fmul_d(9, 0, 14)
    asm.fmin_d(8, 8, 9)             # dis
    asm.fmsub_d(0, 8, 15, 0)
    asm.fmax_d(0, 0, 24)
    asm.fadd_d(2, 2, 8)
    asm.fmadd_d(4, 8, 7, 4)
    asm.fsub_d(9, 6, 8)
    asm.fmax_d(3, 3, 9)
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", "_p3_t_loop")
    asm.b("_p3_t_store")

    asm.label("_p3_t_ch")
    asm.fsub_d(8, 11, 0)
    asm.fmul_d(8, 8, 13)
    asm.fmin_d(8, 8, 10)
    asm.fmin_d(8, 8, 5)             # ch
    asm.fmadd_d(0, 8, 12, 0)
    asm.fmin_d(0, 0, 11)
    asm.fadd_d(1, 1, 8)
    asm.fmsub_d(4, 8, 7, 4)
    asm.fmax_d(3, 3, 6)
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", "_p3_t_loop")

    asm.label("_p3_t_store")
    asm.add(9, 21, 20, shift_lsl=6)
    asm.ldr_d(25, FP, ST_TOT_EFF_C)
    asm.ldr_d(26, FP, ST_OBS_PEAK_NL)
    asm.str_d(1, 9, 0 * 8)
    asm.fsub_d(8, 25, 1)
    asm.fmax_d(8, 8, 24)
    asm.str_d(8, 9, 1 * 8)
    asm.fmov_d(8, 24)
    asm.fcmp_d(25, 24)
    asm.b_cond("ls", "_p3_t_rrz")
    asm.fdiv_d(8, 1, 25)
    asm.label("_p3_t_rrz")
    asm.str_d(8, 9, 2 * 8)
    asm.fmov_d(8, 24)
    asm.fcmp_d(11, 24)
    asm.b_cond("ls", "_p3_t_emz")
    asm.fdiv_d(8, 1, 11)
    asm.label("_p3_t_emz")
    asm.str_d(8, 9, 3 * 8)
    asm.str_d(2, 9, 4 * 8)
    asm.str_d(3, 9, 5 * 8)
    asm.fsub_d(8, 26, 3)
    asm.str_d(8, 9, 6 * 8)
    asm.str_d(4, 9, 7 * 8)

    asm.add_imm(20, 20, 1)
    asm.b("_p3_tail")

    asm.label("_p3_done")
    asm.add_imm(SP, SP, 400)


def _emit_finalize_and_write(asm: Arm64Asm) -> None:
    # Stop hardware cycle counter and compute overflow-safe elapsed_ns
    asm.isb()
    asm.mrs_cntvct(9)
    asm.ldr(10, FP, ST_TSTART)
    asm.sub(11, 9, 10)        # x11 = elapsed_ticks
    asm.ldr(12, FP, ST_FREQ)  # x12 = freq_hz

    asm.movz(13, 0)           # elapsed_ns = 0 if freq_hz == 0
    asm.cbz(12, "_ns_done")
    asm.udiv(14, 11, 12)      # sec = ticks / freq
    asm.msub(15, 14, 12, 11)  # rem = ticks % freq
    asm.mov_imm64(16, 1_000_000_000)
    asm.mul(13, 14, 16)       # sec * 1e9
    asm.mul(15, 15, 16)       # rem * 1e9
    asm.udiv(15, 15, 12)      # (rem * 1e9) / freq
    asm.add(13, 13, 15)
    asm.label("_ns_done")

    # Populate CRTO0001 output header
    asm.ldr(19, FP, ST_OUT_BUF)
    out_magic = struct.unpack("<Q", b"CRTO0001")[0]
    asm.mov_imm64(9, out_magic)
    asm.str(9, 19, 0)
    asm.movz(9, PROTOCOL_VERSION)
    asm.str_w(9, 19, 8)
    asm.str_w(XZR, 19, 12)
    asm.ldr(9, FP, ST_T)
    asm.str_w(9, 19, 16)
    asm.ldr(9, FP, ST_S)
    asm.str_w(9, 19, 20)
    asm.ldr(9, FP, ST_B)
    asm.str_w(9, 19, 24)
    asm.str_w(XZR, 19, 28)
    asm.str(13, 19, 32)  # elapsed_ns
    asm.str(12, 19, 40)  # cntfrq_hz
    asm.str(11, 19, 48)  # elapsed_ticks
    asm.str(XZR, 19, 56)

    # Strict output finiteness check across summary + diurnal + seasonal + scenarios + batteries -> exit 7
    asm.ldr(0, FP, ST_P_SUMM)
    asm.movz(1, N_SUMMARY_DOUBLES)
    asm.bl("_check_f64_finite_out")

    asm.ldr(0, FP, ST_P_DIUR)
    asm.ldr(9, FP, ST_OUT_SZ)
    asm.sub_imm(9, 9, OUTPUT_HDR_BYTES)
    asm.lsr_imm(1, 9, 3)  # total payload FP64 count
    asm.bl("_check_f64_finite_out")

    # Zero-TOCTOU safe write: open WITHOUT O_TRUNC, fstat64 alias check, ftruncate, write, checked close
    asm.ldr(0, FP, ST_OUT_PATH)
    asm.ldr(1, FP, ST_OUT_BUF)
    asm.ldr(2, FP, ST_OUT_SZ)
    asm.ldr(3, FP, ST_IN_DEV)
    asm.ldr(4, FP, ST_IN_INO)
    asm.bl("_write_file_safe")

    emit_exit(asm, EXIT_OK)


def build_binary(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()
    _add_constants(asm)
    _emit_entry_and_validation(asm)
    _emit_part1_accounting(asm)
    _emit_part2_vre_sweep(asm)
    _emit_part3_battery_sweep(asm)
    _emit_finalize_and_write(asm)

    # Emit helper subroutines after main entry flow
    emit_read_file_private_subroutine(asm, fn_label="_read_file_private")
    emit_write_file_no_toctou_subroutine(asm, fn_label="_write_file_safe")
    emit_check_f64_array_finite_subroutine(asm, fn_label="_check_f64_finite_in", err_code=EXIT_BAD_INPUT)
    emit_check_f64_array_finite_subroutine(asm, fn_label="_check_f64_finite_out", err_code=EXIT_NONFINITE_OUTPUT)

    raw_bytes, code_len = asm.assemble()
    info = emit_macho_arm64(raw_bytes, code_len, out_path, identifier="curtailment_arm64")
    return info


def main() -> int:
    out_path = REPO_ROOT / "dist" / "curtailment_arm64"
    info = build_binary(out_path)
    print(
        f"Built {info['binary']} ({info['total_bytes']:,} B total, "
        f"{info['code_bytes']:,} B code = {info['instruction_count']:,} instructions, "
        f"{info['rodata_bytes']:,} B rodata, sha256={info['sha256'][:16]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
