"""Strict Class A FP64 parity, edge-tail, and exact deterministic exit-code test suite."""

from __future__ import annotations

import hashlib
import math
import pathlib
import resource
import signal
import struct
import subprocess
import tempfile

import numpy as np
import pytest

from baselines.python.oracle import run_oracle
from silicon.arm64 import Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.protocol import (
    EXIT_BAD_ARGC,
    EXIT_BAD_INPUT,
    EXIT_IO_ERROR,
    EXIT_MMAP_FAIL,
    EXIT_NONFINITE_OUTPUT,
    EXIT_OK,
    EXIT_OUTPUT_OPEN_OR_ALIAS,
    EXIT_OUTPUT_WRITE,
    CurtailmentInput,
    pack_input,
    unpack_input,
    unpack_output,
)
from silicon.runtime_helpers import emit_exit, emit_mmap_anon

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN_ARM = REPO_ROOT / "dist" / "curtailment_arm64"
BIN_SIMD = REPO_ROOT / "build" / "curtailment_c_simd"
BIN_SCALAR = REPO_ROOT / "build" / "curtailment_c"
ALL_BINARIES = [
    ("arm64", BIN_ARM),
    ("neon_c", BIN_SIMD),
    ("scalar_c", BIN_SCALAR),
]


def _max_block_rel_err(a: np.ndarray, b: np.ndarray) -> float:
    if b.ndim == 2:
        scale = np.maximum(np.max(np.abs(b), axis=0, keepdims=True), 1.0)
    else:
        scale = np.maximum(np.abs(b), 1.0)
    return float(np.max(np.abs(a - b) / scale))


def _make_small_input(t_len: int = 37, n_scen: int = 5, n_batt: int = 11) -> CurtailmentInput:
    rng = np.random.default_rng(12345)
    hod = np.arange(t_len, dtype=np.uint32) % 24
    mon = (np.arange(t_len, dtype=np.uint32) // 3) % 12
    load = rng.uniform(18000.0, 32000.0, t_len)
    g_sol = np.where((hod >= 7) & (hod <= 17), rng.uniform(2000.0, 14000.0, t_len), 0.0)
    g_wnd = rng.uniform(500.0, 3500.0, t_len)
    c_sol = np.where((hod >= 10) & (hod <= 14), rng.uniform(0.0, 2200.0, t_len), 0.0)
    c_wnd = np.where(c_sol > 0, rng.uniform(0.0, 250.0, t_len), 0.0)
    c_loc = 0.8 * (c_sol + c_wnd)
    c_sys = 0.2 * (c_sol + c_wnd)
    price = rng.uniform(-35.0, 120.0, t_len)
    bobs = rng.uniform(-3000.0, 4000.0, t_len)
    return CurtailmentInput(
        year=2024,
        has_battery_obs=1,
        price_floor=-150.0,
        price_cap=1000.0,
        min_net_load_mw=0.0,
        curt_local_weight=1.0,
        load_mw=load,
        solar_gen_mw=g_sol,
        wind_gen_mw=g_wnd,
        solar_curt_mw=c_sol,
        wind_curt_mw=c_wnd,
        local_curt_mw=c_loc,
        system_curt_mw=c_sys,
        price_usd=price,
        battery_obs_mw=bobs,
        hour_of_day=hod,
        month_idx=mon,
        alpha_solar=np.linspace(0.5, 2.5, n_scen),
        alpha_wind=np.linspace(0.75, 2.0, n_scen),
        p_max=np.linspace(500.0, 5500.0, n_batt),
        e_max=np.linspace(1000.0, 22000.0, n_batt),
        eta_c=np.linspace(0.85, 0.96, n_batt),
        eta_d=np.linspace(0.86, 0.97, n_batt),
        theta_dis=np.linspace(16000.0, 26000.0, n_batt),
    )


@pytest.mark.parametrize(
    "bin_name",
    ["caiso_2024.bin", "caiso_2024_sysonly.bin", "caiso_2025_spring.bin"],
)
def test_real_caiso_datasets_class_a_parity(bin_name: str) -> None:
    in_path = REPO_ROOT / "data" / bin_name
    assert in_path.is_file(), f"Missing real dataset binary: {in_path}"
    inp = unpack_input(in_path.read_bytes())
    ref = run_oracle(inp)

    with tempfile.TemporaryDirectory() as td:
        outs = {}
        for eng, exe in ALL_BINARIES:
            out_p = pathlib.Path(td) / f"{eng}.out"
            res = subprocess.run([str(exe), str(in_path), str(out_p)], capture_output=True, timeout=30)
            assert res.returncode == EXIT_OK, f"{eng} exited {res.returncode} on {bin_name}"
            o = unpack_output(out_p.read_bytes())
            assert o.cntfrq_hz > 0
            assert o.elapsed_ns > 0
            outs[eng] = o

            for blk_name, a, b in (
                ("summary", o.summary_vec, ref.summary_vec),
                ("diurnal", o.diurnal, ref.diurnal),
                ("seasonal", o.seasonal, ref.seasonal),
                ("scenarios", o.scenarios, ref.scenarios),
                ("batteries", o.batteries, ref.batteries),
            ):
                err = _max_block_rel_err(a, b)
                assert err < 1e-12, f"{eng} vs oracle {blk_name} err={err:.3e} on {bin_name}"

        # Cross-check ARM64 vs NEON-C & Scalar-C directly
        for peer in ("neon_c", "scalar_c"):
            for a, b in (
                (outs["arm64"].summary_vec, outs[peer].summary_vec),
                (outs["arm64"].diurnal, outs[peer].diurnal),
                (outs["arm64"].seasonal, outs[peer].seasonal),
                (outs["arm64"].scenarios, outs[peer].scenarios),
                (outs["arm64"].batteries, outs[peer].batteries),
            ):
                assert _max_block_rel_err(a, b) < 1e-12


def test_odd_tail_dimensions_parity() -> None:
    """Exercise odd T=37, S=5 (4+1 tail), B=11 (8+3 tail) across all 3 binaries."""
    inp = _make_small_input(t_len=37, n_scen=5, n_batt=11)
    ref = run_oracle(inp)
    with tempfile.TemporaryDirectory() as td:
        in_p = pathlib.Path(td) / "odd.bin"
        in_p.write_bytes(pack_input(inp))
        for eng, exe in ALL_BINARIES:
            out_p = pathlib.Path(td) / f"{eng}.out"
            res = subprocess.run([str(exe), str(in_p), str(out_p)], capture_output=True, timeout=15)
            assert res.returncode == EXIT_OK, f"{eng} failed odd-tail test with rc={res.returncode}"
            o = unpack_output(out_p.read_bytes())
            for a, b in (
                (o.summary_vec, ref.summary_vec),
                (o.diurnal, ref.diurnal),
                (o.seasonal, ref.seasonal),
                (o.scenarios, ref.scenarios),
                (o.batteries, ref.batteries),
            ):
                assert _max_block_rel_err(a, b) < 1e-12


@pytest.mark.parametrize("eng,exe", ALL_BINARIES)
def test_deterministic_exit_codes_and_security_guards(eng: str, exe: pathlib.Path) -> None:
    base_inp = _make_small_input(t_len=24, n_scen=4, n_batt=8)
    valid_bytes = pack_input(base_inp)

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        valid_p = tdp / "valid.bin"
        valid_p.write_bytes(valid_bytes)
        valid_sha = hashlib.sha256(valid_bytes).hexdigest()
        out_p = tdp / "out.bin"

        # Exit 1: bad argc (0 args, 1 arg, 3 args)
        for bad_args in ([], [str(valid_p)], [str(valid_p), str(out_p), "extra"]):
            r = subprocess.run([str(exe), *bad_args], capture_output=True, timeout=10)
            assert r.returncode == EXIT_BAD_ARGC, f"{eng}: expected {EXIT_BAD_ARGC}, got {r.returncode}"

        # Exit 2: missing input, directory as input, truncated (<128 B) input
        r = subprocess.run([str(exe), str(tdp / "nonexistent.bin"), str(out_p)], capture_output=True, timeout=10)
        assert r.returncode == EXIT_IO_ERROR
        r = subprocess.run([str(exe), str(tdp), str(out_p)], capture_output=True, timeout=10)
        assert r.returncode == EXIT_IO_ERROR
        short_p = tdp / "short.bin"
        short_p.write_bytes(b"CURT0001" + b"\x00" * 32)
        r = subprocess.run([str(exe), str(short_p), str(out_p)], capture_output=True, timeout=10)
        assert r.returncode == EXIT_IO_ERROR

        # Exit 3: bad magic, bad version, bad flags, truncated payload, bad bounds
        bad_magic = bytearray(valid_bytes)
        bad_magic[0:8] = b"BADMAGIC"
        (tdp / "bad_magic.bin").write_bytes(bytes(bad_magic))
        assert subprocess.run([str(exe), str(tdp / "bad_magic.bin"), str(out_p)]).returncode == EXIT_BAD_INPUT

        bad_ver = bytearray(valid_bytes)
        struct.pack_into("<I", bad_ver, 8, 99)
        (tdp / "bad_ver.bin").write_bytes(bytes(bad_ver))
        assert subprocess.run([str(exe), str(tdp / "bad_ver.bin"), str(out_p)]).returncode == EXIT_BAD_INPUT

        bad_flags = bytearray(valid_bytes)
        struct.pack_into("<I", bad_flags, 12, 1)
        (tdp / "bad_flags.bin").write_bytes(bytes(bad_flags))
        assert subprocess.run([str(exe), str(tdp / "bad_flags.bin"), str(out_p)]).returncode == EXIT_BAD_INPUT

        (tdp / "trunc.bin").write_bytes(valid_bytes[:-8])
        assert subprocess.run([str(exe), str(tdp / "trunc.bin"), str(out_p)]).returncode == EXIT_BAD_INPUT

        # Exit 3: NaN, +Inf, -Inf in input payload AND header floats
        for bad_val, tag in ((math.nan, "nan"), (math.inf, "posinf"), (-math.inf, "neginf")):
            mut = _make_small_input(t_len=24, n_scen=4, n_batt=8)
            mut.price_usd[5] = bad_val
            p_mut = tdp / f"bad_price_{tag}.bin"
            p_mut.write_bytes(pack_input(mut))
            assert subprocess.run([str(exe), str(p_mut), str(out_p)]).returncode == EXIT_BAD_INPUT

            mut_h = _make_small_input(t_len=24, n_scen=4, n_batt=8)
            mut_h.price_floor = bad_val
            p_muth = tdp / f"bad_hdr_{tag}.bin"
            p_muth.write_bytes(pack_input(mut_h))
            assert subprocess.run([str(exe), str(p_muth), str(out_p)]).returncode == EXIT_BAD_INPUT

        # Exit 3: physical domain violations (negative load, eta_c > 1, eta_d == 0, hour >= 24, month >= 12)
        mut_neg = _make_small_input(24, 4, 8)
        mut_neg.solar_curt_mw[0] = -1.0
        (tdp / "neg_curt.bin").write_bytes(pack_input(mut_neg))
        assert subprocess.run([str(exe), str(tdp / "neg_curt.bin"), str(out_p)]).returncode == EXIT_BAD_INPUT

        mut_eta = _make_small_input(24, 4, 8)
        mut_eta.eta_c[0] = 1.05
        (tdp / "bad_eta.bin").write_bytes(pack_input(mut_eta))
        assert subprocess.run([str(exe), str(tdp / "bad_eta.bin"), str(out_p)]).returncode == EXIT_BAD_INPUT

        mut_eta0 = _make_small_input(24, 4, 8)
        mut_eta0.eta_d[0] = 0.0
        (tdp / "zero_eta.bin").write_bytes(pack_input(mut_eta0))
        assert subprocess.run([str(exe), str(tdp / "zero_eta.bin"), str(out_p)]).returncode == EXIT_BAD_INPUT

        mut_hod = _make_small_input(24, 4, 8)
        mut_hod.hour_of_day[0] = 24
        (tdp / "bad_hod.bin").write_bytes(pack_input(mut_hod))
        assert subprocess.run([str(exe), str(tdp / "bad_hod.bin"), str(out_p)]).returncode == EXIT_BAD_INPUT

        mut_mon = _make_small_input(24, 4, 8)
        mut_mon.month_idx[0] = 12
        (tdp / "bad_mon.bin").write_bytes(pack_input(mut_mon))
        assert subprocess.run([str(exe), str(tdp / "bad_mon.bin"), str(out_p)]).returncode == EXIT_BAD_INPUT

        # Exit 4: input == output aliasing (direct path AND symlink!) MUST NOT truncate input!
        assert subprocess.run([str(exe), str(valid_p), str(valid_p)]).returncode == EXIT_OUTPUT_OPEN_OR_ALIAS
        assert hashlib.sha256(valid_p.read_bytes()).hexdigest() == valid_sha, f"{eng} corrupted aliased input!"

        sym_p = tdp / "alias_link.bin"
        sym_p.symlink_to(valid_p)
        assert subprocess.run([str(exe), str(valid_p), str(sym_p)]).returncode == EXIT_OUTPUT_OPEN_OR_ALIAS
        assert hashlib.sha256(valid_p.read_bytes()).hexdigest() == valid_sha, f"{eng} corrupted symlinked input!"

        # Exit 4: unwritable output path (non-existent parent directory)
        r = subprocess.run([str(exe), str(valid_p), str(tdp / "no_such_dir" / "out.bin")], capture_output=True)
        assert r.returncode == EXIT_OUTPUT_OPEN_OR_ALIAS

        # Exit 5: output write failure (RLIMIT_FSIZE=1024 with SIGXFSZ ignored forces EFBIG on write)
        def _limit_fsize() -> None:
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE, (1024, 1024))

        out_lim = tdp / "fsize_limited.out"
        r = subprocess.run([str(exe), str(valid_p), str(out_lim)], preexec_fn=_limit_fsize, capture_output=True, timeout=10)
        assert r.returncode == EXIT_OUTPUT_WRITE, f"{eng}: expected {EXIT_OUTPUT_WRITE}, got {r.returncode}"

        # Exit 7: finite inputs whose computed sum overflows to +Inf MUST trigger output finiteness guard!
        ovf = _make_small_input(24, 4, 8)
        ovf.load_mw[:] = 1e308
        ovf_p = tdp / "overflow.bin"
        ovf_p.write_bytes(pack_input(ovf))
        out_ovf = tdp / "ovf.out"
        r = subprocess.run([str(exe), str(ovf_p), str(out_ovf)], capture_output=True, timeout=10)
        assert r.returncode == EXIT_NONFINITE_OUTPUT, f"{eng}: expected {EXIT_NONFINITE_OUTPUT}, got {r.returncode}"
        assert not out_ovf.exists(), f"{eng}: non-finite output file should never be created"


def test_nonzero_net_load_floor_energy_conservation() -> None:
    """Verify delivered + curtailed == potential_vre for nonzero min_net_load_mw across all engines.

    Regression test using real CAISO 2024 hourly data with min_net_load_mw set to the
    empirical P50 net load (~17,977 MW), where low-load hours have load_mw < min_net_load_mw.
    """
    base = unpack_input((REPO_ROOT / "data" / "caiso_2024.bin").read_bytes())
    nl = base.load_mw - base.solar_gen_mw - base.wind_gen_mw
    p50_floor = float(np.median(nl))
    assert p50_floor > 10000.0

    inp = CurtailmentInput(
        year=base.year,
        has_battery_obs=base.has_battery_obs,
        price_floor=base.price_floor,
        price_cap=base.price_cap,
        min_net_load_mw=p50_floor,
        curt_local_weight=base.curt_local_weight,
        load_mw=base.load_mw,
        solar_gen_mw=base.solar_gen_mw,
        wind_gen_mw=base.wind_gen_mw,
        solar_curt_mw=base.solar_curt_mw,
        wind_curt_mw=base.wind_curt_mw,
        local_curt_mw=base.local_curt_mw,
        system_curt_mw=base.system_curt_mw,
        price_usd=base.price_usd,
        battery_obs_mw=base.battery_obs_mw,
        hour_of_day=base.hour_of_day,
        month_idx=base.month_idx,
        alpha_solar=base.alpha_solar,
        alpha_wind=base.alpha_wind,
        p_max=base.p_max[:8],
        e_max=base.e_max[:8],
        eta_c=base.eta_c[:8],
        eta_d=base.eta_d[:8],
        theta_dis=base.theta_dis[:8],
    )
    ref = run_oracle(inp)

    # Verify oracle conservation across all 64 scenarios
    pot = ref.scenarios[:, 0]
    deliv = ref.scenarios[:, 1]
    curt = ref.scenarios[:, 2]
    crate = ref.scenarios[:, 3]
    assert np.all(deliv >= 0.0) and np.all(curt >= 0.0)
    assert np.all(crate <= 1.0 + 1e-12)
    assert float(np.max(np.abs((deliv + curt) - pot) / np.maximum(pot, 1.0))) < 1e-12

    with tempfile.TemporaryDirectory() as td:
        in_p = pathlib.Path(td) / "p50_floor.bin"
        in_p.write_bytes(pack_input(inp))
        for eng, exe in ALL_BINARIES:
            out_p = pathlib.Path(td) / f"{eng}.out"
            r = subprocess.run([str(exe), str(in_p), str(out_p)], capture_output=True, timeout=30)
            assert r.returncode == EXIT_OK, f"{eng} exited {r.returncode} on nonzero net-load floor"
            o = unpack_output(out_p.read_bytes())
            o_pot, o_del, o_curt, o_cr = o.scenarios[:, 0], o.scenarios[:, 1], o.scenarios[:, 2], o.scenarios[:, 3]
            assert np.all(o_del >= 0.0) and np.all(o_curt >= 0.0)
            assert np.all(o_cr <= 1.0 + 1e-12)
            assert float(np.max(np.abs((o_del + o_curt) - o_pot) / np.maximum(o_pot, 1.0))) < 1e-12
            assert _max_block_rel_err(o.scenarios, ref.scenarios) < 1e-12


def test_exit_code_6_mmap_failure_guard() -> None:
    """Verify EXIT_MMAP_FAIL (6) live via emit_mmap_anon with impossible size, plus binary/C guard checks."""
    # 1. Live execution of the shared emit_mmap_anon helper requesting 128 TiB -> XNU ENOMEM -> rc=6
    asm = Arm64Asm()
    asm.movz(1, 0x8000, shift=32)  # 0x8000_0000_0000 bytes (128 TiB)
    emit_mmap_anon(asm, size_reg=1, dst_reg=2, err_code=EXIT_MMAP_FAIL)
    emit_exit(asm, 0)
    machine_bytes, code_len = asm.assemble()

    with tempfile.TemporaryDirectory() as td:
        probe = pathlib.Path(td) / "mmap_fail_probe"
        emit_macho_arm64(machine_bytes, code_len, probe)
        r = subprocess.run([str(probe)], capture_output=True, timeout=10)
        assert r.returncode == EXIT_MMAP_FAIL, f"Expected exit {EXIT_MMAP_FAIL}, got {r.returncode}"

    # 2. Verify all 3 SYS_mmap sites in shipped dist/curtailment_arm64 guard carry -> exit(6)
    otool = subprocess.run(["otool", "-tvj", str(BIN_ARM)], capture_output=True, text=True, check=True, timeout=10)
    lines = otool.stdout.splitlines()
    mmap_sites = [i for i, ln in enumerate(lines) if "mov\tx16, #0xc5" in ln]
    assert len(mmap_sites) == 3, f"Expected 3 SYS_mmap sites in dist/curtailment_arm64, found {len(mmap_sites)}"
    for idx in mmap_sites:
        window = "\n".join(lines[idx : idx + 5])
        assert "svc\t#0x80" in window and ("b.lo" in window or "b.cc" in window) and "mov\tx0, #0x6" in window, (
            f"Missing carry-checked EXIT_MMAP_FAIL guard at SYS_mmap site:\n{window}"
        )

    # 3. Verify both C baselines check MAP_FAILED -> EXIT_MMAP_FAIL
    for c_src in (REPO_ROOT / "baselines/c/curtailment_c.c", REPO_ROOT / "baselines/c/curtailment_c_simd.c"):
        txt = c_src.read_text(encoding="utf-8")
        assert txt.count("MAP_FAILED") >= 3 and "EXIT_MMAP_FAIL" in txt
