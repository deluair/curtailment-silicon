"""Binary hygiene, full otool disassembly safety, manifest integrity, and leak audit tests."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess
import tempfile

from scripts.fetch_data import do_verify

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN_PATH = REPO_ROOT / "dist" / "curtailment_arm64"


def test_binary_size_and_macho_hygiene() -> None:
    assert BIN_PATH.exists(), "dist/curtailment_arm64 missing"
    size = BIN_PATH.stat().st_size
    assert 0 < size <= 65536, f"Binary size {size} exceeds 65,536 B cap"

    # Zero undefined libc/libm symbols
    nm = subprocess.run(["nm", "-u", str(BIN_PATH)], capture_output=True, text=True, timeout=10)
    assert nm.returncode == 0 and nm.stdout.strip() == "", f"Undefined symbols found: {nm.stdout!r}"

    # Valid inline SHA-256 Mach-O code signature
    cs = subprocess.run(["codesign", "-vvv", str(BIN_PATH)], capture_output=True, text=True, timeout=10)
    assert cs.returncode == 0, f"codesign verification failed: {cs.stderr}"


def test_disassembly_neon_and_safety_guards() -> None:
    otool = subprocess.run(
        ["otool", "-tvj", str(BIN_PATH)], capture_output=True, text=True, check=True, timeout=10
    )
    lines = otool.stdout.splitlines()

    # Parse actual (mnemonic, operands) pairs from every instruction line (addr, hexword, mnemonic, operands)
    inst_re = re.compile(r"^[0-9a-f]{16}\s+[0-9a-f]{8}\s+(\S+)(?:\s+(.*))?$")
    parsed: list[tuple[str, str, str]] = []
    for ln in lines:
        m = inst_re.match(ln)
        if m:
            parsed.append((m.group(1).lower(), (m.group(2) or "").lower(), ln))

    # Exact instruction-count parity against Mach-O __text section size (no undecoded words)
    otool_l = subprocess.run(["otool", "-l", str(BIN_PATH)], capture_output=True, text=True, check=True, timeout=10)
    text_sz = 0
    cur_sect = ""
    for ln in otool_l.stdout.splitlines():
        s = ln.strip()
        if s.startswith("sectname "):
            cur_sect = s.split()[1]
        elif s.startswith("size ") and cur_sect == "__text":
            text_sz = int(s.split()[1], 16)
            break
    assert text_sz > 0 and text_sz % 4 == 0
    assert len(parsed) == text_sz // 4, f"Decoded {len(parsed)} insns != __text words {text_sz // 4}"

    # Explicitly reject undefined / undecoded opcodes
    bad_undef = [ln for mn, _, ln in parsed if mn in {"udf", ".long", ".word"}]
    assert not bad_undef, "Undecoded / UDF instructions found:\n" + "\n".join(bad_undef[:10])

    # Genuine 128-bit NEON FP64 vector opcodes (Apple otool prints `fadd.2d v0, ...`; objdump prints `fadd v0.2d, ...`)
    neon_ops = [ln for mn, ops, ln in parsed if ".2d" in mn or ".2d" in ops]
    assert len(neon_ops) >= 150, f"Expected >= 150 NEON .2d opcodes, got {len(neon_ops)}"

    # Forbidden NaN-swallowing or unordered FP branch mnemonics
    forbidden_mnemonics = {"fmaxnm", "fminnm", "b.lt", "b.le"}
    bad_fp = [ln for mn, _, ln in parsed if mn in forbidden_mnemonics]
    assert not bad_fp, "Forbidden FP instructions found:\n" + "\n".join(bad_fp[:10])

    # Darwin ARM64 ABI frame-pointer (x29/fp) discipline: only touched in valid frame prologue/epilogue
    bad_fp_reg: list[str] = []
    for mn, ops, ln in parsed:
        if re.search(r"\b(x29|w29|fp)\b", ops):
            is_valid_frame = (
                (mn in {"stp", "ldp"} and re.search(r"\b(x29|fp)\s*,\s*(x30|lr)\b", ops))
                or (mn == "add" and re.search(r"^(x29|fp)\s*,\s*sp\b", ops))
            )
            if not is_valid_frame:
                bad_fp_reg.append(ln)
    assert not bad_fp_reg, "Darwin ABI x29/fp misuse found:\n" + "\n".join(bad_fp_reg[:10])

    # Reg-31 / SP / XZR / WZR operand misuse scan on actual mnemonic+operands
    bad_r31: list[str] = []
    for mn, ops, ln in parsed:
        # Platform register x18 / w18 MUST never appear
        if re.search(r"\b[xw]18\b", ops):
            bad_r31.append(f"x18/w18 used: {ln}")
        # Disallow mov xN, sp alias or orr/and/eor/sub with sp or add/sub with xzr/wzr
        if mn == "mov" and re.search(r",\s*sp\b", ops):
            bad_r31.append(f"mov from sp: {ln}")
        if mn in {"orr", "and", "eor"} and re.search(r"\bsp\b", ops):
            bad_r31.append(f"bitwise op with sp: {ln}")
        if mn in {"add", "sub", "adds", "subs"} and re.search(r",\s*[xw]zr\b", ops):
            bad_r31.append(f"add/sub with zero reg: {ln}")
        # Shifted-register add/sub where Rn is sp (cannot happen in valid encoding, catches accidental XZR)
        if mn in {"add", "sub"} and re.search(r",\s*sp\s*,\s*[xw]\d+", ops):
            bad_r31.append(f"reg-reg add/sub with sp: {ln}")
    assert not bad_r31, "Register safety hazards found:\n" + "\n".join(bad_r31[:10])

    # Verify hardware timer instructions present
    assert any("cntvct_el0" in ops for mn, ops, _ in parsed if mn == "mrs"), "CNTVCT_EL0 timer read missing"
    assert any("cntfrq_el0" in ops for mn, ops, _ in parsed if mn == "mrs"), "CNTFRQ_EL0 frequency read missing"


def test_manifest_pinned_hashes_readonly() -> None:
    manifest_path = REPO_ROOT / "data" / "manifest.json"
    assert manifest_path.exists(), "data/manifest.json missing"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    assert len(files) >= 9, f"Expected >= 9 pinned files, got {len(files)}"
    for req in (
        "data/caiso_curtailments_monthly.csv",
        "data/caiso_2024_hourly.csv",
        "data/caiso_2024.bin",
        "data/caiso_2024_sysonly.bin",
        "data/caiso_2025_spring_hourly.csv",
        "data/caiso_2025_spring.bin",
        "data/caiso_2025_eia930_hourly.csv",
        "data/battery_design_grid.csv",
        "data/vre_scenario_grid.csv",
    ):
        assert req in files, f"Missing required manifest entry: {req}"
    for rel, meta in files.items():
        p = REPO_ROOT / rel
        assert p.exists(), f"Missing pinned file: {rel}"
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        actual_bytes = p.stat().st_size
        assert actual_sha == meta["sha256"] and actual_bytes == meta["bytes"], (
            f"Hash/size mismatch for {rel}: expected ({meta['bytes']} B, {meta['sha256']}), "
            f"got ({actual_bytes} B, {actual_sha})"
        )


def test_duplicate_json_key_rejected_in_manifest_verify() -> None:
    raw = (REPO_ROOT / "data" / "manifest.json").read_text(encoding="utf-8")
    # Inject a duplicate "data/caiso_2024.bin" key inside "files"
    dup_entry = '"data/caiso_2024.bin": {"bytes": 0, "sha256": "0000"}, '
    idx = raw.index('"data/caiso_2024.bin"')
    tampered = raw[:idx] + dup_entry + raw[idx:]
    with tempfile.TemporaryDirectory() as td:
        tmp_manifest = pathlib.Path(td) / "manifest_dup.json"
        tmp_manifest.write_text(tampered, encoding="utf-8")
        rc = do_verify(manifest_path=tmp_manifest)
        assert rc == 1, f"Expected duplicate-key manifest to fail with rc=1, got {rc}"


def test_zero_workflows_and_zero_personal_leaks() -> None:
    wf_dir = REPO_ROOT / ".github" / "workflows"
    assert not wf_dir.exists(), ".github/workflows must not exist (CI Local rule)"

    leak_re = re.compile(
        r"/" + r"Users/[A-Za-z0-9_.-]+|"
        + r"/" + r"Volumes/[A-Za-z0-9_.-]+|"
        + r"@gmail\.com|"
        + r"\b(" + r"dulal" + r"m[45]|" + r"mac" + r"mini|" + r"agent" + r"box[23]?)\b|"
        + r"dot" + r"files"
    )
    skip_suffixes = {".bin", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf"}
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=True, timeout=10
    ).stdout.splitlines()
    leaks: list[str] = []
    for rel in tracked:
        p = REPO_ROOT / rel
        if not p.is_file() or p.suffix.lower() in skip_suffixes or rel == "dist/curtailment_arm64":
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for idx, line in enumerate(text.splitlines(), 1):
            if leak_re.search(line):
                leaks.append(f"{rel}:{idx}: {line.strip()[:120]}")
    assert not leaks, "Personal path, machine name, or Gmail leaks found:\n" + "\n".join(leaks)

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "deluair@users.noreply.github.com" in pyproject
