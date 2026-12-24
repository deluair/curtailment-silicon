"""Pure raw ARM64 (AArch64) & NEON 128-bit FP64 SIMD machine-code instruction encoder.

Zero external compiler, zero assembler, zero linker: emits raw 32-bit little-endian
AArch64 instruction words directly with two-pass branch/ADR label resolution.
"""

from __future__ import annotations

import struct
from collections.abc import Callable

# Register constants
XZR = 31
SP = 31
FP = 29
LR = 30

# Condition codes (ARM64)
COND = {
    "eq": 0x0,
    "ne": 0x1,
    "cs": 0x2,
    "hs": 0x2,
    "cc": 0x3,
    "lo": 0x3,
    "mi": 0x4,
    "pl": 0x5,
    "vs": 0x6,
    "vc": 0x7,
    "hi": 0x8,
    "ls": 0x9,
    "ge": 0xA,
    "lt": 0xB,
    "gt": 0xC,
    "le": 0xD,
    "al": 0xE,
}


def _check_reg(r: int, allow_31: bool = True) -> int:
    hi = 31 if allow_31 else 30
    if not (0 <= r <= hi):
        raise ValueError(f"Invalid register index {r}")
    return r & 0x1F


class Arm64Asm:
    """Two-pass raw 32-bit AArch64 machine-code builder."""

    def __init__(self) -> None:
        self.words: list[int] = []
        self.labels: dict[str, int] = {}
        self._fixups: list[tuple[int, str, Callable[[int], int]]] = []
        self.rodata: bytearray = bytearray()
        self._rodata_labels: dict[str, int] = {}

    @property
    def pc_offset(self) -> int:
        return len(self.words) * 4

    def emit(self, word: int) -> None:
        self.words.append(word & 0xFFFFFFFF)

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label: {name}")
        self.labels[name] = len(self.words) * 4

    def add_rodata(self, name: str, data: bytes, align: int = 8) -> str:
        """Append immutable data (strings, FP64 constants) placed immediately after code."""
        if name in self._rodata_labels:
            raise ValueError(f"Duplicate rodata label: {name}")
        pad = (align - (len(self.rodata) % align)) % align
        self.rodata.extend(b"\x00" * pad)
        self._rodata_labels[name] = len(self.rodata)
        self.rodata.extend(data)
        return name

    def add_f64_const(self, name: str, val: float) -> str:
        return self.add_rodata(name, struct.pack("<d", val), align=8)

    def add_f32_const(self, name: str, val: float) -> str:
        return self.add_rodata(name, struct.pack("<f", val), align=4)

    def add_f64x2_const(self, name: str, v0: float, v1: float | None = None) -> str:
        if v1 is None:
            v1 = v0
        return self.add_rodata(name, struct.pack("<dd", v0, v1), align=16)

    def add_u64_const(self, name: str, val: int) -> str:
        return self.add_rodata(name, struct.pack("<Q", val & 0xFFFFFFFFFFFFFFFF), align=8)

    # ---------------- Integer Moves & Immediates ----------------

    def movz(self, rd: int, imm16: int, shift: int = 0) -> None:
        hw = shift // 16
        assert shift in (0, 16, 32, 48)
        self.emit(0xD2800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _check_reg(rd))

    def movk(self, rd: int, imm16: int, shift: int = 0) -> None:
        hw = shift // 16
        assert shift in (0, 16, 32, 48)
        self.emit(0xF2800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _check_reg(rd))

    def movn(self, rd: int, imm16: int, shift: int = 0) -> None:
        hw = shift // 16
        assert shift in (0, 16, 32, 48)
        self.emit(0x92800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _check_reg(rd))

    def mov_imm64(self, rd: int, val: int) -> None:
        """Load any 64-bit integer constant in 1-4 instructions."""
        u = val & 0xFFFFFFFFFFFFFFFF
        if u == 0:
            self.movz(rd, 0, 0)
            return
        chunks = [(u >> s) & 0xFFFF for s in (0, 16, 32, 48)]
        first = True
        for idx, c in enumerate(chunks):
            if c != 0:
                if first:
                    self.movz(rd, c, idx * 16)
                    first = False
                else:
                    self.movk(rd, c, idx * 16)

    def mov(self, rd: int, rm: int) -> None:
        """64-bit register move (ORR Xd, XZR, Xm; or ADD Xd, Xm, #0 if SP involved)."""
        if rd == SP or rm == SP:
            self.add_imm(rd, rm, 0)
        else:
            self.emit(0xAA0003E0 | (_check_reg(rm) << 16) | _check_reg(rd))

    # ---------------- Integer ALU & Shifts ----------------

    def add_imm(self, rd: int, rn: int, imm12: int, shift12: bool = False) -> None:
        assert 0 <= imm12 < 4096
        sh = 1 if shift12 else 0
        self.emit(0x91000000 | (sh << 22) | (imm12 << 10) | (_check_reg(rn) << 5) | _check_reg(rd))

    def sub_imm(self, rd: int, rn: int, imm12: int, shift12: bool = False) -> None:
        assert 0 <= imm12 < 4096
        sh = 1 if shift12 else 0
        self.emit(0xD1000000 | (sh << 22) | (imm12 << 10) | (_check_reg(rn) << 5) | _check_reg(rd))

    def subs_imm(self, rd: int, rn: int, imm12: int) -> None:
        assert 0 <= imm12 < 4096
        self.emit(0xF1000000 | (imm12 << 10) | (_check_reg(rn) << 5) | _check_reg(rd))

    def adds_imm(self, rd: int, rn: int, imm12: int) -> None:
        assert 0 <= imm12 < 4096
        self.emit(0xB1000000 | (imm12 << 10) | (_check_reg(rn) << 5) | _check_reg(rd))

    def cmn_imm(self, rn: int, imm12: int) -> None:
        self.adds_imm(XZR, rn, imm12)

    def cmn_w_imm(self, rn: int, imm12: int) -> None:
        assert 0 <= imm12 < 4096
        self.emit(0x3100001F | (imm12 << 10) | (_check_reg(rn) << 5))

    def cmp_imm(self, rn: int, imm12: int) -> None:
        self.subs_imm(XZR, rn, imm12)

    def cmp_w(self, rn: int, rm: int) -> None:
        self.emit(0x6B00001F | (_check_reg(rm) << 16) | (_check_reg(rn) << 5))

    def and_w(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x0A000000 | (_check_reg(rm) << 16) | (_check_reg(rn) << 5) | _check_reg(rd))

    def orr_w(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x2A000000 | (_check_reg(rm) << 16) | (_check_reg(rn) << 5) | _check_reg(rd))

    def eor_w(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x4A000000 | (_check_reg(rm) << 16) | (_check_reg(rn) << 5) | _check_reg(rd))

    def add(self, rd: int, rn: int, rm: int, shift_lsl: int = 0) -> None:
        assert 0 <= shift_lsl < 64
        w = 0x8B000000 | (_check_reg(rm) << 16) | (shift_lsl << 10) | (_check_reg(rn) << 5) | _check_reg(rd)
        self.emit(w)

    def sub(self, rd: int, rn: int, rm: int, shift_lsl: int = 0) -> None:
        assert 0 <= shift_lsl < 64
        w = 0xCB000000 | (_check_reg(rm) << 16) | (shift_lsl << 10) | (_check_reg(rn) << 5) | _check_reg(rd)
        self.emit(w)

    def subs(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0xEB000000 | (_check_reg(rm) << 16) | (_check_reg(rn) << 5) | _check_reg(rd))

    def adds(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0xAB000000 | (_check_reg(rm) << 16) | (_check_reg(rn) << 5) | _check_reg(rd))

    def umulh(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9BC07C00 | (_check_reg(rm) << 16) | (_check_reg(rn) << 5) | _check_reg(rd))

    def cmp(self, rn: int, rm: int) -> None:
        self.subs(XZR, rn, rm)

    def mul(self, rd: int, rn: int, rm: int) -> None:
        # MADD Xd, Xn, Xm, XZR
        self.emit(0x9B007C00 | (_check_reg(rm) << 16) | (_check_reg(rn) << 5) | _check_reg(rd))

    def madd(self, rd: int, rn: int, rm: int, ra: int) -> None:
        w = (
            0x9B000000
            | (_check_reg(rm) << 16)
            | (_check_reg(ra) << 10)
            | (_check_reg(rn) << 5)
            | _check_reg(rd)
        )
        self.emit(w)

    def msub(self, rd: int, rn: int, rm: int, ra: int) -> None:
        w = (
            0x9B008000
            | (_check_reg(rm) << 16)
            | (_check_reg(ra) << 10)
            | (_check_reg(rn) << 5)
            | _check_reg(rd)
        )
        self.emit(w)

    def udiv(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9AC00800 | (_check_reg(rm) << 16) | (_check_reg(rn) << 5) | _check_reg(rd))

    def sdiv(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9AC00C00 | (_check_reg(rm) << 16) | (_check_reg(rn) << 5) | _check_reg(rd))

    def and_reg(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x8A000000 | (_check_reg(rm) << 16) | (_check_reg(rn) << 5) | _check_reg(rd))

    def and_r(self, rd: int, rn: int, rm: int) -> None:
        self.and_reg(rd, rn, rm)

    def orr_reg(self, rd: int, rn: int, rm: int, shift_lsl: int = 0) -> None:
        assert 0 <= shift_lsl < 64
        w = (
            0xAA000000
            | (_check_reg(rm) << 16)
            | (shift_lsl << 10)
            | (_check_reg(rn) << 5)
            | _check_reg(rd)
        )
        self.emit(w)

    def orr_reg_lsr(self, rd: int, rn: int, rm: int, shift_lsr: int) -> None:
        assert 0 <= shift_lsr < 64
        w = (
            0xAA400000
            | (_check_reg(rm) << 16)
            | (shift_lsr << 10)
            | (_check_reg(rn) << 5)
            | _check_reg(rd)
        )
        self.emit(w)

    def eor_reg(self, rd: int, rn: int, rm: int, shift_lsl: int = 0) -> None:
        assert 0 <= shift_lsl < 64
        w = 0xCA000000 | (_check_reg(rm) << 16) | (shift_lsl << 10) | (_check_reg(rn) << 5) | _check_reg(rd)
        self.emit(w)

    def eor_reg_lsr(self, rd: int, rn: int, rm: int, shift_lsr: int) -> None:
        assert 0 <= shift_lsr < 64
        w = 0xCA400000 | (_check_reg(rm) << 16) | (shift_lsr << 10) | (_check_reg(rn) << 5) | _check_reg(rd)
        self.emit(w)

    def lsl_imm(self, rd: int, rn: int, shift: int) -> None:
        # UBFM Xd, Xn, #(-shift mod 64), #(63 - shift)
        assert 1 <= shift <= 63
        immr = (-shift) & 63
        imms = 63 - shift
        self.emit(0xD3400000 | (immr << 16) | (imms << 10) | (_check_reg(rn) << 5) | _check_reg(rd))

    def lsr_imm(self, rd: int, rn: int, shift: int) -> None:
        # UBFM Xd, Xn, #shift, #63
        assert 1 <= shift <= 63
        self.emit(0xD340FC00 | (shift << 16) | (_check_reg(rn) << 5) | _check_reg(rd))

    def ror_imm(self, rd: int, rn: int, shift: int) -> None:
        # EXTR Xd, Xn, Xn, #shift
        assert 0 <= shift <= 63
        self.emit(
            0x93C00000 | (_check_reg(rn) << 16) | (shift << 10) | (_check_reg(rn) << 5) | _check_reg(rd)
        )

    def neg(self, rd: int, rm: int) -> None:
        self.sub(rd, XZR, rm)

    def asr_imm(self, rd: int, rn: int, shift: int) -> None:
        # SBFM Xd, Xn, #shift, #63
        assert 1 <= shift <= 63
        self.emit(0x9340FC00 | (shift << 16) | (_check_reg(rn) << 5) | _check_reg(rd))

    def ubfx(self, rd: int, rn: int, lsb: int, width: int) -> None:
        # UBFM Xd, Xn, #lsb, #(lsb + width - 1)
        assert 0 <= lsb < 64 and 1 <= width <= 64 - lsb
        imms = lsb + width - 1
        self.emit(0xD3400000 | (lsb << 16) | (imms << 10) | (_check_reg(rn) << 5) | _check_reg(rd))

    def cset(self, rd: int, cond: str) -> None:
        """CSET Xd, cond (CSINC Xd, XZR, XZR, invert(cond))."""
        inv_cc = COND[cond.lower()] ^ 1
        self.emit(0x9A9F07E0 | (inv_cc << 12) | _check_reg(rd))

    def csel(self, rd: int, rn: int, rm: int, cond: str) -> None:
        """CSEL Xd, Xn, Xm, cond."""
        cc = COND[cond.lower()]
        self.emit(0x9A800000 | (_check_reg(rm) << 16) | (cc << 12) | (_check_reg(rn) << 5) | _check_reg(rd))

    # ---------------- Memory (Integer, FP64 Scalar, NEON 128-bit Q) ----------------

    def ldr(self, rt: int, rn: int, imm_bytes: int = 0) -> None:
        assert imm_bytes >= 0 and imm_bytes % 8 == 0 and (imm_bytes // 8) < 4096
        self.emit(0xF9400000 | ((imm_bytes // 8) << 10) | (_check_reg(rn) << 5) | _check_reg(rt))

    def str(self, rt: int, rn: int, imm_bytes: int = 0) -> None:
        assert imm_bytes >= 0 and imm_bytes % 8 == 0 and (imm_bytes // 8) < 4096
        self.emit(0xF9000000 | ((imm_bytes // 8) << 10) | (_check_reg(rn) << 5) | _check_reg(rt))

    def ldr_reg_lsl3(self, rt: int, rn: int, rm: int) -> None:
        """LDR Xt, [Xn, Xm, LSL #3]"""
        self.emit(0xF8607800 | (_check_reg(rm) << 16) | (_check_reg(rn) << 5) | _check_reg(rt))

    def str_reg_lsl3(self, rt: int, rn: int, rm: int) -> None:
        """STR Xt, [Xn, Xm, LSL #3]"""
        self.emit(0xF8207800 | (_check_reg(rm) << 16) | (_check_reg(rn) << 5) | _check_reg(rt))

    def ldrb(self, rt: int, rn: int, imm_bytes: int = 0) -> None:
        assert 0 <= imm_bytes < 4096
        self.emit(0x39400000 | (imm_bytes << 10) | (_check_reg(rn) << 5) | _check_reg(rt))

    def strb(self, rt: int, rn: int, imm_bytes: int = 0) -> None:
        assert 0 <= imm_bytes < 4096
        self.emit(0x39000000 | (imm_bytes << 10) | (_check_reg(rn) << 5) | _check_reg(rt))

    def strb_post(self, rt: int, rn: int, simm9: int) -> None:
        assert -256 <= simm9 <= 255
        self.emit(0x38000400 | ((simm9 & 0x1FF) << 12) | (_check_reg(rn) << 5) | _check_reg(rt))

    def stp_pre(self, rt1: int, rt2: int, rn: int, simm_bytes: int) -> None:
        assert simm_bytes % 8 == 0 and -512 <= simm_bytes <= 504
        imm7 = (simm_bytes // 8) & 0x7F
        w = 0xA9800000 | (imm7 << 15) | (_check_reg(rt2) << 10) | (_check_reg(rn) << 5) | _check_reg(rt1)
        self.emit(w)

    def stp_post(self, rt1: int, rt2: int, rn: int, simm_bytes: int) -> None:
        assert simm_bytes % 8 == 0 and -512 <= simm_bytes <= 504
        imm7 = (simm_bytes // 8) & 0x7F
        w = 0xA8800000 | (imm7 << 15) | (_check_reg(rt2) << 10) | (_check_reg(rn) << 5) | _check_reg(rt1)
        self.emit(w)

    def stp(self, rt1: int, rt2: int, rn: int, simm_bytes: int = 0) -> None:
        assert simm_bytes % 8 == 0 and -512 <= simm_bytes <= 504
        imm7 = (simm_bytes // 8) & 0x7F
        w = 0xA9000000 | (imm7 << 15) | (_check_reg(rt2) << 10) | (_check_reg(rn) << 5) | _check_reg(rt1)
        self.emit(w)

    def ldp(self, rt1: int, rt2: int, rn: int, simm_bytes: int = 0) -> None:
        assert simm_bytes % 8 == 0 and -512 <= simm_bytes <= 504
        imm7 = (simm_bytes // 8) & 0x7F
        w = 0xA9400000 | (imm7 << 15) | (_check_reg(rt2) << 10) | (_check_reg(rn) << 5) | _check_reg(rt1)
        self.emit(w)

    def ldp_post(self, rt1: int, rt2: int, rn: int, simm_bytes: int) -> None:
        assert simm_bytes % 8 == 0 and -512 <= simm_bytes <= 504
        imm7 = (simm_bytes // 8) & 0x7F
        w = 0xA8C00000 | (imm7 << 15) | (_check_reg(rt2) << 10) | (_check_reg(rn) << 5) | _check_reg(rt1)
        self.emit(w)

    # ---------------- 16-bit Halfword Loads/Stores (int16_t feat_buf) ----------------

    def ldrh(self, wt: int, rn: int, imm_bytes: int = 0) -> None:
        """LDRH Wt, [Xn, #imm] (zero-extended 16-bit load into 64-bit Xt)."""
        assert imm_bytes >= 0 and imm_bytes % 2 == 0 and (imm_bytes // 2) < 4096
        self.emit(0x79400000 | ((imm_bytes // 2) << 10) | (_check_reg(rn) << 5) | _check_reg(wt))

    def ldrsh(self, xt: int, rn: int, imm_bytes: int = 0) -> None:
        """LDRSH Xt, [Xn, #imm] (sign-extended 16-bit load into 64-bit Xt)."""
        assert imm_bytes >= 0 and imm_bytes % 2 == 0 and (imm_bytes // 2) < 4096
        self.emit(0x79800000 | ((imm_bytes // 2) << 10) | (_check_reg(rn) << 5) | _check_reg(xt))

    def ldursh(self, xt: int, rn: int, simm9: int = 0) -> None:
        """LDURSH Xt, [Xn, #simm9] (unscaled signed-offset 16-bit load into 64-bit Xt)."""
        assert -256 <= simm9 <= 255
        self.emit(0x78800000 | ((simm9 & 0x1FF) << 12) | (_check_reg(rn) << 5) | _check_reg(xt))

    def strh(self, wt: int, rn: int, imm_bytes: int = 0) -> None:
        """STRH Wt, [Xn, #imm] (16-bit store)."""
        assert imm_bytes >= 0 and imm_bytes % 2 == 0 and (imm_bytes // 2) < 4096
        self.emit(0x79000000 | ((imm_bytes // 2) << 10) | (_check_reg(rn) << 5) | _check_reg(wt))

    def strh_post(self, wt: int, rn: int, simm9: int) -> None:
        """STRH Wt, [Xn], #simm9 (post-increment 16-bit store)."""
        assert -256 <= simm9 <= 255
        self.emit(0x78000400 | ((simm9 & 0x1FF) << 12) | (_check_reg(rn) << 5) | _check_reg(wt))

    # ---------------- 32-bit Float (FP32 S-register) Loads/Stores ----------------

    def ldr_s(self, st: int, rn: int, imm_bytes: int = 0) -> None:
        """LDR St, [Xn, #imm] (32-bit FP32 scalar load)."""
        assert imm_bytes >= 0 and imm_bytes % 4 == 0 and (imm_bytes // 4) < 4096
        self.emit(0xBD400000 | ((imm_bytes // 4) << 10) | (_check_reg(rn) << 5) | _check_reg(st))

    def str_s(self, st: int, rn: int, imm_bytes: int = 0) -> None:
        """STR St, [Xn, #imm] (32-bit FP32 scalar store)."""
        assert imm_bytes >= 0 and imm_bytes % 4 == 0 and (imm_bytes // 4) < 4096
        self.emit(0xBD000000 | ((imm_bytes // 4) << 10) | (_check_reg(rn) << 5) | _check_reg(st))

    def ldr_s_post(self, st: int, rn: int, simm9: int) -> None:
        """LDR St, [Xn], #simm9 (post-increment FP32 load)."""
        assert -256 <= simm9 <= 255
        self.emit(0xBC400400 | ((simm9 & 0x1FF) << 12) | (_check_reg(rn) << 5) | _check_reg(st))

    def str_s_post(self, st: int, rn: int, simm9: int) -> None:
        """STR St, [Xn], #simm9 (post-increment FP32 store)."""
        assert -256 <= simm9 <= 255
        self.emit(0xBC000400 | ((simm9 & 0x1FF) << 12) | (_check_reg(rn) << 5) | _check_reg(st))

    def ldr_s_reg_lsl2(self, st: int, rn: int, rm: int) -> None:
        """LDR St, [Xn, Xm, LSL #2] (indexed FP32 load)."""
        self.emit(0xBC607800 | (_check_reg(rm) << 16) | (_check_reg(rn) << 5) | _check_reg(st))

    def str_s_reg_lsl2(self, st: int, rn: int, rm: int) -> None:
        """STR St, [Xn, Xm, LSL #2] (indexed FP32 store)."""
        self.emit(0xBC207800 | (_check_reg(rm) << 16) | (_check_reg(rn) << 5) | _check_reg(st))

    def ldr_d(self, dt: int, rn: int, imm_bytes: int = 0) -> None:
        """LDR Dt, [Xn, #imm] (64-bit FP64 scalar load)."""
        assert imm_bytes >= 0 and imm_bytes % 8 == 0 and (imm_bytes // 8) < 4096
        self.emit(0xFD400000 | ((imm_bytes // 8) << 10) | (_check_reg(rn) << 5) | _check_reg(dt))

    def str_d(self, dt: int, rn: int, imm_bytes: int = 0) -> None:
        """STR Dt, [Xn, #imm] (64-bit FP64 scalar store)."""
        assert imm_bytes >= 0 and imm_bytes % 8 == 0 and (imm_bytes // 8) < 4096
        self.emit(0xFD000000 | ((imm_bytes // 8) << 10) | (_check_reg(rn) << 5) | _check_reg(dt))

    def ldr_d_post(self, dt: int, rn: int, simm9: int) -> None:
        """LDR Dt, [Xn], #simm9"""
        assert -256 <= simm9 <= 255
        self.emit(0xFC400400 | ((simm9 & 0x1FF) << 12) | (_check_reg(rn) << 5) | _check_reg(dt))

    def str_d_post(self, dt: int, rn: int, simm9: int) -> None:
        """STR Dt, [Xn], #simm9"""
        assert -256 <= simm9 <= 255
        self.emit(0xFC000400 | ((simm9 & 0x1FF) << 12) | (_check_reg(rn) << 5) | _check_reg(dt))

    def ldr_d_reg_lsl3(self, dt: int, rn: int, rm: int) -> None:
        """LDR Dt, [Xn, Xm, LSL #3]"""
        self.emit(0xFC607800 | (_check_reg(rm) << 16) | (_check_reg(rn) << 5) | _check_reg(dt))

    def str_d_reg_lsl3(self, dt: int, rn: int, rm: int) -> None:
        """STR Dt, [Xn, Xm, LSL #3]"""
        self.emit(0xFC207800 | (_check_reg(rm) << 16) | (_check_reg(rn) << 5) | _check_reg(dt))

    def ldr_q(self, qt: int, rn: int, imm_bytes: int = 0) -> None:
        """LDR Qt, [Xn, #imm] (128-bit NEON vector load, 2x FP64)."""
        assert imm_bytes >= 0 and imm_bytes % 16 == 0 and (imm_bytes // 16) < 4096
        self.emit(0x3DC00000 | ((imm_bytes // 16) << 10) | (_check_reg(rn) << 5) | _check_reg(qt))

    def str_q(self, qt: int, rn: int, imm_bytes: int = 0) -> None:
        """STR Qt, [Xn, #imm] (128-bit NEON vector store, 2x FP64)."""
        assert imm_bytes >= 0 and imm_bytes % 16 == 0 and (imm_bytes // 16) < 4096
        self.emit(0x3D800000 | ((imm_bytes // 16) << 10) | (_check_reg(rn) << 5) | _check_reg(qt))

    def ldr_q_post(self, qt: int, rn: int, simm9: int) -> None:
        """LDR Qt, [Xn], #simm9 (post-increment 128-bit NEON load)."""
        assert -256 <= simm9 <= 255
        self.emit(0x3CC00400 | ((simm9 & 0x1FF) << 12) | (_check_reg(rn) << 5) | _check_reg(qt))

    def str_q_post(self, qt: int, rn: int, simm9: int) -> None:
        """STR Qt, [Xn], #simm9 (post-increment 128-bit NEON store)."""
        assert -256 <= simm9 <= 255
        self.emit(0x3C800400 | ((simm9 & 0x1FF) << 12) | (_check_reg(rn) << 5) | _check_reg(qt))

    def ldur_q(self, qt: int, rn: int, simm9: int = 0) -> None:
        """LDUR Qt, [Xn, #simm9] (unscaled 128-bit NEON load)."""
        assert -256 <= simm9 <= 255
        self.emit(0x3CC00000 | ((simm9 & 0x1FF) << 12) | (_check_reg(rn) << 5) | _check_reg(qt))

    def stur_q(self, qt: int, rn: int, simm9: int = 0) -> None:
        """STUR Qt, [Xn, #simm9] (unscaled 128-bit NEON store)."""
        assert -256 <= simm9 <= 255
        self.emit(0x3C800000 | ((simm9 & 0x1FF) << 12) | (_check_reg(rn) << 5) | _check_reg(qt))

    def ldur_d(self, dt: int, rn: int, simm9: int = 0) -> None:
        """LDUR Dt, [Xn, #simm9] (unscaled 64-bit load)."""
        assert -256 <= simm9 <= 255
        self.emit(0xFC400000 | ((simm9 & 0x1FF) << 12) | (_check_reg(rn) << 5) | _check_reg(dt))

    def stur_d(self, dt: int, rn: int, simm9: int = 0) -> None:
        """STUR Dt, [Xn, #simm9] (unscaled 64-bit store)."""
        assert -256 <= simm9 <= 255
        self.emit(0xFC000000 | ((simm9 & 0x1FF) << 12) | (_check_reg(rn) << 5) | _check_reg(dt))

    def stur(self, rt: int, rn: int, simm9: int = 0) -> None:
        """STUR Xt, [Xn, #simm9] (unscaled 64-bit GP store)."""
        assert -256 <= simm9 <= 255
        self.emit(0xF8000000 | ((simm9 & 0x1FF) << 12) | (_check_reg(rn) << 5) | _check_reg(rt))

    def ldur(self, rt: int, rn: int, simm9: int = 0) -> None:
        """LDUR Xt, [Xn, #simm9] (unscaled 64-bit GP load)."""
        assert -256 <= simm9 <= 255
        self.emit(0xF8400000 | ((simm9 & 0x1FF) << 12) | (_check_reg(rn) << 5) | _check_reg(rt))

    def ldur_w(self, wt: int, rn: int, simm9: int = 0) -> None:
        """LDUR Wt, [Xn, #simm9] (unscaled 32-bit GP load)."""
        assert -256 <= simm9 <= 255
        self.emit(0xB8400000 | ((simm9 & 0x1FF) << 12) | (_check_reg(rn) << 5) | _check_reg(wt))

    def stur_w(self, wt: int, rn: int, simm9: int = 0) -> None:
        """STUR Wt, [Xn, #simm9] (unscaled 32-bit GP store)."""
        assert -256 <= simm9 <= 255
        self.emit(0xB8000000 | ((simm9 & 0x1FF) << 12) | (_check_reg(rn) << 5) | _check_reg(wt))

    def stp_q(self, qt1: int, qt2: int, rn: int, simm_bytes: int = 0) -> None:
        """STP Qt1, Qt2, [Xn, #simm] (256-bit pair store)."""
        assert simm_bytes % 16 == 0 and -1024 <= simm_bytes <= 1008
        imm7 = (simm_bytes // 16) & 0x7F
        w = 0xAD000000 | (imm7 << 15) | (_check_reg(qt2) << 10) | (_check_reg(rn) << 5) | _check_reg(qt1)
        self.emit(w)

    def stp_q_post(self, qt1: int, qt2: int, rn: int, simm_bytes: int) -> None:
        """STP Qt1, Qt2, [Xn], #simm (post-index 256-bit pair store)."""
        assert simm_bytes % 16 == 0 and -1024 <= simm_bytes <= 1008
        imm7 = (simm_bytes // 16) & 0x7F
        w = 0xAC800000 | (imm7 << 15) | (_check_reg(qt2) << 10) | (_check_reg(rn) << 5) | _check_reg(qt1)
        self.emit(w)

    def ldp_q(self, qt1: int, qt2: int, rn: int, simm_bytes: int = 0) -> None:
        """LDP Qt1, Qt2, [Xn, #simm] (256-bit pair load)."""
        assert simm_bytes % 16 == 0 and -1024 <= simm_bytes <= 1008
        imm7 = (simm_bytes // 16) & 0x7F
        w = 0xAD400000 | (imm7 << 15) | (_check_reg(qt2) << 10) | (_check_reg(rn) << 5) | _check_reg(qt1)
        self.emit(w)

    def ldp_q_post(self, qt1: int, qt2: int, rn: int, simm_bytes: int) -> None:
        """LDP Qt1, Qt2, [Xn], #simm (post-index 256-bit pair load)."""
        assert simm_bytes % 16 == 0 and -1024 <= simm_bytes <= 1008
        imm7 = (simm_bytes // 16) & 0x7F
        w = 0xACC00000 | (imm7 << 15) | (_check_reg(qt2) << 10) | (_check_reg(rn) << 5) | _check_reg(qt1)
        self.emit(w)

    def ldp_s(self, st1: int, st2: int, rn: int, simm_bytes: int = 0) -> None:
        """LDP St1, St2, [Xn, #simm] (paired FP32 load)."""
        assert simm_bytes % 4 == 0 and -256 <= simm_bytes <= 252
        imm7 = (simm_bytes // 4) & 0x7F
        w = 0x2D400000 | (imm7 << 15) | (_check_reg(st2) << 10) | (_check_reg(rn) << 5) | _check_reg(st1)
        self.emit(w)

    def ldp_s_post(self, st1: int, st2: int, rn: int, simm_bytes: int) -> None:
        """LDP St1, St2, [Xn], #simm (post-index paired FP32 load)."""
        assert simm_bytes % 4 == 0 and -256 <= simm_bytes <= 252
        imm7 = (simm_bytes // 4) & 0x7F
        w = 0x2CC00000 | (imm7 << 15) | (_check_reg(st2) << 10) | (_check_reg(rn) << 5) | _check_reg(st1)
        self.emit(w)

    def ldp_d(self, dt1: int, dt2: int, rn: int, simm_bytes: int = 0) -> None:
        """LDP Dt1, Dt2, [Xn, #simm] (paired FP64 load)."""
        assert simm_bytes % 8 == 0 and -512 <= simm_bytes <= 504
        imm7 = (simm_bytes // 8) & 0x7F
        w = 0x6D400000 | (imm7 << 15) | (_check_reg(dt2) << 10) | (_check_reg(rn) << 5) | _check_reg(dt1)
        self.emit(w)

    def ldp_d_post(self, dt1: int, dt2: int, rn: int, simm_bytes: int) -> None:
        """LDP Dt1, Dt2, [Xn], #simm (post-index paired FP64 load)."""
        assert simm_bytes % 8 == 0 and -512 <= simm_bytes <= 504
        imm7 = (simm_bytes // 8) & 0x7F
        w = 0x6CC00000 | (imm7 << 15) | (_check_reg(dt2) << 10) | (_check_reg(rn) << 5) | _check_reg(dt1)
        self.emit(w)

    def stp_d(self, dt1: int, dt2: int, rn: int, simm_bytes: int = 0) -> None:
        """STP Dt1, Dt2, [Xn, #simm] (paired FP64 store)."""
        assert simm_bytes % 8 == 0 and -512 <= simm_bytes <= 504
        imm7 = (simm_bytes // 8) & 0x7F
        w = 0x6D000000 | (imm7 << 15) | (_check_reg(dt2) << 10) | (_check_reg(rn) << 5) | _check_reg(dt1)
        self.emit(w)

    def stp_d_post(self, dt1: int, dt2: int, rn: int, simm_bytes: int) -> None:
        """STP Dt1, Dt2, [Xn], #simm (post-index paired FP64 store)."""
        assert simm_bytes % 8 == 0 and -512 <= simm_bytes <= 504
        imm7 = (simm_bytes // 8) & 0x7F
        w = 0x6C800000 | (imm7 << 15) | (_check_reg(dt2) << 10) | (_check_reg(rn) << 5) | _check_reg(dt1)
        self.emit(w)

    def ld2_4s_post(self, vt: int, rn: int) -> None:
        """LD2 {Vt.4S, V(t+1).4S}, [Xn], #32 (de-interleave 4 (x, y) FP32 pairs)."""
        self.emit(0x4CDF8800 | (_check_reg(rn) << 5) | _check_reg(vt))

    def st2_2d_post(self, vt: int, rn: int) -> None:
        """ST2 {Vt.2D, V(t+1).2D}, [Xn], #32 (interleave 2 (x, y) FP64 pairs)."""
        self.emit(0x4C9F8C00 | (_check_reg(rn) << 5) | _check_reg(vt))

    def ldrsw(self, xt: int, rn: int, imm_bytes: int = 0) -> None:
        """LDRSW Xt, [Xn, #imm] (sign-extending 32-bit load into 64-bit Xt)."""
        assert imm_bytes >= 0 and imm_bytes % 4 == 0 and (imm_bytes // 4) < 4096
        self.emit(0xB9800000 | ((imm_bytes // 4) << 10) | (_check_reg(rn) << 5) | _check_reg(xt))

    def ldrsw_reg_lsl2(self, xt: int, rn: int, rm: int) -> None:
        """LDRSW Xt, [Xn, Xm, LSL #2] (sign-extending indexed int32 load)."""
        self.emit(0xB8A07800 | (_check_reg(rm) << 16) | (_check_reg(rn) << 5) | _check_reg(xt))


    # ---------------- 32-bit uint32 Loads/Stores (Compact FE & Cluster Group IDs) ----------------

    def ldr_w(self, wt: int, rn: int, imm_bytes: int = 0) -> None:
        """LDR Wt, [Xn, #imm] (zero-extending 32-bit uint32 load into 64-bit Xt)."""
        assert imm_bytes >= 0 and imm_bytes % 4 == 0 and (imm_bytes // 4) < 4096
        self.emit(0xB9400000 | ((imm_bytes // 4) << 10) | (_check_reg(rn) << 5) | _check_reg(wt))

    def str_w(self, wt: int, rn: int, imm_bytes: int = 0) -> None:
        """STR Wt, [Xn, #imm] (32-bit uint32 store)."""
        assert imm_bytes >= 0 and imm_bytes % 4 == 0 and (imm_bytes // 4) < 4096
        self.emit(0xB9000000 | ((imm_bytes // 4) << 10) | (_check_reg(rn) << 5) | _check_reg(wt))

    def ldr_w_reg_lsl2(self, wt: int, rn: int, rm: int) -> None:
        """LDR Wt, [Xn, Xm, LSL #2] (zero-extending indexed uint32 load)."""
        self.emit(0xB8607800 | (_check_reg(rm) << 16) | (_check_reg(rn) << 5) | _check_reg(wt))

    def str_w_reg_lsl2(self, wt: int, rn: int, rm: int) -> None:
        """STR Wt, [Xn, Xm, LSL #2] (indexed uint32 store)."""
        self.emit(0xB8207800 | (_check_reg(rm) << 16) | (_check_reg(rn) << 5) | _check_reg(wt))

    def ldr_post(self, rt: int, rn: int, simm9: int) -> None:
        """LDR Xt, [Xn], #simm9 (post-increment 64-bit load)."""
        assert -256 <= simm9 <= 255
        self.emit(0xF8400400 | ((simm9 & 0x1FF) << 12) | (_check_reg(rn) << 5) | _check_reg(rt))

    def str_post(self, rt: int, rn: int, simm9: int) -> None:
        """STR Xt, [Xn], #simm9 (post-increment 64-bit store)."""
        assert -256 <= simm9 <= 255
        self.emit(0xF8000400 | ((simm9 & 0x1FF) << 12) | (_check_reg(rn) << 5) | _check_reg(rt))

    def ldr_w_post(self, wt: int, rn: int, simm9: int) -> None:
        """LDR Wt, [Xn], #simm9 (post-increment 32-bit load)."""
        assert -256 <= simm9 <= 255
        self.emit(0xB8400400 | ((simm9 & 0x1FF) << 12) | (_check_reg(rn) << 5) | _check_reg(wt))

    def str_w_post(self, wt: int, rn: int, simm9: int) -> None:
        """STR Wt, [Xn], #simm9 (post-increment 32-bit store)."""
        assert -256 <= simm9 <= 255
        self.emit(0xB8000400 | ((simm9 & 0x1FF) << 12) | (_check_reg(rn) << 5) | _check_reg(wt))

    def ldrb_reg(self, wt: int, rn: int, rm: int) -> None:
        """LDRB Wt, [Xn, Xm] (indexed uint8 active-mask load)."""
        self.emit(0x38606800 | (_check_reg(rm) << 16) | (_check_reg(rn) << 5) | _check_reg(wt))

    def strb_reg(self, wt: int, rn: int, rm: int) -> None:
        """STRB Wt, [Xn, Xm] (indexed uint8 active-mask store)."""
        self.emit(0x38206800 | (_check_reg(rm) << 16) | (_check_reg(rn) << 5) | _check_reg(wt))

    # ---------------- Scalar FP64 (IEEE-754 double) ----------------

    def fmov_d_x(self, dd: int, xn: int) -> None:
        """FMOV Dd, Xn (raw 64-bit bit-copy X -> D)."""
        self.emit(0x9E670000 | (_check_reg(xn) << 5) | _check_reg(dd))

    def fmov_x_d(self, xd: int, dn: int) -> None:
        """FMOV Xd, Dn (raw 64-bit bit-copy D -> X)."""
        self.emit(0x9E660000 | (_check_reg(dn) << 5) | _check_reg(xd))

    def fmov_d(self, dd: int, dn: int) -> None:
        self.emit(0x1E604000 | (_check_reg(dn) << 5) | _check_reg(dd))

    def scvtf_d_x(self, dd: int, xn: int) -> None:
        """SCVTF Dd, Xn (signed 64-bit int -> FP64)."""
        self.emit(0x9E620000 | (_check_reg(xn) << 5) | _check_reg(dd))

    def ucvtf_d_x(self, dd: int, xn: int) -> None:
        """UCVTF Dd, Xn (unsigned 64-bit int -> FP64)."""
        self.emit(0x9E630000 | (_check_reg(xn) << 5) | _check_reg(dd))

    def fcvtzs_x_d(self, xd: int, dn: int) -> None:
        """FCVTZS Xd, Dn (FP64 -> signed 64-bit int toward zero)."""
        self.emit(0x9E780000 | (_check_reg(dn) << 5) | _check_reg(xd))

    def fcvtns_x_d(self, xd: int, dn: int) -> None:
        """FCVTNS Xd, Dn (FP64 -> signed 64-bit int, round to nearest)."""
        self.emit(0x9E600000 | (_check_reg(dn) << 5) | _check_reg(xd))

    def fadd_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E602800 | (_check_reg(dm) << 16) | (_check_reg(dn) << 5) | _check_reg(dd))

    def fsub_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E603800 | (_check_reg(dm) << 16) | (_check_reg(dn) << 5) | _check_reg(dd))

    def fmul_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E600800 | (_check_reg(dm) << 16) | (_check_reg(dn) << 5) | _check_reg(dd))

    def fdiv_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E601800 | (_check_reg(dm) << 16) | (_check_reg(dn) << 5) | _check_reg(dd))

    def fmadd_d(self, dd: int, dn: int, dm: int, da: int) -> None:
        """Dd = Da + Dn * Dm (fused multiply-add, single rounding)."""
        w = (
            0x1F400000
            | (_check_reg(dm) << 16)
            | (_check_reg(da) << 10)
            | (_check_reg(dn) << 5)
            | _check_reg(dd)
        )
        self.emit(w)

    def fmsub_d(self, dd: int, dn: int, dm: int, da: int) -> None:
        """Dd = Da - Dn * Dm (fused multiply-subtract)."""
        w = (
            0x1F408000
            | (_check_reg(dm) << 16)
            | (_check_reg(da) << 10)
            | (_check_reg(dn) << 5)
            | _check_reg(dd)
        )
        self.emit(w)

    def fsqrt_d(self, dd: int, dn: int) -> None:
        self.emit(0x1E61C000 | (_check_reg(dn) << 5) | _check_reg(dd))

    def fabs_d(self, dd: int, dn: int) -> None:
        self.emit(0x1E60C000 | (_check_reg(dn) << 5) | _check_reg(dd))

    def fneg_d(self, dd: int, dn: int) -> None:
        self.emit(0x1E614000 | (_check_reg(dn) << 5) | _check_reg(dd))

    def fcmp_d(self, dn: int, dm: int) -> None:
        self.emit(0x1E602000 | (_check_reg(dm) << 16) | (_check_reg(dn) << 5))

    def fcmp_d_zero(self, dn: int) -> None:
        self.emit(0x1E602008 | (_check_reg(dn) << 5))

    def fcvtps_x_d(self, xd: int, dn: int) -> None:
        """FCVTPS Xd, Dn (FP64 -> signed 64-bit int, ceil toward +inf)."""
        self.emit(0x9E680000 | (_check_reg(dn) << 5) | _check_reg(xd))

    def fcvtms_x_d(self, xd: int, dn: int) -> None:
        """FCVTMS Xd, Dn (FP64 -> signed 64-bit int, floor toward -inf)."""
        self.emit(0x9E700000 | (_check_reg(dn) << 5) | _check_reg(xd))

    # ---------------- Scalar FP32 (IEEE-754 single) & FP32<->FP64 ----------------

    def fmov_s(self, sd: int, sn: int) -> None:
        self.emit(0x1E204000 | (_check_reg(sn) << 5) | _check_reg(sd))

    def fcvt_d_s(self, dd: int, sn: int) -> None:
        """FCVT Dd, Sn (FP32 -> FP64)."""
        self.emit(0x1E22C000 | (_check_reg(sn) << 5) | _check_reg(dd))

    def fcvt_s_d(self, sd: int, dn: int) -> None:
        """FCVT Sd, Dn (FP64 -> FP32)."""
        self.emit(0x1E624000 | (_check_reg(dn) << 5) | _check_reg(sd))

    def scvtf_s_x(self, sd: int, xn: int) -> None:
        """SCVTF Sd, Xn (signed 64-bit int -> FP32)."""
        self.emit(0x9E220000 | (_check_reg(xn) << 5) | _check_reg(sd))

    def fcvtps_x_s(self, xd: int, sn: int) -> None:
        """FCVTPS Xd, Sn (FP32 -> signed 64-bit int, ceil toward +inf)."""
        self.emit(0x9E280000 | (_check_reg(sn) << 5) | _check_reg(xd))

    def fcvtms_x_s(self, xd: int, sn: int) -> None:
        """FCVTMS Xd, Sn (FP32 -> signed 64-bit int, floor toward -inf)."""
        self.emit(0x9E300000 | (_check_reg(sn) << 5) | _check_reg(xd))

    def fadd_s(self, sd: int, sn: int, sm: int) -> None:
        self.emit(0x1E202800 | (_check_reg(sm) << 16) | (_check_reg(sn) << 5) | _check_reg(sd))

    def fsub_s(self, sd: int, sn: int, sm: int) -> None:
        self.emit(0x1E203800 | (_check_reg(sm) << 16) | (_check_reg(sn) << 5) | _check_reg(sd))

    def fmul_s(self, sd: int, sn: int, sm: int) -> None:
        self.emit(0x1E200800 | (_check_reg(sm) << 16) | (_check_reg(sn) << 5) | _check_reg(sd))

    def fdiv_s(self, sd: int, sn: int, sm: int) -> None:
        self.emit(0x1E201800 | (_check_reg(sm) << 16) | (_check_reg(sn) << 5) | _check_reg(sd))

    def fcmp_s(self, sn: int, sm: int) -> None:
        self.emit(0x1E202000 | (_check_reg(sm) << 16) | (_check_reg(sn) << 5))

    # ---------------- NEON 128-bit FP64 SIMD (2x double per vector register) ----------------

    def eor_v16b(self, vd: int, vn: int, vm: int) -> None:
        """EOR Vd.16B, Vn.16B, Vm.16B (zero a 128-bit NEON register with vd==vn==vm)."""
        self.emit(0x6E201C00 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def movi_2d_zero(self, vd: int) -> None:
        """MOVI Vd.2D, #0 (dependency-breaking zero idiom on Apple Silicon)."""
        self.emit(0x6F00E400 | _check_reg(vd))

    def and_v16b(self, vd: int, vn: int, vm: int) -> None:
        """AND Vd.16B, Vn.16B, Vm.16B."""
        self.emit(0x4E201C00 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def orr_v16b(self, vd: int, vn: int, vm: int) -> None:
        """ORR Vd.16B, Vn.16B, Vm.16B (also MOV Vd.16B, Vn.16B when vn==vm)."""
        self.emit(0x4EA01C00 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def movi_v16b(self, vd: int, imm8: int) -> None:
        """MOVI Vd.16B, #imm8 (replicate 8-bit immediate across all 16 bytes)."""
        assert 0 <= imm8 <= 255
        abc = (imm8 >> 5) & 0x7
        defgh = imm8 & 0x1F
        self.emit(0x4F00E400 | (abc << 16) | (defgh << 5) | _check_reg(vd))

    def dup_v8h_gp(self, vd: int, rn: int) -> None:
        """DUP Vd.8H, Wn (broadcast 16-bit GP value across 8 int16 lanes)."""
        self.emit(0x4E020C00 | (_check_reg(rn) << 5) | _check_reg(vd))

    def dup_v4s_elem0(self, vd: int, vn: int) -> None:
        """DUP Vd.4S, Vn.S[0] (broadcast scalar FP32 lane 0 across 4 lanes)."""
        self.emit(0x4E040400 | (_check_reg(vn) << 5) | _check_reg(vd))

    def cmeq_v8h(self, vd: int, vn: int, vm: int) -> None:
        """CMEQ Vd.8H, Vn.8H, Vm.8H."""
        self.emit(0x6E608C00 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fcmgt_4s(self, vd: int, vn: int, vm: int) -> None:
        """FCMGT Vd.4S, Vn.4S, Vm.4S (4-wide FP32 greater-than mask)."""
        self.emit(0x6EA0E400 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fcmge_4s(self, vd: int, vn: int, vm: int) -> None:
        """FCMGE Vd.4S, Vn.4S, Vm.4S (4-wide FP32 greater-or-equal mask)."""
        self.emit(0x6E20E400 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def ext_v16b(self, vd: int, vn: int, vm: int, imm4: int) -> None:
        """EXT Vd.16B, Vn.16B, Vm.16B, #imm4 (byte-granularity vector shift/concat)."""
        assert 0 <= imm4 <= 15
        self.emit(0x6E000000 | (_check_reg(vm) << 16) | (imm4 << 11) | (_check_reg(vn) << 5) | _check_reg(vd))

    def umaxv_s_4s(self, sd: int, vn: int) -> None:
        """UMAXV Sd, Vn.4S (unsigned max across 4x 32-bit lanes -> Sd)."""
        self.emit(0x6EB0A800 | (_check_reg(vn) << 5) | _check_reg(sd))

    def uminv_s_4s(self, sd: int, vn: int) -> None:
        """UMINV Sd, Vn.4S (unsigned min across 4x 32-bit lanes -> Sd)."""
        self.emit(0x6EB1A800 | (_check_reg(vn) << 5) | _check_reg(sd))

    def fmov_w_s(self, wd: int, sn: int) -> None:
        """FMOV Wd, Sn (raw 32-bit bit-copy S -> W)."""
        self.emit(0x1E260000 | (_check_reg(sn) << 5) | _check_reg(wd))

    def fcvtl_2d_2s(self, vd: int, vn: int) -> None:
        """FCVTL Vd.2D, Vn.2S (widen low 2x FP32 -> 2x FP64)."""
        self.emit(0x0E617800 | (_check_reg(vn) << 5) | _check_reg(vd))

    def fcvtl2_2d_4s(self, vd: int, vn: int) -> None:
        """FCVTL2 Vd.2D, Vn.4S (widen high 2x FP32 -> 2x FP64)."""
        self.emit(0x4E617800 | (_check_reg(vn) << 5) | _check_reg(vd))

    def fmls_2d(self, vd: int, vn: int, vm: int) -> None:
        """FMLS Vd.2D, Vn.2D, Vm.2D (2-wide FP64 SIMD fused multiply-subtract: Vd -= Vn*Vm)."""
        self.emit(0x4EE0CC00 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def dup_2d_elem0(self, vd: int, vn: int) -> None:
        """DUP Vd.2D, Vn.D[0] (broadcast scalar D lane 0 into both FP64 NEON lanes)."""
        self.emit(0x4E080400 | (_check_reg(vn) << 5) | _check_reg(vd))

    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        """FADD Vd.2D, Vn.2D, Vm.2D"""
        self.emit(0x4E60D400 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        """FSUB Vd.2D, Vn.2D, Vm.2D"""
        self.emit(0x4EE0D400 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        """FMUL Vd.2D, Vn.2D, Vm.2D"""
        self.emit(0x6E60DC00 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fdiv_2d(self, vd: int, vn: int, vm: int) -> None:
        """FDIV Vd.2D, Vn.2D, Vm.2D"""
        self.emit(0x6E60FC00 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        """FMLA Vd.2D, Vn.2D, Vm.2D (2-wide FP64 SIMD fused multiply-accumulate)."""
        self.emit(0x4E60CC00 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fsqrt_2d(self, vd: int, vn: int) -> None:
        """FSQRT Vd.2D, Vn.2D"""
        self.emit(0x6EE1F800 | (_check_reg(vn) << 5) | _check_reg(vd))

    def frintn_2d(self, vd: int, vn: int) -> None:
        """FRINTN Vd.2D, Vn.2D (round 2x FP64 to nearest integer, ties to even)."""
        self.emit(0x4E618800 | (_check_reg(vn) << 5) | _check_reg(vd))

    def fcvtns_2d(self, vd: int, vn: int) -> None:
        """FCVTNS Vd.2D, Vn.2D (convert 2x FP64 to 2x signed int64, round to nearest)."""
        self.emit(0x4E61A800 | (_check_reg(vn) << 5) | _check_reg(vd))

    def add_2d(self, vd: int, vn: int, vm: int) -> None:
        """ADD Vd.2D, Vn.2D, Vm.2D (2x 64-bit integer vector add)."""
        self.emit(0x4EE08400 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def sub_2d(self, vd: int, vn: int, vm: int) -> None:
        """SUB Vd.2D, Vn.2D, Vm.2D (2x 64-bit integer vector subtract)."""
        self.emit(0x6EE08400 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def shl_2d_imm(self, vd: int, vn: int, shift: int) -> None:
        """SHL Vd.2D, Vn.2D, #shift (2x 64-bit integer logical shift left)."""
        assert 0 <= shift <= 63
        self.emit(0x4F405400 | ((shift & 63) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def sshr_2d_imm(self, vd: int, vn: int, shift: int) -> None:
        """SSHR Vd.2D, Vn.2D, #shift (2x 64-bit signed arithmetic shift right, 1..64)."""
        assert 1 <= shift <= 64
        imm = 128 - shift
        self.emit(0x4F000400 | (imm << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def ushr_2d_imm(self, vd: int, vn: int, shift: int) -> None:
        """USHR Vd.2D, Vn.2D, #shift (2x 64-bit unsigned logical shift right, 1..64)."""
        assert 1 <= shift <= 64
        imm = 128 - shift
        self.emit(0x6F000400 | (imm << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def cmeq_2d(self, vd: int, vn: int, vm: int) -> None:
        """CMEQ Vd.2D, Vn.2D, Vm.2D (2x 64-bit integer equality mask)."""
        self.emit(0x6EE08C00 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fneg_2d(self, vd: int, vn: int) -> None:
        """FNEG Vd.2D, Vn.2D (2x FP64 negate)."""
        self.emit(0x6EE0F800 | (_check_reg(vn) << 5) | _check_reg(vd))

    def fabs_2d(self, vd: int, vn: int) -> None:
        """FABS Vd.2D, Vn.2D (2x FP64 absolute value)."""
        self.emit(0x4EE0F800 | (_check_reg(vn) << 5) | _check_reg(vd))

    def scvtf_2d(self, vd: int, vn: int) -> None:
        """SCVTF Vd.2D, Vn.2D (2x signed int64 -> 2x FP64)."""
        self.emit(0x4E61D800 | (_check_reg(vn) << 5) | _check_reg(vd))

    def fcmgt_2d(self, vd: int, vn: int, vm: int) -> None:
        """FCMGT Vd.2D, Vn.2D, Vm.2D (2x FP64 greater-than mask)."""
        self.emit(0x6EE0E400 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fcmge_2d(self, vd: int, vn: int, vm: int) -> None:
        """FCMGE Vd.2D, Vn.2D, Vm.2D (2x FP64 greater-than-or-equal mask)."""
        self.emit(0x6E60E400 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fcmle_2d_zero(self, vd: int, vn: int) -> None:
        """FCMLE Vd.2D, Vn.2D, #0.0 (2x FP64 less-than-or-equal-to-zero mask)."""
        self.emit(0x6EE0D800 | (_check_reg(vn) << 5) | _check_reg(vd))

    def bsl_16b(self, vd: int, vn: int, vm: int) -> None:
        """BSL Vd.16B, Vn.16B, Vm.16B (bitwise select: Vd ? Vn : Vm)."""
        self.emit(0x6E601C00 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def bic_v16b(self, vd: int, vn: int, vm: int) -> None:
        """BIC Vd.16B, Vn.16B, Vm.16B (Vn & ~Vm)."""
        self.emit(0x4E601C00 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fcsel_d(self, dd: int, dn: int, dm: int, cond: str) -> None:
        """FCSEL Dd, Dn, Dm, cond (scalar FP64 conditional select)."""
        cc = COND[cond.lower()]
        self.emit(0x1E600C00 | (_check_reg(dm) << 16) | (cc << 12) | (_check_reg(dn) << 5) | _check_reg(dd))

    def fmaxp_d(self, dd: int, vn: int) -> None:
        """FMAXP Dd, Vn.2D (pairwise FP64 max of 2 SIMD lanes -> scalar Dd)."""
        self.emit(0x7E70F800 | (_check_reg(vn) << 5) | _check_reg(dd))

    def ins_d_from_x(self, vd: int, lane: int, xn: int) -> None:
        """INS Vd.D[lane], Xn (insert 64-bit GP reg into NEON lane)."""
        assert lane in (0, 1)
        imm5 = 0b01000 | (lane << 4)
        self.emit(0x4E001C00 | (imm5 << 16) | (_check_reg(xn) << 5) | _check_reg(vd))

    def fmax_2d(self, vd: int, vn: int, vm: int) -> None:
        """FMAX Vd.2D, Vn.2D, Vm.2D."""
        self.emit(0x4E60F400 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fmin_2d(self, vd: int, vn: int, vm: int) -> None:
        """FMIN Vd.2D, Vn.2D, Vm.2D."""
        self.emit(0x4EE0F400 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def ld1r_2d(self, vt: int, rn: int) -> None:
        """LD1R {Vt.2D}, [Xn] (load single FP64 and replicate across both lanes)."""
        self.emit(0x4D40CC00 | (_check_reg(rn) << 5) | _check_reg(vt))

    def fmla_2d_elem0(self, vd: int, vn: int, vm: int) -> None:
        """FMLA Vd.2D, Vn.2D, Vm.D[0] (fused multiply-add by scalar lane 0)."""
        self.emit(0x4FC01000 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fmls_2d_elem0(self, vd: int, vn: int, vm: int) -> None:
        """FMLS Vd.2D, Vn.2D, Vm.D[0] (fused multiply-subtract by scalar lane 0)."""
        self.emit(0x4FC05000 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def fmul_2d_elem0(self, vd: int, vn: int, vm: int) -> None:
        """FMUL Vd.2D, Vn.2D, Vm.D[0] (multiply by scalar lane 0)."""
        self.emit(0x4FC09000 | (_check_reg(vm) << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def align_code(self, align_bytes: int = 16) -> None:
        """Pad code stream with NOPs to align_bytes boundary for clean fetch groups."""
        while (len(self.words) * 4) % align_bytes != 0:
            self.nop()

    def fmax_d(self, dd: int, dn: int, dm: int) -> None:
        """FMAX Dd, Dn, Dm (IEEE-754 scalar FP64 max; propagates NaN)."""
        self.emit(0x1E604800 | (_check_reg(dm) << 16) | (_check_reg(dn) << 5) | _check_reg(dd))

    def fmin_d(self, dd: int, dn: int, dm: int) -> None:
        """FMIN Dd, Dn, Dm (IEEE-754 scalar FP64 min; propagates NaN)."""
        self.emit(0x1E605800 | (_check_reg(dm) << 16) | (_check_reg(dn) << 5) | _check_reg(dd))

    def mrs_cntvct(self, xt: int) -> None:
        """MRS Xt, CNTVCT_EL0 (read Apple Silicon hardware virtual cycle counter)."""
        self.emit(0xD53BE040 | _check_reg(xt))

    def mrs_cntfrq(self, xt: int) -> None:
        """MRS Xt, CNTFRQ_EL0 (read hardware counter frequency in Hz)."""
        self.emit(0xD53BE000 | _check_reg(xt))

    def faddp_d(self, dd: int, vn: int) -> None:
        """FADDP Dd, Vn.2D (horizontal sum of 2 FP64 SIMD lanes -> scalar Dd)."""
        self.emit(0x7E70D800 | (_check_reg(vn) << 5) | _check_reg(dd))

    def ins_d_from_d0(self, vd: int, lane: int, vn: int) -> None:
        """INS Vd.D[lane], Vn.D[0]"""
        assert lane in (0, 1)
        imm5 = 0b01000 | (lane << 4)
        self.emit(0x6E000400 | (imm5 << 16) | (_check_reg(vn) << 5) | _check_reg(vd))

    def umov_x_d1(self, xd: int, vn: int) -> None:
        """UMOV Xd, Vn.D[1] (extract lane 1 of NEON 2D register to Xd)."""
        self.emit(0x4E183C00 | (_check_reg(vn) << 5) | _check_reg(xd))

    # ---------------- PC-Relative Addressing & Control Flow ----------------

    def adr(self, rd: int, label_name: str) -> None:
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            if not (-(1 << 20) <= rel_bytes < (1 << 20)):
                raise ValueError(f"ADR target {label_name} out of range: {rel_bytes}")
            immlo = rel_bytes & 3
            immhi = (rel_bytes >> 2) & 0x7FFFF
            return 0x10000000 | (immlo << 29) | (immhi << 5) | _check_reg(rd)

        self._fixups.append((idx, label_name, _patch))

    def ldr_d_lit(self, dt: int, label_name: str) -> None:
        """LDR Dt, label (PC-relative 64-bit FP64 literal load from rodata)."""
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            assert rel_bytes % 4 == 0 and -(1 << 20) <= rel_bytes < (1 << 20)
            imm19 = (rel_bytes >> 2) & 0x7FFFF
            return 0x5C000000 | (imm19 << 5) | _check_reg(dt)

        self._fixups.append((idx, label_name, _patch))

    def ldr_s_lit(self, st: int, label_name: str) -> None:
        """LDR St, label (PC-relative 32-bit FP32 literal load from rodata)."""
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            assert rel_bytes % 4 == 0 and -(1 << 20) <= rel_bytes < (1 << 20)
            imm19 = (rel_bytes >> 2) & 0x7FFFF
            return 0x1C000000 | (imm19 << 5) | _check_reg(st)

        self._fixups.append((idx, label_name, _patch))

    def ldr_q_lit(self, qt: int, label_name: str) -> None:
        """LDR Qt, label (PC-relative 128-bit NEON literal load from rodata)."""
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            assert rel_bytes % 4 == 0 and -(1 << 20) <= rel_bytes < (1 << 20)
            imm19 = (rel_bytes >> 2) & 0x7FFFF
            return 0x9C000000 | (imm19 << 5) | _check_reg(qt)

        self._fixups.append((idx, label_name, _patch))

    def b(self, label_name: str) -> None:
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            assert rel_bytes % 4 == 0
            imm26 = (rel_bytes >> 2) & 0x3FFFFFF
            return 0x14000000 | imm26

        self._fixups.append((idx, label_name, _patch))

    def bl(self, label_name: str) -> None:
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            assert rel_bytes % 4 == 0
            imm26 = (rel_bytes >> 2) & 0x3FFFFFF
            return 0x94000000 | imm26

        self._fixups.append((idx, label_name, _patch))

    def b_cond(self, cond: str, label_name: str) -> None:
        cc = COND[cond.lower()]
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            assert rel_bytes % 4 == 0 and -(1 << 20) <= rel_bytes < (1 << 20)
            imm19 = (rel_bytes >> 2) & 0x7FFFF
            return 0x54000000 | (imm19 << 5) | cc

        self._fixups.append((idx, label_name, _patch))

    def cbz(self, rt: int, label_name: str) -> None:
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            assert rel_bytes % 4 == 0 and -(1 << 20) <= rel_bytes < (1 << 20)
            imm19 = (rel_bytes >> 2) & 0x7FFFF
            return 0xB4000000 | (imm19 << 5) | _check_reg(rt)

        self._fixups.append((idx, label_name, _patch))

    def cbnz(self, rt: int, label_name: str) -> None:
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            assert rel_bytes % 4 == 0 and -(1 << 20) <= rel_bytes < (1 << 20)
            imm19 = (rel_bytes >> 2) & 0x7FFFF
            return 0xB5000000 | (imm19 << 5) | _check_reg(rt)

        self._fixups.append((idx, label_name, _patch))

    def tbz(self, rt: int, bit: int, label_name: str) -> None:
        """TBZ Xt, #bit, label."""
        assert 0 <= bit < 64
        b5 = (bit >> 5) & 1
        b40 = bit & 0x1F
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            assert rel_bytes % 4 == 0 and -(1 << 15) <= rel_bytes < (1 << 15)
            imm14 = (rel_bytes >> 2) & 0x3FFF
            return 0x36000000 | (b5 << 31) | (b40 << 19) | (imm14 << 5) | _check_reg(rt)

        self._fixups.append((idx, label_name, _patch))

    def tbnz(self, rt: int, bit: int, label_name: str) -> None:
        """TBNZ Xt, #bit, label."""
        assert 0 <= bit < 64
        b5 = (bit >> 5) & 1
        b40 = bit & 0x1F
        idx = len(self.words)
        self.emit(0)

        def _patch(rel_bytes: int) -> int:
            assert rel_bytes % 4 == 0 and -(1 << 15) <= rel_bytes < (1 << 15)
            imm14 = (rel_bytes >> 2) & 0x3FFF
            return 0x37000000 | (b5 << 31) | (b40 << 19) | (imm14 << 5) | _check_reg(rt)

        self._fixups.append((idx, label_name, _patch))

    def ret(self, rn: int = LR) -> None:
        self.emit(0xD65F0000 | (_check_reg(rn) << 5))

    def svc(self, imm16: int = 0x80) -> None:
        self.emit(0xD4000001 | ((imm16 & 0xFFFF) << 5))

    def nop(self) -> None:
        self.emit(0xD503201F)

    def isb(self) -> None:
        """ISB SY (instruction synchronization barrier before CNTVCT_EL0 reads)."""
        self.emit(0xD5033FDF)

    # ---------------- Finalize Pass ----------------

    def assemble(self) -> tuple[bytes, int]:
        """Resolve all labels/rodata offsets and return (machine_code_plus_rodata, code_byte_len)."""
        # Align rodata to 16 bytes after code
        while (len(self.words) * 4) % 16 != 0:
            self.nop()
        code_len = len(self.words) * 4
        all_labels = dict(self.labels)
        for name, ro_off in self._rodata_labels.items():
            all_labels[name] = code_len + ro_off

        resolved = list(self.words)
        for idx, target, patch_fn in self._fixups:
            if target not in all_labels:
                raise KeyError(f"Unresolved label: {target}")
            rel_bytes = all_labels[target] - (idx * 4)
            resolved[idx] = patch_fn(rel_bytes) & 0xFFFFFFFF

        raw_code = b"".join(struct.pack("<I", w) for w in resolved)
        return raw_code + bytes(self.rodata), code_len
