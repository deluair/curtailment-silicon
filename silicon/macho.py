"""Raw macOS ARM64 Mach-O 64-bit executable emitter with inline SHA-256 LC_CODE_SIGNATURE.

Produces standalone Apple Silicon executables directly from raw machine-code bytes:
zero clang, zero as, zero ld, zero codesign, zero libc calls (direct XNU svc #0x80).
"""

from __future__ import annotations

import hashlib
import pathlib
import struct

PAGE_SIZE_ARM64 = 0x4000  # 16 KiB Apple Silicon VM page
CS_PAGE_SIZE = 4096  # 4 KiB CodeDirectory hash page


def _seg64(
    name: str,
    vmaddr: int,
    vmsize: int,
    fileoff: int,
    filesize: int,
    maxprot: int,
    initprot: int,
    sects: bytes = b"",
) -> bytes:
    nsects = len(sects) // 80
    return (
        struct.pack(
            "<II16sQQQQIIII",
            0x19,  # LC_SEGMENT_64
            72 + len(sects),
            name.encode("ascii").ljust(16, b"\x00"),
            vmaddr,
            vmsize,
            fileoff,
            filesize,
            maxprot,
            initprot,
            nsects,
            0,
        )
        + sects
    )


def _sect64(
    sectname: str,
    segname: str,
    addr: int,
    size: int,
    offset: int,
    align: int,
    flags: int,
) -> bytes:
    return struct.pack(
        "<16s16sQQIIIIIIII",
        sectname.encode("ascii").ljust(16, b"\x00"),
        segname.encode("ascii").ljust(16, b"\x00"),
        addr,
        size,
        offset,
        align,
        0,
        0,
        flags,
        0,
        0,
        0,
    )


def _str_cmd(cmd_id: int, value: str) -> bytes:
    raw = value.encode("ascii") + b"\x00"
    pad = (8 - ((12 + len(raw)) % 8)) % 8
    return struct.pack("<III", cmd_id, 12 + len(raw) + pad, 12) + raw + b"\x00" * pad


def _dylib_cmd(path: str) -> bytes:
    raw = path.encode("ascii") + b"\x00"
    pad = (8 - ((24 + len(raw)) % 8)) % 8
    return (
        struct.pack("<IIIIII", 0xC, 24 + len(raw) + pad, 24, 2, 0x054B0000, 0x00010000) + raw + b"\x00" * pad
    )


def build_adhoc_codesig(img_before_sig: bytes, text_seg_size: int, identifier: str) -> bytes:
    """Emit a spec-compliant macOS ad-hoc CS_SuperBlob with SHA-256 page hashes."""
    n_pages = (len(img_before_sig) + CS_PAGE_SIZE - 1) // CS_PAGE_SIZE
    hashes = b"".join(
        hashlib.sha256(img_before_sig[i * CS_PAGE_SIZE : (i + 1) * CS_PAGE_SIZE]).digest()
        for i in range(n_pages)
    )
    ident_b = identifier.encode("ascii") + b"\x00"
    cd_hdr_size = 88
    ident_off = cd_hdr_size
    hash_off = ident_off + len(ident_b)
    cd_len = hash_off + len(hashes)
    cd = (
        struct.pack(
            ">IIIIIIIIIBBBBIIIIQQQQ",
            0xFADE0C02,  # CSMAGIC_CODEDIRECTORY
            cd_len,
            0x00020400,  # version 2.4
            0x00020002,  # CS_ADHOC | CS_LINKER_SIGNED
            hash_off,
            ident_off,
            0,  # nSpecialSlots
            n_pages,  # nCodeSlots
            len(img_before_sig),  # codeLimit
            32,  # hashSize (SHA-256)
            2,  # hashType (SHA-256)
            0,  # platform
            12,  # log2(4096)
            0,
            0,
            0,
            0,  # spare2, scatterOffset, teamOffset, spare3
            0,  # codeLimit64
            0,  # execSegBase
            text_seg_size,  # execSegLimit
            1,  # CS_EXECSEG_MAIN_BINARY
        )
        + ident_b
        + hashes
    )
    return struct.pack(">IIIII", 0xFADE0CC0, 20 + len(cd), 1, 0, 20) + cd


def emit_macho_arm64(
    machine_bytes: bytes,
    code_len: int,
    out_path: pathlib.Path,
    identifier: str | None = None,
    bss_size: int = 0,
) -> dict:
    """Wrap raw ARM64 machine code + rodata into a signed standalone macOS Mach-O executable."""
    ident = identifier or out_path.stem
    code_file_off = 0x1000
    text_end = code_file_off + len(machine_bytes)
    text_seg_size = ((text_end + PAGE_SIZE_ARM64 - 1) // PAGE_SIZE_ARM64) * PAGE_SIZE_ARM64

    # Optional __DATA segment for static scratchpad / BSS (page-aligned)
    has_data = bss_size > 0
    data_vmsize = ((bss_size + PAGE_SIZE_ARM64 - 1) // PAGE_SIZE_ARM64) * PAGE_SIZE_ARM64 if has_data else 0
    linkedit_file_off = text_seg_size
    linkedit_vmaddr = 0x100000000 + text_seg_size + data_vmsize

    text_sect = _sect64(
        "__text",
        "__TEXT",
        0x100000000 + code_file_off,
        code_len,
        code_file_off,
        2,
        0x80000400,  # S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS
    )
    const_len = len(machine_bytes) - code_len
    sects_text = text_sect
    if const_len > 0:
        sects_text += _sect64(
            "__const",
            "__TEXT",
            0x100000000 + code_file_off + code_len,
            const_len,
            code_file_off + code_len,
            4,
            0,
        )

    # First pass to measure signature length
    sig_len = len(build_adhoc_codesig(b"\x00" * linkedit_file_off, text_seg_size, ident))

    cmds_list = [
        _seg64("__PAGEZERO", 0, 0x100000000, 0, 0, 0, 0),
        _seg64("__TEXT", 0x100000000, text_seg_size, 0, text_seg_size, 5, 5, sects_text),
    ]
    if has_data:
        bss_sect = _sect64("__bss", "__DATA", 0x100000000 + text_seg_size, data_vmsize, 0, 4, 0x1)
        cmds_list.append(_seg64("__DATA", 0x100000000 + text_seg_size, data_vmsize, 0, 0, 3, 3, bss_sect))
    cmds_list.extend(
        [
            _seg64("__LINKEDIT", linkedit_vmaddr, PAGE_SIZE_ARM64, linkedit_file_off, sig_len, 1, 1),
            _str_cmd(0xE, "/usr/lib/dyld"),
            _dylib_cmd("/usr/lib/libSystem.B.dylib"),
            struct.pack("<IIIIII", 0x32, 24, 1, 0x000E0000, 0x000E0000, 0),  # LC_BUILD_VERSION macOS 14.0
            struct.pack("<IIIIII", 0x2, 24, 0, 0, 0, 0),  # LC_SYMTAB
            struct.pack("<II" + "I" * 18, 0xB, 80, *([0] * 18)),  # LC_DYSYMTAB
            struct.pack("<IIQQ", 0x80000028, 24, code_file_off, 0),  # LC_MAIN entryoff
            struct.pack("<IIII", 0x1D, 16, linkedit_file_off, sig_len),  # LC_CODE_SIGNATURE
        ]
    )
    cmds = b"".join(cmds_list)
    hdr = struct.pack(
        "<IIIIIIII",
        0xFEEDFACF,  # MH_MAGIC_64
        0x0100000C,  # CPU_TYPE_ARM64
        0,  # CPU_SUBTYPE_ARM64_ALL
        2,  # MH_EXECUTE
        len(cmds_list),
        len(cmds),
        0x00200085,  # MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE
        0,
    )
    if len(hdr) + len(cmds) > code_file_off:
        raise ValueError("Mach-O load commands exceed 0x1000 header budget")

    img = bytearray(linkedit_file_off)
    img[0 : len(hdr)] = hdr
    img[len(hdr) : len(hdr) + len(cmds)] = cmds
    img[code_file_off : code_file_off + len(machine_bytes)] = machine_bytes

    sig = build_adhoc_codesig(bytes(img), text_seg_size, ident)
    full_bin = bytes(img) + sig
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(full_bin)
    out_path.chmod(0o755)

    return {
        "binary": str(out_path),
        "total_bytes": len(full_bin),
        "code_bytes": code_len,
        "instruction_count": code_len // 4,
        "rodata_bytes": const_len,
        "sha256": hashlib.sha256(full_bin).hexdigest(),
    }
