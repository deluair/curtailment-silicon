#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

if python3 -c "import pytest, numpy, matplotlib" >/dev/null 2>&1; then
    PY_RUN=(python3)
elif command -v uv >/dev/null 2>&1; then
    PY_RUN=(uv run --no-project --with pytest --with numpy --with matplotlib python3)
else
    echo "ERROR: Python environment missing pytest/numpy/matplotlib and uv not found"
    exit 1
fi

echo "=== Gate 1: Pinned Dataset Integrity (READ-ONLY) ==="
"${PY_RUN[@]}" scripts/fetch_data.py --verify

echo "=== Gate 2: Build Raw ARM64+NEON Binary & Matched C Baselines ==="
PYTHONPATH=. "${PY_RUN[@]}" silicon/build_curtailment.py
mkdir -p build
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -mcpu=native -Wall -Wextra -Werror baselines/c/curtailment_c.c -lm -o build/curtailment_c
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/curtailment_c_simd.c -lm -o build/curtailment_c_simd
nm -u dist/curtailment_arm64
codesign -vvv dist/curtailment_arm64

echo "=== Gate 3: Binary Hygiene, Disassembly Safety & Leak Audit ==="
PYTHONPATH=. "${PY_RUN[@]}" -m pytest -q tests/test_binary_hygiene.py

echo "=== Gate 4: Strict Class A FP64 Parity & Deterministic Exit-Code Suite ==="
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONPATH=. "${PY_RUN[@]}" -m pytest -q tests/test_parity.py

echo "=== Gate 5: Linter & Local CI Hygiene Guard ==="
if command -v ruff >/dev/null 2>&1; then
    ruff check .
elif command -v uvx >/dev/null 2>&1; then
    uvx ruff check .
else
    echo "ERROR: ruff (or uvx ruff) is required for Gate 5 lint"
    exit 1
fi
if [ -d ".github/workflows" ]; then
    echo "ERROR: .github/workflows must not exist (CI Local rule)"
    exit 1
fi

echo "=== Gate 6: Benchmark JSON, ARM64 Receipt, C Baselines, README & Chart Consistency Check ==="
python3 - <<'PY'
import hashlib, json, os, pathlib, struct

b = json.loads(pathlib.Path("data/benchmark_results.json").read_text(encoding="utf-8"))

# 1. Deterministic ARM64 binary SHA-256 and byte-size pinning
arm_p = pathlib.Path("dist/curtailment_arm64")
actual_arm_sha = hashlib.sha256(arm_p.read_bytes()).hexdigest()
actual_arm_sz = arm_p.stat().st_size
assert b["binaries"]["arm64"]["sha256"] == actual_arm_sha, (
    f"benchmark_results.json arm64 sha256 mismatch: {b['binaries']['arm64']['sha256']} != {actual_arm_sha}"
)
assert b["binaries"]["arm64"]["total_bytes"] == actual_arm_sz, (
    f"benchmark_results.json arm64 size mismatch: {b['binaries']['arm64']['total_bytes']} != {actual_arm_sz}"
)
assert 0 < actual_arm_sz <= 65536, f"Binary size exceeds 65,536 B: {actual_arm_sz}"

# 2. Non-brittle check for local Clang -mcpu=native C baselines (hashes vary across Xcode/chip versions)
for key, rel in (("neon_c", "build/curtailment_c_simd"), ("scalar_c", "build/curtailment_c")):
    p = pathlib.Path(rel)
    assert p.is_file() and os.access(p, os.X_OK) and p.stat().st_size > 4096, f"Missing/invalid C binary: {rel}"
    assert key in b["binaries"] and len(b["binaries"][key]["sha256"]) == 64

# 3. Visual assets check
png = pathlib.Path("assets/curtailment_benchmark.png")
assert png.exists() and png.stat().st_size > 20000, "Missing or tiny benchmark PNG"
raw_png = png.read_bytes()
assert raw_png[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG magic"
w, h = struct.unpack(">II", raw_png[16:24])
assert w >= 2000 and h >= 1000, f"Unexpected PNG dimensions: {w}x{h}"

hdr = pathlib.Path("assets/header.jpg")
assert hdr.exists() and hdr.stat().st_size > 20000, "Missing or tiny header JPG"

# 4. Parity class check across all engines
p = b["parity"]
for k in (
    "caiso_2024_vs_oracle_class",
    "caiso_2025_vs_oracle_class",
    "neon_c_vs_oracle_class",
    "scalar_c_vs_oracle_class",
    "arm64_vs_neon_c_class",
    "arm64_vs_scalar_c_class",
):
    assert p[k] == "A", f"Parity gate failed for {k}: {p[k]}"

sp = b["benchmarks"]["caiso_2024_full_year"]["speedups"]
nat24 = b["benchmarks"]["caiso_2024_full_year"]["native"]
assert nat24["arm64"]["median_ms"] <= nat24["neon_c"]["median_ms"], (
    f"ARM64 ({nat24['arm64']['median_ms']} ms) slower than NEON-C ({nat24['neon_c']['median_ms']} ms)"
)

# 5. Cross-check README.md headline, benchmark, seasonal, and EIA figures against benchmark_results.json
readme = pathlib.Path("README.md").read_text(encoding="utf-8")
eia = b["empirical"]["caiso_2025_eia_battery_details"]
jm24 = b["empirical"]["caiso_2024_jan_may_summary"]
s25 = b["empirical"]["caiso_2025_spring_summary"]
expected_tokens = [
    f"{actual_arm_sz:,} B",
    actual_arm_sha,
    f"{nat24['arm64']['median_ms']:.2f} ms",
    f"{nat24['neon_c']['median_ms']:.2f} ms",
    f"{nat24['scalar_c']['median_ms']:.2f} ms",
    f"{sp['arm64_vs_neon_c']:.2f}x",
    f"{sp['arm64_vs_scalar_c']:.2f}x",
    f"{jm24['solar_value_factor']:.3f}",
    f"{s25['solar_value_factor']:.3f}",
    f"{jm24['system_curt_share'] * 100:.2f}%",
    f"{s25['system_curt_share'] * 100:.2f}%",
    f"${eia['arbitrage_spread_usd']:.2f}/MWh",
    f"{eia['neg_price_charge_share_pct']:.2f}%",
]
for tok in expected_tokens:
    assert tok in readme, f"README.md missing JSON-verified figure: {tok!r}"

print(
    f"  OK binary={actual_arm_sz:,} B | {png.name} ({w}x{h}, {png.stat().st_size:,} B) | "
    f"ARM64={nat24['arm64']['median_ms']:.2f} ms vs NEON-C={nat24['neon_c']['median_ms']:.2f} ms ({sp['arm64_vs_neon_c']:.2f}x), "
    f"Scalar-C={nat24['scalar_c']['median_ms']:.2f} ms ({sp['arm64_vs_scalar_c']:.2f}x), "
    f"NumPy={sp['arm64_vs_numpy']:.1f}x, Python(batt)={sp['arm64_vs_python_loop']:,.0f}x | "
    f"Parity=A (all 6 pairs) | README cross-check PASS"
)
PY

echo "=== ALL 6 GATES PASSED ==="
