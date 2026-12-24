#!/usr/bin/env bash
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

echo "=== Gate 6: Benchmark JSON, All-3 Binary Receipts & Visual Consistency Check ==="
python3 - <<'PY'
import hashlib, json, pathlib, struct

b = json.loads(pathlib.Path("data/benchmark_results.json").read_text(encoding="utf-8"))
for key, rel in (
    ("arm64", "dist/curtailment_arm64"),
    ("neon_c", "build/curtailment_c_simd"),
    ("scalar_c", "build/curtailment_c"),
):
    p = pathlib.Path(rel)
    actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
    actual_sz = p.stat().st_size
    assert b["binaries"][key]["sha256"] == actual_sha, (
        f"benchmark_results.json {key} sha256 mismatch: {b['binaries'][key]['sha256']} != {actual_sha}"
    )
    assert b["binaries"][key]["total_bytes"] == actual_sz, (
        f"benchmark_results.json {key} size mismatch: {b['binaries'][key]['total_bytes']} != {actual_sz}"
    )

arm_sz = pathlib.Path("dist/curtailment_arm64").stat().st_size
assert 0 < arm_sz <= 65536, f"Binary size exceeds 65,536 B: {arm_sz}"

png = pathlib.Path("assets/curtailment_benchmark.png")
assert png.exists() and png.stat().st_size > 20000, "Missing or tiny benchmark PNG"
raw_png = png.read_bytes()
assert raw_png[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG magic"
w, h = struct.unpack(">II", raw_png[16:24])
assert w >= 2000 and h >= 1000, f"Unexpected PNG dimensions: {w}x{h}"

hdr = pathlib.Path("assets/header.jpg")
assert hdr.exists() and hdr.stat().st_size > 20000, "Missing or tiny header JPG"

p = b["parity"]
assert p["caiso_2024_vs_oracle_class"] == "A"
assert p["caiso_2025_vs_oracle_class"] == "A"
assert p["arm64_vs_neon_c_class"] == "A"
assert p["arm64_vs_scalar_c_class"] == "A"

sp = b["benchmarks"]["caiso_2024_full_year"]["speedups"]
assert sp["arm64_vs_neon_c"] > 1.0, f"ARM64 did not beat NEON-C: {sp['arm64_vs_neon_c']}x"

print(
    f"  OK binary={arm_sz:,} B | {png.name} ({w}x{h}, {png.stat().st_size:,} B) | "
    f"ARM64 vs NEON-C={sp['arm64_vs_neon_c']:.2f}x, Scalar-C={sp['arm64_vs_scalar_c']:.2f}x, "
    f"NumPy={sp['arm64_vs_numpy']:.1f}x, Python={sp['arm64_vs_python_loop']:,.0f}x | "
    f"Parity=A/A/A/A"
)
PY

echo "=== ALL 6 GATES PASSED ==="
