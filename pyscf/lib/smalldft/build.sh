#!/bin/bash
# Quick rebuild of libsmalldft.so only (needs libnp_helper.so from the pyscf/lib cmake build).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC_DIR="$ROOT/smalldft"
OUT="$ROOT/libsmalldft.so"
INC="$ROOT"
# Link against the np_helper built from this repo, never the pip install (build pyscf/lib with cmake first)
LIBDIR="${LIBDIR:-$ROOT}"
if [[ ! -f "$LIBDIR/libnp_helper.so" ]]; then
    echo "$LIBDIR/libnp_helper.so not found; build pyscf/lib first: cmake -S pyscf/lib -B pyscf/lib/build && cmake --build pyscf/lib/build" >&2
    exit 1
fi
OPENBLAS=$(ls "$LIBDIR"/libopenblas*.so 2>/dev/null | head -1)
BLAS_EXTRA=()
if [[ -n "$OPENBLAS" ]]; then
    BLAS_EXTRA=("$OPENBLAS")
else
    BLAS_EXTRA=(-lopenblas)
fi
TILE_FLAG=()
if [[ -n "${SMALLDFT_TILE:-}" ]]; then
    TILE_FLAG=(-DTILE="$SMALLDFT_TILE")
fi
gcc -shared -fPIC -O3 -fopenmp -std=c99 \
    -I"$INC" \
    "${TILE_FLAG[@]}" \
    "$SRC_DIR/small_grid.c" "$SRC_DIR/stream_grid.c" "$SRC_DIR/box_plan.c" "$SRC_DIR/j_pairs.c" -o "$OUT" \
    -L"$LIBDIR" -lnp_helper -Wl,-rpath,"$LIBDIR" -lgomp \
    "${BLAS_EXTRA[@]}"
echo "built $OUT (small_grid.c + stream_grid.c + box_plan.c + j_pairs.c)"
