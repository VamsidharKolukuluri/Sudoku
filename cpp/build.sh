#!/usr/bin/env bash
# Fetch Lloyd & Amos's ACS code at a pinned commit and build our driver
# (cpp/acs_hybrid.cpp) against it, OUTSIDE this repository.
#
# Their repository (github.com/huwlloyd-mmu/sudoku_acs) has no licence file,
# so its code is not copied into this repo: it is cloned into BUILD_DIR and
# compiled there, unmodified.
#
#   cpp/build.sh [BUILD_DIR]      # default: $SUDOKU_ACS_DIR or ${TMPDIR:-/tmp}/sudoku_acs
#
# Produces BUILD_DIR/acs_hybrid (and their own BUILD_DIR/sudokusolver).
set -euo pipefail

COMMIT=5181658dd674731029e7703241cfd22c3d3c936d
URL=https://github.com/huwlloyd-mmu/sudoku_acs.git
HERE="$(cd "$(dirname "$0")" && pwd)"
DIR="${1:-${SUDOKU_ACS_DIR:-${TMPDIR:-/tmp}/sudoku_acs}}"
CXX="${CXX:-c++}"

if [ ! -d "$DIR/.git" ]; then
    git clone -q "$URL" "$DIR"
fi
git -C "$DIR" fetch -q origin "$COMMIT" 2>/dev/null || true
git -C "$DIR" checkout -q "$COMMIT"
if [ -n "$(git -C "$DIR" status --porcelain --untracked-files=no)" ]; then
    echo "error: $DIR has local modifications" >&2
    exit 1
fi

mkdir -p "$DIR/obj"
for f in board sudokuant sudokuantsystem backtracksearch solvermain; do
    "$CXX" -c -O3 -std=c++11 "$DIR/src/$f.cpp" -o "$DIR/obj/$f.o"
done
# Their own command-line solver (as their Makefile builds it).
"$CXX" -o "$DIR/sudokusolver" "$DIR"/obj/{board,sudokuant,sudokuantsystem,backtracksearch,solvermain}.o
# Our driver, linked against their unmodified objects.
"$CXX" -O3 -std=c++17 -I"$DIR/src" "$HERE/acs_hybrid.cpp" \
    "$DIR"/obj/{board,sudokuant,sudokuantsystem}.o -o "$DIR/acs_hybrid"
echo "$DIR/acs_hybrid"
