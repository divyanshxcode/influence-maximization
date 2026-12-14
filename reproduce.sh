#!/usr/bin/env bash
set -euo pipefail

PY="${PYTHON:-python3}"
echo "[reproduce] 1/4 Compile C++17 RR/IMM/OPIM-C/V1/V2 shared solver..."
c++ -O3 -std=c++17 -shared -fPIC src/cpp_imm/rr_solver.cpp -o src/cpp_imm/rr_solver.so -pthread
c++ -O3 -std=c++17 src/cpp_imm/imm_solver.cpp -o src/cpp_imm/imm_solver -pthread

echo "[reproduce] 2/4 Run automated unit & causality tests..."
"$PY" -m unittest discover -s tests -v

echo "[reproduce] 3/4 Run quick smoke benchmark..."
"$PY" -m src.quick_reproduce

echo "[reproduce] 4/4 Rebuild LaTeX tables, figures, DOCX, PPTX, & demo summary..."
"$PY" -m src.build_all_artifacts
echo "[reproduce] Done cleanly."
