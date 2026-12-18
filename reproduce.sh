#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif [[ -x ".venv_mac/bin/python" ]]; then
  PY=".venv_mac/bin/python"
elif [[ -x ".venv/bin/python" ]]; then
  PY=".venv/bin/python"
else
  PY="python3"
fi
MODE="${1:---quick}"
if [[ "$MODE" != "--quick" && "$MODE" != "--full" ]]; then
  echo "Usage: ./reproduce.sh [--quick | --full]"
  exit 2
fi

echo "[reproduce ($MODE)] 1/4 Compile C++17 RR/IMM/OPIM-C/V1/V2 shared solver..."
c++ -O3 -std=c++17 -shared -fPIC src/cpp_imm/rr_solver.cpp -o src/cpp_imm/rr_solver.so -pthread
c++ -O3 -std=c++17 src/cpp_imm/imm_solver.cpp -o src/cpp_imm/imm_solver -pthread

echo "[reproduce ($MODE)] 2/4 Run automated unit, causality, exact-opt, & hygiene tests..."
"$PY" -m unittest discover -s tests -v

if [[ "$MODE" == "--full" ]]; then
  echo "[reproduce (--full)] 3/5 Creating fresh immutable run directory & regenerating full benchmark suite..."
  RUN_DIR="$("$PY" -c 'from src.run_manifest import create_run_dir, collect_hardware_env; import json; rd = create_run_dir("full_reproduce", set_as_paper_run=False); (rd / "environment.json").write_text(json.dumps(collect_hardware_env(), indent=2)); print(rd)')"
  "$PY" -m src.master_revision_suite --run-dir "$RUN_DIR" --skip-manifest
  "$PY" -m src.large_network_rr_benchmark --run-dir "$RUN_DIR"
  "$PY" -m src.residual_and_regime_check --run-dir "$RUN_DIR"
  "$PY" -m src.askubuntu_recall_diagnostic --run-dir "$RUN_DIR"
  "$PY" -m src.peer_review_experiments --part all --run-dir "$RUN_DIR"
  "$PY" -m src.top_venue_additions --parts all --run-dir "$RUN_DIR"
  echo "[reproduce (--full)] 4/5 Finalize run manifest & publish PAPER_RUN_ID.txt..."
  "$PY" -m src.run_manifest --run-dir "$RUN_DIR" --tag full_reproduce --strict-artifacts --publish
  echo "[reproduce (--full)] 5/5 Rebuild LaTeX tables, figures, DOCX, PPTX, & run_dir artifacts..."
  "$PY" -m src.build_all_artifacts --run-dir "$RUN_DIR"
else
  echo "[reproduce (--quick)] 3/4 Run quick smoke benchmark..."
  "$PY" -m src.quick_reproduce
  echo "[reproduce (--quick)] 4/4 Rebuild LaTeX tables, figures, DOCX, PPTX, & demo summary..."
  "$PY" -m src.build_all_artifacts
fi
echo "[reproduce ($MODE)] Done cleanly."
