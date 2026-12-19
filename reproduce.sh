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
if [[ "$MODE" != "--quick" && "$MODE" != "--full" && "$MODE" != "--benchmarks-only" ]]; then
  echo "Usage: ./reproduce.sh [--quick | --full | --benchmarks-only]"
  exit 2
fi

echo "[reproduce ($MODE)] 1/4 Compile C++17 RR/IMM/OPIM-C/V1/V2 shared solver..."
c++ -O3 -std=c++17 -shared -fPIC src/cpp_imm/rr_solver.cpp -o src/cpp_imm/rr_solver.so -pthread
c++ -O3 -std=c++17 src/cpp_imm/imm_solver.cpp -o src/cpp_imm/imm_solver -pthread

echo "[reproduce ($MODE)] 2/4 Run automated unit, causality, exact-opt, & hygiene tests..."
"$PY" -m unittest discover -s tests -v

if [[ "$MODE" == "--full" || "$MODE" == "--benchmarks-only" ]]; then
  echo "[reproduce ($MODE)] 3/6 Generating full benchmark suite inside single RUN_DIR..."
  RUN_DIR="$("$PY" -c 'from src.run_manifest import create_run_dir, collect_hardware_env; import json; rd = create_run_dir("full_reproduce", set_as_paper_run=False); (rd / "environment.json").write_text(json.dumps(collect_hardware_env(), indent=2) + "\n"); print(rd)')"
  "$PY" -m src.master_revision_suite --run-dir "$RUN_DIR" --skip-manifest
  "$PY" -m src.large_network_rr_benchmark --run-dir "$RUN_DIR"
  "$PY" -m src.residual_and_regime_check --run-dir "$RUN_DIR"
  "$PY" -m src.askubuntu_recall_diagnostic --run-dir "$RUN_DIR"
  "$PY" -m src.peer_review_experiments --part all --run-dir "$RUN_DIR"
  "$PY" -m src.top_venue_additions --parts all --run-dir "$RUN_DIR"
  echo "[reproduce ($MODE)] 4/6 Writing preliminary manifest (without publishing pointer yet)..."
  "$PY" -m src.run_manifest --run-dir "$RUN_DIR" --tag full_reproduce --strict-artifacts
  echo "[reproduce ($MODE)] 5/6 Building tables, figures, DOCX, PPTX, & archives..."
  "$PY" -m src.build_all_artifacts --run-dir "$RUN_DIR"
  if [[ "$MODE" == "--full" ]]; then
    TECTONIC_BIN="${TECTONIC:-}"
    if [[ -z "$TECTONIC_BIN" ]] && command -v tectonic >/dev/null 2>&1; then
      TECTONIC_BIN="$(command -v tectonic)"
    elif [[ -z "$TECTONIC_BIN" && -x ".venv_mac/bin/tectonic" ]]; then
      TECTONIC_BIN="$PWD/.venv_mac/bin/tectonic"
    elif [[ -n "$TECTONIC_BIN" ]]; then
      TECTONIC_BIN="$(cd "$(dirname "$TECTONIC_BIN")" && pwd)/$(basename "$TECTONIC_BIN")"
    fi
    if [[ -z "$TECTONIC_BIN" || ! -x "$TECTONIC_BIN" ]]; then
      echo "ERROR: --full requires tectonic (set TECTONIC or install tectonic); refusing to publish incomplete PDFs. Use --benchmarks-only otherwise." >&2
      exit 1
    fi
    (cd paper && "$TECTONIC_BIN" -X compile main.tex && "$TECTONIC_BIN" -X compile main_8page_submission.tex && "$TECTONIC_BIN" -X compile supplementary_appendix.tex)
    "$PY" -c "from src.build_all_artifacts import build_submission_zips; build_submission_zips()"
  else
    echo "[reproduce (--benchmarks-only)] Skipping PDF recompilation; tables/figures/docs regenerated cleanly."
  fi
  echo "[reproduce ($MODE)] 6/6 Finalizing manifest hashes & atomically publishing PAPER_RUN_ID.txt..."
  "$PY" -m src.run_manifest --run-dir "$RUN_DIR" --tag full_reproduce --strict-artifacts --publish
else
  echo "[reproduce (--quick)] 3/4 Run quick smoke benchmark..."
  "$PY" -m src.quick_reproduce
  echo "[reproduce (--quick)] 4/4 Rebuild LaTeX tables, figures, DOCX, PPTX, & demo summary..."
  "$PY" -m src.build_all_artifacts
fi
echo "[reproduce ($MODE)] Done cleanly."
