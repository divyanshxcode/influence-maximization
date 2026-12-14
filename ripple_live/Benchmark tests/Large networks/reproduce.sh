#!/bin/bash
set -e
cd "$(dirname "$0")"
root="$(cd "../../../BTP_Phase1_Package" && pwd)"
py="$root/.venv_mac/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p repeats
cd "$(mktemp -d repeats/test-XXXXXX)"
cp ../../report.template ../../*.gz ../../sources.sha256 .
shasum -a 256 -c sources.sha256
"$py" -B ../../prepare.py "$root"
"$py" -B ../../public.py
"$py" -B ../../tube_prep.py
clang++ -O3 -std=c++17 -dynamiclib ../../mega.cpp -o mega.dylib
clang++ -O3 -std=c++17 ../../pinned/src/cpp_imm/imm_solver.cpp -o solver
cp -R ../../pinned .
cp solver pinned/src/cpp_imm/imm_solver
cp ../../test.py .
"$py" -B ../../validate.py
for i in 0 1 2 3; do
  "$py" -B test.py "$root" "$i" Degree Random PageRank IMM IMMcpp Hybrid50 Hybrid100 CELF Lite4
  "$py" -B test.py "$root" "$i" GLIE-GT
  "$py" -B test.py "$root" "$i" eval
done
"$py" -B ../../tube.py Degree Random PageRank IMMcpp CELF
"$py" -B ../../ranking.py "$root" Lite Full
"$py" -B ../../tube_models.py Lite Full
"$py" -B ../../tube_eval.py
"$py" -B ../../matched.py
"$py" -B ../../matched_small.py
"$py" -B ../../report.py
echo "Saved in $PWD"
