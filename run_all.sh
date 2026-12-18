#!/usr/bin/env bash
# Recomputes every number, table and figure-data file of the paper from results/.
# Uses only the Python standard library.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p output
for s in multiseed multiseed_tables paper_tables large large_equaltime ablation_decoding; do
  echo ">> $s.py"
  python3 "$s.py" > "output/$s.txt"
done
python3 equaltime.py ../results/main_seed0/run.log ../results/main_seed0_equaltime_ils15/run.log > output/equaltime_main.txt
python3 paper_figures.py figdata > output/paper_figures.txt
echo "done: see analysis/output/ and analysis/figdata/"
