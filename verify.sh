#!/bin/sh
# Run from an extracted copy with Python, NumPy, pandas, PyTorch and XeLaTeX.
set -eu
cd "$(dirname "$0")"
mkdir -p build
cp data/paired_summary.csv build/paired_expected.csv
python3 code/check_pair.py
cmp data/paired_summary.csv build/paired_expected.csv
python3 code/check_results.py
python3 code/test_lab1b.py
python3 code/test_branches.py
sh build.sh
grep -q '(5 pages)' build/pass2.log
if grep -Eq 'Overfull|Missing character' build/pass2.log; then
  echo "Check page layout and fonts in build/pass2.log" >&2
  exit 1
fi
echo "PASS  report built in five pages"
