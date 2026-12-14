#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p build
for pass in 1 2
do
  xelatex -interaction=nonstopmode -halt-on-error -jobname=Temporal_RoPE -output-directory=build main.tex >"build/pass$pass.log" || { tail -35 "build/pass$pass.log"; exit 1; }
done
grep -E 'Overfull|Warning|Missing character|pages' build/pass2.log || true
cp build/Temporal_RoPE.pdf .
