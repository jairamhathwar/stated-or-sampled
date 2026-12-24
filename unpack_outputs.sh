#!/bin/bash
# Unpack released outputs (<run dir>__<model tag>.jsonl.gz) into RUNS/<run dir>/<model tag>/samples.jsonl
# usage: bash unpack_outputs.sh OUTPUTS_DIR RUNS_DIR
set -euo pipefail
src=$1; dst=$2
for f in "$src"/*.jsonl.gz; do
  name=$(basename "$f" .jsonl.gz)
  dir="$dst/${name//__//}"
  mkdir -p "$dir"
  gunzip -c "$f" > "$dir/samples.jsonl"
done
echo "unpacked $(ls "$src"/*.jsonl.gz | wc -l) runs into $dst"
