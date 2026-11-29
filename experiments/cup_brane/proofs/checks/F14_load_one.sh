#!/bin/bash
# worker of F14_load_all.sh: 15_load.py on one file with a timeout of 3600 s; summary lines to F14_logs/load_all_parts/
cd "$(dirname "$0")"
f="$1"; b=$(basename "$f" .json); OUT=F14_logs/load_all_parts
s=$(date +%s)
timeout 3600 python3 15_load.py "$f" > "$OUT/$b.full" 2>&1; rc=$?
e=$(date +%s)
{ grep -E "TOTAL|sources|negative control|no-solution|NO at" "$OUT/$b.full" | sed "s|^|$f: |"
  if [ $rc -eq 124 ]; then echo "$f: TIMEOUT after 3600 s; last lines:"; tail -3 "$OUT/$b.full" | sed "s|^|$f:    |"; fi
  if [ $rc -ne 0 ] && [ $rc -ne 124 ]; then echo "$f: exit code $rc"; tail -3 "$OUT/$b.full" | sed "s|^|$f:    |"; fi
  echo "$f: [$((e - s)) s]"; } > "$OUT/$b.summary"
