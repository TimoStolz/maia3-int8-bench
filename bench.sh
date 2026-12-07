#!/usr/bin/env bash
# Misst alle Varianten und schreibt eine Markdown-Tabelle (Median aus REPEAT Läufen).
# bench.sh <proto-binary> <datenordner> [REPEAT=3]
set -euo pipefail
bin=$1 data=$2 repeat=${3:-3}

median() { sort -n | awk '{a[NR]=$1} END {print (NR % 2) ? a[(NR+1)/2] : (a[NR/2] + a[NR/2+1]) / 2}'; }

echo "| Modell | Threads | Kern | Genauigkeit | ms/Frage (Median) | Läufe | Top-Zug vs. numpy |"
echo "|---|---|---|---|---|---|---|"
for key in 5m 23m; do
  for mode in 1 own2; do
    for precision in fp32 w8a8 w8a8-b32 w8a8-b64 w8a8-b128; do
      kernels="auto"
      [[ $precision != fp32 && $(uname -m) == aarch64 ]] && kernels="auto no-dotprod"
      for kernel in $kernels; do
        times=() top=""
        for _ in $(seq "$repeat"); do
          if [[ $kernel == no-dotprod ]]; then
            line=$(NO_DOTPROD=1 "$bin" "$data" "$key" "$mode" "$precision")
          else
            line=$("$bin" "$data" "$key" "$mode" "$precision")
          fi
          echo "$kernel: $line" >&2
          times+=("$(sed -E 's/.*: ([0-9.]+) ms\/Frage.*/\1/' <<<"$line")")
          top=$(sed -E 's/.*Top-Zug ([0-9]+\/[0-9]+).*/\1/' <<<"$line")
        done
        med=$(printf '%s\n' "${times[@]}" | median)
        threads=$([[ $mode == 1 ]] && echo 1 || echo 2)
        echo "| $key | $threads | $kernel | $precision | $med | ${times[*]} | $top |"
      done
    done
  done
done
