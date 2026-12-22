#!/usr/bin/env bash
# =============================================================================
#  location.sh - runs the exact methods on the benchmark instances of facility
#  location (instances/sscflp): the compact model in SCIP (mip), the
#  branch-and-price with node fixing (bnpnf), the search by targets with both
#  solvers and the portfolio of heuristics (targetall) and cut-and-solve
#  (cutsolve). Every run starts from the best constructive solution improved by
#  the VND, the default start of gap_exact.
#
#  USAGE:  scripts/location.sh [parallel runs] [seconds]   (from any folder;
#          defaults 15 and 600; build first with CMake)
#
#  Writes results/location/<set>__<instance>__<method>.log and .sol, skipping the
#  runs whose log is complete. Then it runs kernel search (kernel), with the same
#  time and start, on the instances that the four methods leave open, listed in
#  results/location_kernel/open.txt, and writes results/location_kernel/. The
#  script scripts/location_table.py reads both folders.
# =============================================================================

set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=${1:-15}
SECONDS_PER_RUN=${2:-600}
OUT=results/location
mkdir -p "$OUT"

run() {
    local set=$1 instance=$2 method=$3 seconds=$4
    local name="$OUT/${set}__${instance}__${method}"
    if [ -f "$name.log" ] && grep -q '^best' "$name.log"; then return; fi
    nice -n 19 ./build/gap_exact "$method" "instances/sscflp/$set/$instance" "$seconds" "$name.sol" > "$name.log" 2>&1
}
export -f run
export OUT

for set in holmberg yang tb4; do
    for path in instances/sscflp/$set/*; do
        for method in mip bnpnf targetall cutsolve; do
            echo "$set $(basename "$path") $method $SECONDS_PER_RUN"
        done
    done
done | xargs -P "$JOBS" -L 1 bash -c 'run "$@"' _

run_kernel() {
    local set=$1 instance=$2 seconds=$3
    local name="results/location_kernel/${set}__${instance}__kernel"
    if [ -f "$name.log" ] && grep -q '^Cost after the kernel search' "$name.log"; then return; fi
    nice -n 19 ./build/gap_exact kernel "instances/sscflp/$set/$instance" "$seconds" "$name.sol" > "$name.log" 2>&1
}
export -f run_kernel

while read -r set instance; do
    echo "$set $instance $SECONDS_PER_RUN"
done < results/location_kernel/open.txt | xargs -P "$JOBS" -L 1 bash -c 'run_kernel "$@"' _
