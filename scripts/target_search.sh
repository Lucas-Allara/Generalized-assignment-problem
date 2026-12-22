#!/bin/bash
# Search by targets (gap_exact targetall) from the default start, with the same settings on every
# instance: one hour on the 22 instances that the report leaves open (results/target_search/open.txt)
# and ten minutes on the other 35 (closed.txt). Each run uses up to two threads, and the argument
# sets how many run at a time (15 by default). Logs and solutions go to results/target_search/, and
# an instance whose log already ends with its result is skipped.
cd "$(dirname "$0")/.."
OUT=results/target_search
run() {  # instance seconds
  n=$(basename "$1")
  [ -s "$OUT/$n.log" ] && grep -q "^best" "$OUT/$n.log" && return
  nice -n 19 build/gap_exact targetall "instances/gap/$1" "$2" "$OUT/$n.sol" > "$OUT/$n.log" 2>&1
}
export -f run
export OUT
{ sed 's/$/ 3600/' $OUT/open.txt; sed 's/$/ 600/' $OUT/closed.txt; } | xargs -P "${1:-15}" -L 1 bash -c 'run $0 $1'
