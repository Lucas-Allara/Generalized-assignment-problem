#!/usr/bin/env python3
# =============================================================================
#  target_search_table.py - reads the logs of scripts/target_search.sh, checks every
#  solution on its own and writes results/target_search.csv, one row per instance,
#  and results/target_search.md, which compares the instances that the report leaves
#  open with the bounds of the report (results/e10_true_gaps.csv).
#
#  USAGE:  python3 scripts/target_search_table.py        (from any folder)
#
#  The check reads the instance and the solution again, without the C++ code: every
#  seller in exactly one warehouse, no capacity exceeded and the cost of the log.
#  The column steps lists each target T as T:outcome:solver, with outcome M (the
#  solver proved that no solution costs T or less), L (the fixing proved it), S (a
#  solution of cost T was found, so it is optimal) or T (time ran out), and solver
#  C (SCIP), B (branch-and-price), H (the heuristics) or F (the fixing).
# =============================================================================

import csv
import os
import re

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RUNS = os.path.join(ROOT, "results", "target_search")


def check(instance, solution):
    """Cost of the solution if it is complete and feasible, None otherwise."""
    numbers = iter(map(int, open(instance).read().split()))
    m, n = next(numbers), next(numbers)
    cost = [[next(numbers) for _ in range(n)] for _ in range(m)]
    demand = [[next(numbers) for _ in range(n)] for _ in range(m)]
    capacity = [next(numbers) for _ in range(m)]
    lines = open(solution).read().split("\n")
    where, load, total = [-1] * n, [0] * m, 0
    for i in range(m):
        for token in (lines[i].split() if i < len(lines) else []):
            j = int(token)
            if where[j] != -1:
                return None
            where[j] = i
            load[i] += demand[i][j]
            total += cost[i][j]
    if -1 in where or any(load[i] > capacity[i] for i in range(m)):
        return None
    return total


rows = []
for group, seconds in (("open", 3600), ("closed", 600)):
    for path in open(os.path.join(RUNS, group + ".txt")).read().split():
        name = os.path.basename(path)
        log = open(os.path.join(RUNS, name + ".log")).read()
        best = re.search(r"^best ([\d.]+), bound ([\d.]+)( \(optimal\))?, (\d+) nodes, ([\d.]+) s", log, re.M)
        start = re.search(r"^start ([\d.]+)", log, re.M)
        bound = re.search(r"^fixing with the start: bound ([\d.]+)", log, re.M)
        heuristics = re.search(r"^heuristics on the reduced instance of target [\d.]+: ([\d.]+)", log, re.M)
        steps = re.findall(r"^target ([\d.]+): (\w) by (\S)", log, re.M)
        verified = check(os.path.join(ROOT, "instances", "gap", path), os.path.join(RUNS, name + ".sol"))
        rows.append({
            "instance": name,
            "group": group,
            "seconds": seconds,
            "start": round(float(start[1])),
            "start_bound": bound[1] if bound else "",
            "heuristics": round(float(heuristics[1])) if heuristics else "",
            "best": round(float(best[1])),
            "bound": round(float(best[2])),
            "optimal": int(best[3] is not None),
            "time": best[5],
            "nodes": best[4],
            "steps": " ".join(f"{round(float(t))}:{o}:{d}" for t, o, d in steps),
            "verified": int(verified is not None and verified == round(float(best[1]))),
        })

with open(os.path.join(ROOT, "results", "target_search.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

report = {r["instance"]: r for r in csv.DictReader(open(os.path.join(ROOT, "results", "e10_true_gaps.csv")))}


def gap(lower, upper):
    return 100 * (upper - lower) / lower


lines = ["| instance | bound, report | best, report | gap (%), report | bound | best | gap (%) |",
         "|:--|--:|--:|--:|--:|--:|--:|"]
before, after = [], []
for r in rows:
    if r["group"] != "open":
        continue
    lower, upper = round(float(report[r["instance"]]["lower_bound"])), round(float(report[r["instance"]]["best_upper"]))
    before.append(gap(lower, upper))
    after.append(gap(r["bound"], r["best"]))
    lines.append(f"| {r['instance']} | {lower} | {upper} | {before[-1]:.3f} | {r['bound']} | {r['best']} | {after[-1]:.3f} |")
lines.append("")
lines.append(f"Mean gap {sum(before) / len(before):.3f} % in the report and {sum(after) / len(after):.3f} % "
             f"after the search by targets, maximum {max(before):.3f} % and {max(after):.3f} %.")
with open(os.path.join(ROOT, "results", "target_search.md"), "w") as f:
    f.write("\n".join(lines) + "\n")

for group in ("open", "closed"):
    part = [r for r in rows if r["group"] == group]
    print(f"{group}: {sum(r['optimal'] for r in part)} of {len(part)} optimal, "
          f"{sum(r['verified'] for r in part)} solutions verified")
print("-> results/target_search.csv, results/target_search.md")
