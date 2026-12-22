#!/usr/bin/env python3
# =============================================================================
#  location_table.py - reads the logs of scripts/location.sh, checks every solution
#  on its own and writes results/location.csv, one row per instance and method, and
#  results/location.md, a summary per set and method.
#
#  USAGE:  python3 scripts/location_table.py        (from any folder)
#
#  It also reads the kernel search runs of results/location_kernel, checks them in
#  the same way, writes results/location_kernel.csv and adds to location.md a table
#  of those instances with the best bound and solution of the four methods.
#
#  The check reads the instance (format of facility location) and the solution
#  again, without the C++ code: every customer in exactly one warehouse, no
#  capacity exceeded and the cost of the log, fixed costs included. The reference
#  is the value of instances/sscflp/reference.csv: an optimum for the sets of
#  Holmberg et al. and Yang et al., an optimum or a lower bound for TB4.
# =============================================================================

import csv
import os
import re

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RUNS = os.path.join(ROOT, "results", "location")
SETS = ("holmberg", "yang", "tb4")


def check(instance, solution):
    """Cost of the solution if it is complete and feasible, None otherwise."""
    values = []
    for token in open(instance).read().split():
        try:
            values.append(float(token))
        except ValueError:
            break   # the original p26 of Holmberg et al. ends with an e-mail (left out here)
    m, n = int(values[0]), int(values[1])
    capacity = [values[2 + 2 * i] for i in range(m)]
    fixed = [values[3 + 2 * i] for i in range(m)]
    demand = values[2 + 2 * m:2 + 2 * m + n]
    at = 2 + 2 * m + n
    cost = [values[at + i * n:at + (i + 1) * n] for i in range(m)]
    lines = open(solution).read().split("\n")
    where, load, total = [-1] * n, [0.0] * m, 0.0
    for i in range(m):
        tokens = lines[i].split() if i < len(lines) else []
        if tokens:
            total += fixed[i]
        for token in tokens:
            j = int(token)
            if where[j] != -1:
                return None
            where[j] = i
            load[i] += demand[j]
            total += cost[i][j]
    if -1 in where or any(load[i] > capacity[i] for i in range(m)):
        return None
    return total


reference = {}
with open(os.path.join(ROOT, "instances", "sscflp", "reference.csv")) as f:
    for row in csv.DictReader(f):
        reference[(row["set"], row["instance"])] = float(row["reference"])

rows = []
for name in sorted(os.listdir(RUNS)):
    if not name.endswith(".log"):
        continue
    set_name, instance, method = name[:-4].split("__")
    log = open(os.path.join(RUNS, name)).read()
    best = re.search(r"^best ([\d.]+), bound ([\d.-]+)( \(optimal\))?, (\d+) nodes, ([\d.]+) s", log, re.M)
    if best is None:
        continue   # unfinished
    solution = os.path.join(RUNS, name[:-4] + ".sol")
    verified = os.path.exists(solution) and check(os.path.join(ROOT, "instances", "sscflp", set_name, instance),
                                                  solution)
    primal = float(best.group(1))
    rows.append({
        "set": set_name,
        "instance": instance,
        "method": method,
        "best": primal,
        "bound": float(best.group(2)),
        "optimal": best.group(3) is not None,
        "nodes": int(best.group(4)),
        "seconds": float(best.group(5)),
        "reference": reference.get((set_name, instance), ""),
        "verified": verified is not None and verified is not False and abs(verified - primal) < 1e-6,
    })

with open(os.path.join(ROOT, "results", "location.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

lines = ["| Set | Method | Runs | Proven optimal | Optimum = reference | Mean gap (best vs bound) | "
         "Mean time of the proven (s) |", "|---|---|---|---|---|---|---|"]
for set_name in SETS:
    methods = sorted({r["method"] for r in rows if r["set"] == set_name})
    for method in methods:
        runs = [r for r in rows if r["set"] == set_name and r["method"] == method]
        proven = [r for r in runs if r["optimal"]]
        matches = sum(1 for r in proven if r["reference"] != "" and abs(r["best"] - r["reference"]) < 1e-6)
        # a run without any bound (cut-and-solve whose first dense problem did not finish) counts 100 %
        gaps = [100 * (r["best"] - max(r["bound"], 0)) / r["best"] for r in runs if r["best"] > 0]
        mean_gap = sum(gaps) / len(gaps) if gaps else 0
        mean_time = sum(r["seconds"] for r in proven) / len(proven) if proven else 0
        lines.append(f"| {set_name} | {method} | {len(runs)} | {len(proven)} | {matches} | {mean_gap:.3f} % | "
                     f"{mean_time:.1f} |")

# kernel search on the instances that the four methods leave open
KERNEL = os.path.join(ROOT, "results", "location_kernel")
best_known = {}
with open(os.path.join(ROOT, "instances", "sscflp", "reference.csv")) as f:
    for row in csv.DictReader(f):
        best_known[(row["set"], row["instance"])] = float(row["best_known"] or row["reference"])
kernel_rows = []
if os.path.exists(os.path.join(KERNEL, "open.txt")):
    for line in open(os.path.join(KERNEL, "open.txt")):
        if not line.strip():
            continue
        set_name, instance = line.split()
        name = os.path.join(KERNEL, f"{set_name}__{instance}__kernel")
        if not os.path.exists(name + ".log"):
            continue
        log = open(name + ".log").read()
        found = re.search(r"^Cost after the kernel search: ([\d.]+)", log, re.M)
        start = re.search(r"^start ([\d.]+)", log, re.M)
        if found is None or start is None:
            continue   # unfinished
        primal = float(found.group(1))
        verified = os.path.exists(name + ".sol") and check(
            os.path.join(ROOT, "instances", "sscflp", set_name, instance), name + ".sol")
        four = [r for r in rows if r["set"] == set_name and r["instance"] == instance]
        kernel_rows.append({
            "set": set_name,
            "instance": instance,
            "start": float(start.group(1)),
            "kernel": primal,
            "best_four": min(r["best"] for r in four),
            "bound_four": max(r["bound"] for r in four),
            "reference": reference.get((set_name, instance), ""),
            "best_known": best_known.get((set_name, instance), ""),
            "verified": verified is not None and verified is not False and abs(verified - primal) < 1e-6,
        })
if kernel_rows:
    with open(os.path.join(ROOT, "results", "location_kernel.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(kernel_rows[0].keys()))
        writer.writeheader()
        writer.writerows(kernel_rows)
    lines += ["", "| Set | Instance | Reference | Best known | Best bound, four methods | "
              "Best solution, four methods | Kernel search |", "|---|---|---|---|---|---|---|"]
    for r in kernel_rows:
        lines.append(f"| {r['set']} | {r['instance']} | {r['reference']:.2f} | {r['best_known']:.2f} | "
                     f"{r['bound_four']:.2f} | {r['best_four']:.0f} | {r['kernel']:.0f} |")

open(os.path.join(ROOT, "results", "location.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
unverified = [r for r in rows if not r["verified"]]
print(f"{len(rows)} runs, {len(rows) - len(unverified)} solutions verified")
for r in unverified:
    print("  not verified:", r["set"], r["instance"], r["method"])
print(f"{len(kernel_rows)} kernel search runs, {sum(r['verified'] for r in kernel_rows)} solutions verified")
