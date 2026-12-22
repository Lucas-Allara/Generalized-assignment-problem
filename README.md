# Generalized assignment problem for first-mile logistics

Heuristics, lower bounds and exact methods in C++ for assigning sellers to warehouses of limited capacity, on the case of a logistics startup and on the benchmark instances of the problem. The code also covers single-source capacitated facility location.

Lucas Allara · Algorithm Design and Computational Applications in Business, Universidad Torcuato Di Tella · December 2026

[Report](report/report.pdf) (PDF, 1.8 MB)

<p align="center">
  <img src="figures/fig_true_gaps.png" width="100%" alt="Mean gap to the best lower bound over five seeds on the 58 instances, on a logarithmic scale, for the LNS, the LNS started from the Lagrangian heuristic and the MIP-LNS, with an asterisk on the instances whose optimum the report does not prove">
</p>

## About

A logistics company wants each seller to take its parcels to one fixed warehouse of its network, without exceeding the capacity of any warehouse and with the least total distance. This is the generalized assignment problem (GAP), and the real instance of the case has 1100 sellers and 310 warehouses. The experiments add the 57 benchmark instances of groups a to e, from the OR-Library and from the site of Mutsunori Yagiura.

The work started as a team project of a course on heuristics taught by Juan José Miranda Bront, with constructive heuristics, local search and two metaheuristics. Lower bounds and exact methods came afterwards, so that the solutions could be compared with the optimum, and then the search by targets and the extension to facility location. The report defines the problem and describes the methods tried and their results, with the experiments numbered E1 to E17 as in the code. It proves the optimum of 42 of the 58 instances, among them the real one, whose optimum is 679.60.

The constructive heuristics are the nearest neighbor and the regret heuristic of Martello and Toth. Relocate, swap, ejection and cyclic exchange form a VND, which the ILS and the LNS use inside, and a tabu search moves through infeasible assignments with ejection chains. The bounds come from the linear relaxation, with cover and exact knapsack cuts, and from the Lagrangian relaxation of the assignment constraints, computed by subgradient optimization or by a bundle method. Lagrangian variable fixing discards the pairs that cannot appear in a better solution, once or again after every new incumbent inside SCIP. The exact methods are the compact model, a branch-and-cut and a branch-and-price in SCIP, and the MIP-LNS is an LNS whose repair step reassigns the freed sellers with SCIP.

## Search by targets

The search by targets of Posta, Ferland and Michelon (2012) came after the experiments E1 to E17, to close the instances they leave open. It turns the optimization into a sequence of decision problems. For T = ⌈LB⌉, T + 1 and so on, Lagrangian fixing against T + 1 discards most of the pairs, and the reduced instance is asked for a solution of cost at most T. The first solution found is optimal, and a target with no solution raises the lower bound to T + 1. Each decision problem goes at the same time to the compact model in SCIP and to the branch-and-price with fixing at every node, and the first of the two that decides stops the other. The portfolio of heuristics runs once, with a fifth of the time, on the first reduced instance that the fixing leaves undecided.

Every instance ran with the same settings, from the best constructive solution improved by the VND. The 22 instances that those experiments leave open had one hour each, more than the experiments gave any method, and the other 35 had ten minutes each.

| instance | bound, before | best, before | gap (%), before | bound | best | gap (%) |
|:--|--:|--:|--:|--:|--:|--:|
| c30900 | 9982 | 9985 | 0.030 | 9982 | 9982 | 0.000 |
| c60900 | 9325 | 9334 | 0.097 | 9326 | 9331 | 0.054 |
| c201600 | 18802 | 18807 | 0.027 | 18802 | 18807 | 0.027 |
| c401600 | 17144 | 17153 | 0.052 | 17144 | 17157 | 0.076 |
| c801600 | 16284 | 16296 | 0.074 | 16284 | 16292 | 0.049 |
| d05200 | 12741 | 12747 | 0.047 | 12742 | 12742 | 0.000 |
| d10200 | 12428 | 12444 | 0.129 | 12429 | 12436 | 0.056 |
| d10400 | 24959 | 24983 | 0.096 | 24960 | 24969 | 0.036 |
| d20100 | 6182 | 6185 | 0.049 | 6184 | 6210 | 0.420 |
| d20200 | 12232 | 12312 | 0.654 | 12234 | 12266 | 0.262 |
| d20400 | 24561 | 24638 | 0.314 | 24562 | 24621 | 0.240 |
| d40400 | 24350 | 24578 | 0.936 | 24350 | 24418 | 0.279 |
| d15900 | 55403 | 55476 | 0.132 | 55403 | 55429 | 0.047 |
| d30900 | 54833 | 54983 | 0.274 | 54833 | 54927 | 0.171 |
| d60900 | 54551 | 54884 | 0.610 | 54551 | 54592 | 0.075 |
| d201600 | 97823 | 97923 | 0.102 | 97824 | 97855 | 0.032 |
| d401600 | 97105 | 97450 | 0.355 | 97105 | 97131 | 0.027 |
| d801600 | 97034 | 97579 | 0.562 | 97034 | 97083 | 0.050 |
| e60900 | 100147 | 100331 | 0.184 | 100149 | 100149 | 0.000 |
| e201600 | 180644 | 180727 | 0.046 | 180645 | 180645 | 0.000 |
| e401600 | 178293 | 178516 | 0.125 | 178293 | 178293 | 0.000 |
| e801600 | 176819 | 177059 | 0.136 | 176820 | 176820 | 0.000 |

The search proves the optimum of 6 of the 22 open instances, in 13 to 40 minutes. It also lowers the gap of 13 of the other 16, and the mean gap goes from 0.229 % to 0.086 %. With the real instance, the optimum is now proven on 42 of the 58. On the 16 instances that stay open, every solution of the table comes from the portfolio on the reduced instance. On the open instances with 900 or 1600 sellers, fixing against ⌈LB⌉ + 1 discards 90 to 98 % of the pairs, while fixing against the start discards none. The race chooses the solver without any rule. On the large instances of type e SCIP decided every target, on type d the branch-and-price did, and on the smaller instances it was mostly the branch-and-price.

The 35 instances that those experiments already prove are proven again. Nine of them take less than a second, 22 between 120 and 220 s and the other four between 294 and 520 s, the slowest being e40400. The 120 s are the share of the portfolio, which it uses up even when the decision takes seconds.

On the 16 instances that stay open, time runs out on a target that neither SCIP nor the branch-and-price decides. Their lower bound rises by two units at most, so the gap closes mostly from above. On d20100 the solution from the default start stays at 6210, above the 6185 found before, and c401600 also ends above its earlier solution.

## Facility location

The same code solves the single-source capacitated facility location problem, in which each warehouse also has a fixed cost that is paid when it serves at least one seller. The instance file tells the two formats apart by the number of values, and every method of the GAP in `gap_exact` except `duals` also runs on the new one. The heuristics count the fixed costs, and their local search also opens, closes and swaps warehouses. The VND adds the multi-exchange of Ahuja, Orlin, Pallottino, Scaparra and Scutellà (2004), whose cycles and paths in the improvement graph can also open or close a warehouse.

The other additions also come from the literature on this problem. The compact model separates cover inequalities of one or two warehouses (Gadegaard, Klose and Nielsen, 2018), lifted as in Gu, Nemhauser and Savelsbergh (1998) when the lifted cut is at least as violated. Cut-and-solve (Climer and Zhang, 2006) alternates a dense problem, with integer openings and relaxed assignments, and a sparse problem restricted to the warehouses that the dense one opens. The semi-Lagrangian ascent of Beltran, Tadonki and Vial (2006) solves the model with a rising penalty for unassigned sellers. Two heuristics solve restricted models. Kernel search (Guastaroba and Speranza, 2014) keeps groups of promising warehouses, and the corridor method (Caserta and Voß, 2020) keeps the solutions that open or close few warehouses with respect to the incumbent. The branch-and-price can also add the covers to its master at the root, an option left off because it slowed down the search on the benchmark.

The benchmark has three sets. The 71 instances of Holmberg, Rönnqvist and Yuan (1999) have 10 to 30 warehouses and 50 to 200 sellers. The 20 of Yang, Chu and Chen (2012) have 30 to 80 warehouses and 200 to 400 sellers. The 45 of the set TB4 of Gadegaard, Klose and Nielsen (2018) have 50 or 60 warehouses and 100 to 300 sellers. The compact model, the branch-and-price with fixing at every node, the search by targets and cut-and-solve ran ten minutes on each instance, from the default start. The gap compares the best solution of each run with its own lower bound.

| set | method | proven optimal | mean gap (%) | mean time of the proven (s) |
|:--|:--|--:|--:|--:|
| Holmberg et al. (71) | `mip` | 71 | 0.000 | 6.5 |
| | `bnpnf` | 70 | 0.034 | 22.2 |
| | `targetall` | 62 | 0.201 | 92.4 |
| | `cutsolve` | 71 | 0.000 | 15.5 |
| Yang et al. (20) | `mip` | 5 | 2.277 | 213.2 |
| | `bnpnf` | 1 | 3.083 | 51.5 |
| | `targetall` | 2 | 2.974 | 485.9 |
| | `cutsolve` | 15 | 0.012 | 320.9 |
| TB4 (45) | `mip` | 17 | 1.041 | 142.0 |
| | `bnpnf` | 6 | 3.092 | 247.6 |
| | `targetall` | 7 | 3.012 | 426.8 |
| | `cutsolve` | 24 | 7.611 | 166.7 |

Together, the four methods prove the optimum of the 71 instances of Holmberg et al., of 16 of the 20 of Yang et al. and of 30 of the 45 of TB4. Every proven optimum equals the value of `instances/sscflp/reference.csv`. The compact model with lifted covers closes the first set in 6.5 s on average. On the other two, cut-and-solve proves the most instances, and its lower bound stays within 0.1 % of the reference on average.

The weak point of cut-and-solve is the sparse problem. On 19 instances of TB4 it does not finish in time. In all of them the dense problem leaves no open warehouse that the others could spare, so the sparse problem is a GAP with every warehouse forced open. On 12 of them the run ends with the start solution, as on two more where the dense problem does not finish. Those 14 runs have a mean gap of 24.4 %, and the other 31 of 0.013 %.

On the 19 instances that stay open, the best lower bound is within 0.08 % of the reference, so the gap comes from the solutions, which end up to 2.8 % above the best known. For TB4 the reference of Kong (2021) is a lower bound, below the best known solution on 18 instances. The runs prove the optimum of six of them, equal to that bound, and on 50-100-2-5 they find 18508, below the 18517 of Kong (2021), without proving it.

Kernel search ran afterwards on those 19 instances, with the same time and start. It finds a better solution than the best of the four methods on 7 of them, all of TB4, and on six of those cut-and-solve had ended with the start. It does worse on the other 12, where cut-and-solve was already within 0.1 % or the initial kernel holds most of the warehouses. With its solutions added to those of the four methods, the mean gap of the 19 goes from 0.705 % to 0.386 %. The corridor method and the semi-Lagrangian ascent were only tried on single instances. The semi-Lagrangian ascent proved the optimum of p56 in 20 s, but did not finish 30-200-1 or 50-100-2-1 in three minutes.

## Building

| part | needs |
|:--|:--|
| the heuristics, their experiments and their tests | CMake 3.16 and a C++17 compiler |
| the bounds, the exact methods and the search by targets | SCIP 10 and HiGHS 1, installed by pixi |
| the figures | Python 3 with matplotlib and numpy, which `pixi exec` provides |
| the report | pdfLaTeX |

```bash
pixi install                    # SCIP and HiGHS in .pixi/envs/default
cmake -S . -B build && cmake --build build -j
ctest --test-dir build          # two suites, about 9 minutes
```

CMake looks for SCIP and HiGHS in `.pixi/envs/default`, and without them it builds only the heuristics, their experiments and their tests. The code was developed on Linux.

## Usage

The programs run from the root of the repository, where they find the instances. A solution file has one line per warehouse, with the sellers assigned to it counted from 0.

| program | content |
|:--|:--|
| `gap_simulator` | the ILS on one instance, which writes the solution |
| `gap_exact` | any of the bounds, exact methods and heuristics of the second stage on one instance, with the list of methods at the start of `apps/gap_exact.cpp` |
| `gap_experiments` | the experiments E1 to E6 of the heuristics and the synthetic worst and best cases |
| `gap_exact_experiments` | the experiments E7 to E17 and the table of gaps |
| `test_heuristics`, `test_exact` | the correctness tests, the second one against brute force and against the compact model on random instances |

```bash
./build/gap_simulator instances/real/real_instance solution.txt 60
./build/gap_exact mipfix instances/real/real_instance 60 solution.txt
./build/gap_exact targetall instances/gap/gap_d/d05200 3600 solution.txt
./build/gap_exact cutsolve instances/sscflp/yang/30-200-1 600 solution.txt
./build/gap_exact_experiments e7 8        # 8 instances at a time
```

The library has one header per topic in `include/gap/`.

| header | content |
|:--|:--|
| `instance.h`, `seller.h`, `warehouse.h`, `solution.h`, `solution_io.h` | the instance in the format of the OR-Library, with demands that depend on the warehouse, or in that of facility location, and the solution and its file |
| `constructive_heuristics.h`, `local_search.h`, `metaheuristics.h` | the nearest neighbor and the regret heuristic, the local search operators, the VND, the ILS and the LNS |
| `ejection_chains.h` | the tabu search with ejection chains through infeasible assignments |
| `knapsack.h`, `lagrangian_bound.h` | the 0-1 knapsack by dynamic programming, the Lagrangian bound by subgradient optimization and the Lagrangian heuristic |
| `column_generation.h` | the master of the root by column generation with HiGHS, by simplex or interior point, and by the bundle method |
| `variable_fixing.h` | Lagrangian variable fixing with forward and backward knapsack programs, and the reduced instance it leaves |
| `mip_model.h`, `scip_utils.h` | the compact model with re-fixing, the LP roundings, shadow prices, cover and knapsack cuts, the branch-and-cut, the search by targets and, for facility location, cut-and-solve, the semi-Lagrangian ascent and the corridor method |
| `location_cuts.h` | the cover inequalities of one or two warehouses for facility location and their lifting |
| `matheuristic.h` | the MIP-LNS, the portfolio of heuristics and kernel search |
| `branch_and_price.h` | the branch-and-price with knapsack pricing, stabilization, strong branching, re-fixing and fixing at every node |
| `experiments.h` | the list of instances, the evaluation and feasibility of a solution, timing and the CSV files |

## Reproducing the results

| output | command |
|:--|:--|
| `results/e1_*.csv` to `results/e6_*.csv`, `convergence.csv` and `synthetic.csv` | `build/gap_experiments` |
| `results/e7_*.csv` to `results/e17_*.csv` | `build/gap_exact_experiments e7`, and so on up to `e17` |
| `results/e10_true_gaps.csv` | `build/gap_exact_experiments gaps` |
| `figures/fig_*.png` | `pixi exec --spec matplotlib --spec numpy python scripts/make_figures.py` |
| `figures/social-preview.jpg`, the card that GitHub shows where the repository is linked | `pixi exec --spec pillow --spec numpy --spec pypdfium2 python scripts/social_preview.py` |
| `report/report.pdf` | `pdflatex report.tex`, twice, from `report/` |
| `results/target_search/` | `scripts/target_search.sh` |
| `results/target_search.csv` and `results/target_search.md` | `python3 scripts/target_search_table.py` |
| `results/location/` | `scripts/location.sh` |
| `results/location_kernel/`, kernel search on the instances left open | `scripts/location.sh`, which runs it after the four methods |
| `results/location.csv`, `results/location_kernel.csv` and `results/location.md` | `python3 scripts/location_table.py` |

The experiments of the report ran on an AMD Ryzen 9 8945HX with several instances in parallel, so their times depend on the load. The long ones save their progress in `results/*.partial` and resume from it after an interruption. The map of the real instance needs `instances/real/real_instance.json`, with the coordinates of sellers and warehouses, which is not in the repository, so `make_figures.py` skips it and `figures/fig_map_real.png` stays as in the report. The search by targets ran on 2026-12-19 on the same machine, 15 instances at a time. The facility location batch and the kernel search runs ran on 2026-12-21 in the same way. `target_search_table.py` and `location_table.py` check every solution again without the C++ code.

## Repository layout

```
Generalized-assignment-problem/
├── include/gap/   the headers, from the instance and the heuristics to the branch-and-price
├── src/           the implementation of each header
├── apps/          gap_simulator, gap_exact and the two programs of the experiments
├── tests/         correctness of the heuristics and of the bounds and exact methods
├── scripts/       the figures and the runs of the search by targets and of facility location
├── instances/     groups a to e of the benchmark, the real instance and the facility location sets (sscflp/)
├── results/       CSV files of the experiments, logs and solutions of the search by targets and of
│                  facility location, and the solution delivered for the real instance
├── figures/       the figures of the experiments and the card of the repository
└── report/        the report (report.pdf) and its LaTeX source
```

## Credits and license

The code is under the MIT license ([`LICENSE`](LICENSE)), and [`CITATION.cff`](CITATION.cff) describes it. The instances of groups a and b come from the OR-Library (Beasley, 1990), and those of groups c, d and e from the site of Mutsunori Yagiura. Those of types c and d with up to 200 sellers are also in the OR-Library. The facility location instances of `instances/sscflp` come from two places. Those of Holmberg, Rönnqvist and Yuan (1999) are on the site of Kaj Holmberg, which asks that any use of them cite that article. The copy of p26 here leaves out an e-mail from 1995 that the original file carries after the data. Those of Yang, Chu and Chen (2012) and the set TB4 of Gadegaard, Klose and Nielsen (2018) come from the repository SSCFLPsolver of Sune Gadegaard, under the MIT license reproduced in [`instances/sscflp/LICENSE-yang-tb4`](instances/sscflp/LICENSE-yang-tb4). The reference values of `reference.csv` are those of Guastaroba and Speranza (2014) and of Kong (2021). The license of the repository does not cover the instances, and SCIP and HiGHS keep their own licenses.
