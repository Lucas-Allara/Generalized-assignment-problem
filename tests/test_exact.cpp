// =============================================================================
//  test_exact.cpp - correctness of the lower bounds, the exact methods and the
//  matheuristic (they need SCIP)
//
//  RUN (from the root of the repository):
//    ./build/test_exact               the exact methods against brute force and
//                                     against each other on random instances
//    ./build/test_exact refixing      only the tests of the re-fixing
//    ./build/test_exact bundle        only those of the bundle method, the tabu search and the portfolio
//    ./build/test_exact targetcheck   only those of the search by targets (mip::target_search)
//    ./build/test_exact location      only those of facility location (fixed costs),
//                                     exact methods and heuristics
//    ./build/test_exact ideas         only those of the ideas added after it (targets of
//                                     the heuristics, lifted covers, ...)
//
//  The random instances are written to a temporary folder in /tmp.
// =============================================================================

#include <unistd.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "gap/branch_and_price.h"
#include "gap/constructive_heuristics.h"
#include "gap/ejection_chains.h"
#include "gap/column_generation.h"
#include "gap/experiments.h"
#include "gap/instance.h"
#include "gap/knapsack.h"
#include "gap/lagrangian_bound.h"
#include "gap/local_search.h"
#include "gap/location_cuts.h"
#include "gap/matheuristic.h"
#include "gap/metaheuristics.h"
#include "gap/mip_model.h"
#include "gap/variable_fixing.h"

using namespace std;
using namespace experiments;

static mutex g_print;
static int g_pass = 0, g_fail = 0;
static void check(bool ok, const string& desc) {
    lock_guard<mutex> lock(g_print);
    if (ok) { g_pass++; }
    else { g_fail++; cout << "  [FAIL] " << desc << "\n"; }
}


// -----------------------------------------------------------------------------
//  Correctness tests on random instances
// -----------------------------------------------------------------------------

// random instance with integer costs in [10, 50], demands in [5, 25] and each
// capacity equal to 'tight' times the average demand placed on a warehouse
static string random_instance(const string& path, int m, int n, double tight, mt19937& rng) {
    ofstream f(path);
    f << m << " " << n << "\n";
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) f << 10 + rng() % 41 << " ";
        f << "\n";
    }
    vector<vector<int>> d(m, vector<int>(n));
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            d[i][j] = 5 + rng() % 21;
            f << d[i][j] << " ";
        }
        f << "\n";
    }
    for (int i = 0; i < m; i++) {
        int total = 0;
        for (int j = 0; j < n; j++) total += d[i][j];
        f << max(1, (int)(tight * total / m)) << " ";
    }
    f << "\n";
    return path;
}

// optimum by enumeration (each seller in a warehouse with room or unassigned)
static double brute_force(const Instance& inst) {
    int m = inst.warehouses.size(), n = inst.sellers.size();
    double best = 1e300;
    vector<int> capacity;
    for (const Warehouse& w : inst.warehouses) capacity.push_back(w.capacity);
    function<void(int, double)> search = [&](int j, double cost) {
        if (cost >= best) return;
        if (j == n) { best = cost; return; }
        search(j + 1, cost + inst.penalty);
        for (int i = 0; i < m; i++) {
            if (capacity[i] < inst.demand(j, i)) continue;
            capacity[i] -= inst.demand(j, i);
            search(j + 1, cost + inst.cost[j][i]);
            capacity[i] += inst.demand(j, i);
        }
    };
    search(0, 0);
    return best;
}

// every optimal assignment (warehouse of each seller, -1 if unassigned) by enumeration
static vector<vector<int>> all_optimal(const Instance& inst, double& optimum) {
    int m = inst.warehouses.size(), n = inst.sellers.size();
    optimum = brute_force(inst);
    vector<vector<int>> found;
    vector<int> capacity, assignment(n, -1);
    for (const Warehouse& w : inst.warehouses) capacity.push_back(w.capacity);
    function<void(int, double)> search = [&](int j, double cost) {
        if (cost > optimum + 1e-9) return;
        if (j == n) { found.push_back(assignment); return; }
        assignment[j] = -1;
        search(j + 1, cost + inst.penalty);
        for (int i = 0; i < m; i++) {
            if (capacity[i] < inst.demand(j, i)) continue;
            capacity[i] -= inst.demand(j, i);
            assignment[j] = i;
            search(j + 1, cost + inst.cost[j][i]);
            capacity[i] += inst.demand(j, i);
        }
        assignment[j] = -1;
    };
    search(0, 0);
    return found;
}

// cheapest solution with seller j in warehouse i (forced = true) or not in it
static double brute_force_restricted(const Instance& inst, int fi, int fj, bool forced) {
    int m = inst.warehouses.size(), n = inst.sellers.size();
    double best = 1e300;
    vector<int> capacity;
    for (const Warehouse& w : inst.warehouses) capacity.push_back(w.capacity);
    function<void(int, double)> search = [&](int j, double cost) {
        if (cost >= best) return;
        if (j == n) { best = cost; return; }
        if (!(j == fj && forced)) search(j + 1, cost + inst.penalty);
        for (int i = 0; i < m; i++) {
            if (j == fj && forced && i != fi) continue;
            if (j == fj && !forced && i == fi) continue;
            if (capacity[i] < inst.demand(j, i)) continue;
            capacity[i] -= inst.demand(j, i);
            search(j + 1, cost + inst.cost[j][i]);
            capacity[i] += inst.demand(j, i);
        }
    };
    search(0, 0);
    return best;
}

// Lagrangian variable fixing against enumeration
static void test_fixing(const string& dir, mt19937& rng) {
    const double EPS = 1e-6;
    bool penalties_ok = true, valid_ok = true, optimal_ok = true, solve_ok = true;
    int found_count = 0;
    long long fixed_pairs = 0, fixed_sellers = 0;
    for (int t = 0; t < 120; t++) {
        int m = 1 + rng() % 3, n = 1 + rng() % 7;
        double tight = (t % 3 == 0) ? 0.35 : (t % 3 == 1 ? 0.6 : 0.9);
        Instance inst(random_instance(dir + "/fixing" + to_string(t), m, n, tight, rng));
        // penalties of random multipliers against the knapsacks by enumeration
        vector<double> lambda(n);
        for (double& l : lambda) l = rng() % 61 + (rng() % 2 ? 0.5 : 0.0);
        vector<vector<double>> with, without;
        double value = fixing::penalties(inst, lambda, with, without);
        auto knapsack_value = [&](int i, int in, int out) {   // best with item 'in' forced, 'out' excluded
            double best = -1e300;
            for (int mask = 0; mask < (1 << n); mask++) {
                if (in >= 0 && !(mask >> in & 1)) continue;
                if (out >= 0 && (mask >> out & 1)) continue;
                int w = 0;
                double p = 0;
                for (int j = 0; j < n; j++)
                    if (mask >> j & 1) { w += inst.demand(j, i); p += lambda[j] - inst.cost[j][i]; }
                if (w <= inst.warehouses[i].capacity) best = max(best, p);
            }
            return best;
        };
        double expected = 0;
        vector<double> kp(m);
        for (int j = 0; j < n; j++) expected += lambda[j] + min(0.0, inst.penalty - lambda[j]);
        for (int i = 0; i < m; i++) { kp[i] = knapsack_value(i, -1, -1); expected -= kp[i]; }
        penalties_ok = penalties_ok && fabs(value - expected) < 1e-6;
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                double out = expected + kp[i] - knapsack_value(i, -1, j);
                penalties_ok = penalties_ok && fabs(without[i][j] - out) < 1e-6;
                double in_value = knapsack_value(i, j, -1);
                if (in_value < -1e299) {
                    penalties_ok = penalties_ok && with[i][j] > 1e299;
                } else {
                    double in = expected + kp[i] - in_value - min(0.0, inst.penalty - lambda[j]);
                    for (int k = 0; k < m; k++)
                        if (k != i) in += kp[k] - knapsack_value(k, -1, j);
                    penalties_ok = penalties_ok && fabs(with[i][j] - in) < 1e-6;
                    // and the bound is valid for the solutions with x_ij = 1
                    valid_ok = valid_ok && with[i][j] <= brute_force_restricted(inst, i, j, true) + EPS;
                }
                valid_ok = valid_ok && without[i][j] <= brute_force_restricted(inst, i, j, false) + EPS;
            }
        }
        // With the upper bound OPT + 1 (and without the Lagrangian heuristic, which
        // would lower it to OPT), every optimal solution survives the fixing.
        double optimum;
        vector<vector<int>> optimal = all_optimal(inst, optimum);
        fixing::Reduction r = fixing::reduce(inst, optimum + 1, 0, 3, nullptr, false);
        bool found = r.upper_bound < optimum + 0.5;
        bool survives = found || !r.no_improving_solution;
        for (const vector<int>& a : optimal) {
            if (found) break;
            for (int j = 0; j < n; j++) {
                if (r.forced[j] >= 0 && a[j] != r.forced[j]) survives = false;
                if (r.forced[j] < 0 && a[j] >= 0) {
                    int k = find(r.original.begin(), r.original.end(), j) - r.original.begin();
                    if (r.instance.demand(k, a[j]) > r.instance.warehouses[a[j]].capacity) survives = false;
                }
            }
        }
        optimal_ok = optimal_ok && survives && r.upper_bound >= optimum - EPS && (found || r.bound <= optimum + EPS);
        found_count += found;
        fixed_pairs += r.fixed_to_zero;
        fixed_sellers += r.fixed_to_one;
        // the exact methods with fixing find the optimum from a heuristic start
        Solution start = metaheuristics::initial_solution(inst);
        mip::Result rm = mip::solve_with_fixing(inst, 60, start);
        branch_and_price::Result rb = branch_and_price::solve_with_fixing(inst, 60, start);
        solve_ok = solve_ok && rm.optimal && fabs(rm.primal - optimum) < EPS && feasible(rm.solution, inst)
                && fabs(evaluate(rm.solution, inst) - optimum) < EPS && rm.dual <= optimum + EPS
                && rb.optimal && fabs(rb.primal - optimum) < EPS && feasible(rb.solution, inst)
                && fabs(evaluate(rb.solution, inst) - optimum) < EPS;
    }
    check(penalties_ok, "fixing: penalties = knapsacks by enumeration");
    check(valid_ok, "fixing: every penalty bounds the cheapest solution with that choice");
    check(optimal_ok, "fixing: every optimal solution survives with upper bound OPT + 1");
    cout << "  fixing: " << fixed_pairs << " pairs fixed to 0 and " << fixed_sellers
         << " sellers fixed with upper bound OPT + 1 (" << found_count << " cases with a lower upper bound)\n";
    check(solve_ok, "fixing: compact model and branch-and-price with fixing = brute force");
}

// Re-fixing: the penalties kept by a reduction fix more pairs with a lower upper
// bound (refix) or with more passes from it (reduce with 'from'), and neither
// removes an optimal solution; the compact model and the branch-and-price with
// re-fixing find the optimum from a heuristic start and from the empty solution
// (every seller unassigned, so that the fixing starts with nothing and every
// improvement of the incumbent fixes more).
static void test_refixing(const string& dir, mt19937& rng) {
    const double EPS = 1e-6;
    bool survive_ok = true, monotone_ok = true, solve_ok = true;
    long long refixed = 0;
    int mip_incumbents = 0, bnp_incumbents = 0;
    for (int t = 0; t < 120; t++) {
        int m = 1 + rng() % 3, n = 1 + rng() % 7;
        double tight = (t % 3 == 0) ? 0.35 : (t % 3 == 1 ? 0.6 : 0.9);
        Instance inst(random_instance(dir + "/refixing" + to_string(t), m, n, tight, rng));
        double optimum;
        vector<vector<int>> optimal = all_optimal(inst, optimum);
        // every optimal solution respects the fixings of 'r' (upper bound OPT + 1)
        auto survives = [&](const fixing::Reduction& r) {
            if (r.no_improving_solution) return false;
            for (const vector<int>& a : optimal) {
                for (int j = 0; j < n; j++) {
                    if (r.forced[j] >= 0 && a[j] != r.forced[j]) return false;
                    if (a[j] >= 0 && !r.allowed[j][a[j]]) return false;
                }
            }
            return true;
        };
        double loose = optimum + 1 + rng() % 40;
        fixing::Reduction r = fixing::reduce(inst, loose, 0, 3, nullptr, false);
        long long before = r.fixed_to_zero + r.fixed_to_one;
        if (!r.no_improving_solution) {
            fixing::refix(inst, r, optimum + 1);
            survive_ok = survive_ok && survives(r);
            monotone_ok = monotone_ok && r.fixed_to_zero + r.fixed_to_one >= before;
            refixed += r.fixed_to_zero + r.fixed_to_one - before;
            fixing::Reduction more = fixing::reduce(inst, optimum + 1, 0, 2, nullptr, false, &r);
            survive_ok = survive_ok && survives(more);
            monotone_ok = monotone_ok && more.fixed_to_zero >= r.fixed_to_zero && more.passes >= r.passes;
        }
        // the methods with re-fixing, from two starts
        Solution empty;
        empty.sellers_per_warehouse.assign(m, {});
        empty.assigned_warehouse.assign(n, -1);
        empty.total_cost = n * inst.penalty;
        int kind = 0;
        for (const Solution& start : {metaheuristics::initial_solution(inst), empty}) {
            string name = "refixing" + to_string(t) + (kind++ == 0 ? " (heuristic start)" : " (empty start)");
            mip::Refixing stats;
            mip::Result rm = mip::solve_with_refixing(inst, 60, start, &stats);
            branch_and_price::Options o;
            o.refixing = true;
            branch_and_price::Result rb = branch_and_price::solve(inst, 60, &start, o);
            mip_incumbents += stats.incumbents;
            bnp_incumbents += rb.refixing_incumbents;
            bool mip_ok = rm.optimal && fabs(rm.primal - optimum) < EPS && feasible(rm.solution, inst)
                       && fabs(evaluate(rm.solution, inst) - optimum) < EPS && rm.dual <= optimum + EPS;
            bool bnp_ok = rb.optimal && fabs(rb.primal - optimum) < EPS && feasible(rb.solution, inst)
                       && fabs(evaluate(rb.solution, inst) - optimum) < EPS && rb.dual <= optimum + EPS;
            if (!mip_ok || !bnp_ok) {
                lock_guard<mutex> lock(g_print);
                cout << "    " << name << ": optimum " << optimum << ", MIP " << rm.primal << "/" << rm.dual
                     << (rm.optimal ? " optimal" : "") << ", B&P " << rb.primal << "/" << rb.dual
                     << (rb.optimal ? " optimal" : "") << "\n";
            }
            solve_ok = solve_ok && mip_ok && bnp_ok;
        }
    }
    // Medium instances from the empty start, where SCIP improves the incumbent
    // several times, so that the fixings change during the search: the optimum of
    // the compact model without fixing is the reference.
    bool medium_ok = true;
    int medium_incumbents = 0, medium_bnp_incumbents = 0;
    for (int t = 0; t < 12; t++) {
        int m = 3 + rng() % 3, n = 14 + rng() % 12;
        double tight = (t % 2 == 0) ? 0.6 : 0.9;
        Instance inst(random_instance(dir + "/refixing_medium" + to_string(t), m, n, tight, rng));
        mip::Result reference = mip::solve(inst, 120);
        if (!reference.optimal) continue;
        Solution empty;
        empty.sellers_per_warehouse.assign(m, {});
        empty.assigned_warehouse.assign(n, -1);
        empty.total_cost = n * inst.penalty;
        mip::Refixing stats;
        mip::Result rm = mip::solve_with_refixing(inst, 120, empty, &stats);
        branch_and_price::Options o;
        o.refixing = true;
        branch_and_price::Result rb = branch_and_price::solve(inst, 120, &empty, o);
        medium_incumbents += stats.incumbents;
        medium_bnp_incumbents += rb.refixing_incumbents;
        bool ok = rm.optimal && fabs(rm.primal - reference.primal) < EPS && feasible(rm.solution, inst)
               && fabs(evaluate(rm.solution, inst) - rm.primal) < EPS
               && rb.optimal && fabs(rb.primal - reference.primal) < EPS && feasible(rb.solution, inst)
               && fabs(evaluate(rb.solution, inst) - rb.primal) < EPS;
        if (!ok) {
            lock_guard<mutex> lock(g_print);
            cout << "    refixing_medium" << t << ": MIP " << reference.primal << ", re-fixing MIP " << rm.primal
                 << "/" << rm.dual << ", B&P " << rb.primal << "/" << rb.dual << "\n";
        }
        medium_ok = medium_ok && ok;
    }
    check(medium_ok, "re-fixing: compact model and branch-and-price with re-fixing = compact model (medium instances)");
    cout << "  re-fixing on medium instances: " << medium_incumbents << " (MIP) and " << medium_bnp_incumbents
         << " (branch-and-price) incumbents used\n";
    check(survive_ok, "re-fixing: refix and further passes keep every optimal solution");
    check(monotone_ok, "re-fixing: the fixings only grow");
    check(solve_ok, "re-fixing: compact model and branch-and-price with re-fixing = brute force");
    cout << "  re-fixing: " << refixed << " new fixings from a lower upper bound; "
         << mip_incumbents << " (MIP) and " << bnp_incumbents << " (branch-and-price) incumbents used\n";
}

// Bundle method, tabu search with ejection chains and portfolio start: the bundle
// bound lies between the LP bound and the optimum and, when the column generation
// with HiGHS converges, equals its master LP value; the branch-and-price with the
// bundle root (with and without re-fixing) and the compact model with re-fixing
// and bundle multipliers find the optimum; the solutions of the tabu search and
// of the portfolio are feasible, cost what they report and are not worse than
// their start.
static void test_bundle(const string& dir, mt19937& rng) {
    const double EPS = 1e-6;
    bool bound_ok = true, master_ok = true, exact_ok = true, heuristic_ok = true;
    int compared = 0;
    for (int t = 0; t < 120; t++) {
        int m = 1 + rng() % 4, n = 1 + rng() % 8;
        double tight = (t % 3 == 0) ? 0.35 : (t % 3 == 1 ? 0.6 : 0.9);
        Instance inst(random_instance(dir + "/bundle" + to_string(t), m, n, tight, rng));
        double optimum = brute_force(inst);
        double lp = mip::lp_relaxation(inst, 60).dual;
        column_generation::Result b = column_generation::bundle(inst, 30, {});
        bound_ok = bound_ok && b.converged && b.bound >= lp - 1e-6 * max(1.0, fabs(lp)) && b.bound <= optimum + EPS;
        column_generation::Result cg = column_generation::root(inst, 30, column_generation::Solver::SIMPLEX, {});
        if (cg.converged) {
            compared++;
            master_ok = master_ok && fabs(cg.lp_value - b.bound) <= 1e-5 * max(1.0, fabs(cg.lp_value));
        }
        Solution start = metaheuristics::initial_solution(inst);
        for (bool refixing : {false, true}) {
            branch_and_price::Options o;
            o.bundle_root = true;
            o.refixing = refixing;
            branch_and_price::Result r = branch_and_price::solve(inst, 60, &start, o);
            exact_ok = exact_ok && r.optimal && fabs(r.primal - optimum) < EPS && feasible(r.solution, inst)
                    && fabs(evaluate(r.solution, inst) - optimum) < EPS && r.dual <= optimum + EPS;
        }
        mip::Result rm = mip::solve_with_refixing(inst, 60, start, nullptr, true);
        exact_ok = exact_ok && rm.optimal && fabs(rm.primal - optimum) < EPS && feasible(rm.solution, inst);
        Solution tabu = ejection::search(inst, 0, 1 + t, &start);
        Solution mix = matheuristic::portfolio(inst, 2, 1 + t);
        heuristic_ok = heuristic_ok && feasible(tabu, inst) && fabs(evaluate(tabu, inst) - tabu.total_cost) < EPS
                    && tabu.total_cost <= start.total_cost + EPS && tabu.total_cost >= optimum - EPS
                    && feasible(mix, inst) && fabs(evaluate(mix, inst) - mix.total_cost) < EPS
                    && mix.total_cost >= optimum - EPS;
    }
    check(bound_ok, "bundle: converged, LP bound <= bundle bound <= optimum");
    check(master_ok, "bundle: bound = master LP value of the column generation with HiGHS (" + to_string(compared) + " cases)");
    check(exact_ok, "bundle: branch-and-price with bundle root (and re-fixing), MIP with re-fixing and bundle = brute force");
    check(heuristic_ok, "tabu search and portfolio: feasible, consistent costs, not worse than the start");
}

// Search by targets (both solvers of the decision problems) against a known
// optimum: optimal, feasible, every target ruled out below the optimum and the
// solution found at the optimum itself.
static void check_target_search(const Instance& inst, const Solution& start, double optimum, const string& name,
                                bool heuristics = false) {
    const double EPS = 1e-6;
    const char* solver_name[] = {" with SCIP", " with branch-and-price", " with both solvers"};
    for (int solver = 0; solver < 3; solver++) {
        mip::TargetOptions o;
        o.solver = solver == 0 ? mip::DecisionSolver::SCIP
                 : solver == 1 ? mip::DecisionSolver::BRANCH_AND_PRICE : mip::DecisionSolver::BOTH;
        o.heuristic_share = heuristics ? 0.01 : 0;
        mip::TargetSearch ts;
        mip::Result r = mip::target_search(inst, 60, start, &ts, o);
        bool steps_ok = true;
        for (const mip::TargetStep& step : ts.steps) {
            if (step.outcome == 'L' || step.outcome == 'M') steps_ok = steps_ok && step.target <= optimum - 1 + EPS;
            if (step.outcome == 'S') steps_ok = steps_ok && fabs(step.target - optimum) < EPS;
            steps_ok = steps_ok && step.outcome != 'T';
        }
        bool ok = r.optimal && fabs(r.primal - optimum) < EPS && feasible(r.solution, inst)
                  && fabs(evaluate(r.solution, inst) - optimum) < EPS && steps_ok && ts.start_bound <= optimum + EPS;
        check(ok, name + ": search by targets" + solver_name[solver] + (heuristics ? " and heuristics" : "") + " = optimum");
        if (!ok) {
            lock_guard<mutex> lock(g_print);
            cout << "    optimum " << optimum << ", best " << r.primal << ", bound " << r.dual << ", start bound "
                 << ts.start_bound << ", steps:";
            for (const mip::TargetStep& step : ts.steps) cout << " " << step.target << step.outcome;
            cout << "\n";
        }
    }
}

// -----------------------------------------------------------------------------
//  Facility location (fixed costs) on random instances
// -----------------------------------------------------------------------------

// random instance in the format of facility location: m n, capacity and fixed cost
// of each warehouse, demands, then costs by warehouse. Costs in [10, 50], demands
// in [5, 25], fixed costs in [20, 120] and capacities that make the warehouses
// share the sellers ('tight' times the total demand over m, at least the largest
// demand in some warehouses so that most sellers fit somewhere).
static string random_location_instance(const string& path, int m, int n, double tight, mt19937& rng) {
    vector<int> d(n);
    int total = 0, largest = 0;
    for (int j = 0; j < n; j++) {
        d[j] = 5 + rng() % 21;
        total += d[j];
        largest = max(largest, d[j]);
    }
    ofstream f(path);
    f << m << " " << n << "\n";
    for (int i = 0; i < m; i++) {
        int capacity = max(5, (int)(tight * total / m * (0.6 + 0.8 * (rng() % 100) / 100.0)));
        if (i == 0) capacity = max(capacity, largest);
        f << capacity << " " << 20 + rng() % 101 << "\n";
    }
    for (int j = 0; j < n; j++) f << d[j] << " ";
    f << "\n";
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) f << 10 + rng() % 41 << " ";
        f << "\n";
    }
    return path;
}

// cost of a solution of a facility location instance, computed here: assignment
// costs, fixed costs of the warehouses in use and the penalty of the unassigned
static double location_cost(const Solution& sol, const Instance& inst) {
    int m = inst.warehouses.size();
    vector<char> open(m, 0);
    double total = 0;
    for (int j = 0; j < (int)inst.sellers.size(); j++) {
        int i = sol.assigned_warehouse[j];
        if (i < 0) { total += inst.penalty; continue; }
        total += inst.cost[j][i];
        open[i] = 1;
    }
    for (int i = 0; i < m; i++)
        if (open[i]) total += inst.warehouses[i].fixed_cost;
    return total;
}

// optimum by enumeration with fixed costs; with fj >= 0, seller fj is forced into
// warehouse fi (forced = true) or kept out of it. 'all', if given, receives every
// optimal assignment.
static double location_brute_force(const Instance& inst, int fi = -1, int fj = -1, bool forced = false,
                                   vector<vector<int>>* all = nullptr) {
    int m = inst.warehouses.size(), n = inst.sellers.size();
    double best = 1e300;
    vector<int> capacity, users(m, 0), assignment(n, -1);
    for (const Warehouse& w : inst.warehouses) capacity.push_back(w.capacity);
    function<void(int, double)> search = [&](int j, double cost) {
        if (all == nullptr ? cost >= best : cost > best + 1e-9) return;
        if (j == n) {
            if (all != nullptr) {
                if (cost < best - 1e-9) all->clear();
                all->push_back(assignment);
            }
            best = min(best, cost);
            return;
        }
        if (!(j == fj && forced)) {
            assignment[j] = -1;
            search(j + 1, cost + inst.penalty);
        }
        for (int i = 0; i < m; i++) {
            if (j == fj && forced && i != fi) continue;
            if (j == fj && !forced && i == fi) continue;
            if (capacity[i] < inst.demand(j, i)) continue;
            capacity[i] -= inst.demand(j, i);
            double opening = users[i] == 0 ? inst.warehouses[i].fixed_cost : 0.0;
            users[i]++;
            assignment[j] = i;
            search(j + 1, cost + inst.cost[j][i] + opening);
            users[i]--;
            capacity[i] += inst.demand(j, i);
        }
        assignment[j] = -1;
    };
    search(0, 0);
    return best;
}

// Heuristics on a facility location instance with known optimum: every solution
// is feasible, its total_cost equals location_cost and is not below the optimum,
// and the improvement methods are not worse than their start. Each local search
// operator is applied from a random start until it stops: every move must lower
// location_cost by exactly the change it adds to total_cost ('moves_ok', with the
// number of moves in 'applied'). 'slow' also runs the MIP-LNS and the portfolio.
static bool location_heuristics(const Instance& inst, double optimum, mt19937& rng, bool slow,
                                map<string, bool>& moves_ok, map<string, int>& applied) {
    const double EPS = 1e-6;
    int n = inst.sellers.size(), m = inst.warehouses.size();
    auto good = [&](const Solution& sol) {
        double cost = location_cost(sol, inst);
        return feasible(sol, inst) && fabs(sol.total_cost - cost) < EPS && cost >= optimum - EPS;
    };
    // random start: each seller in a random warehouse with room, if any
    Solution random_start = inst.unassigned();
    {
        vector<int> room(m);
        for (int i = 0; i < m; i++) room[i] = inst.warehouses[i].capacity;
        for (int j = 0; j < n; j++) {
            vector<int> fit;
            for (int i = 0; i < m; i++)
                if (room[i] >= inst.demand(j, i)) fit.push_back(i);
            if (fit.empty()) continue;
            int i = fit[rng() % fit.size()];
            random_start.assign(i, j);
            room[i] -= inst.demand(j, i);
        }
        random_start.total_cost = location_cost(random_start, inst);
    }
    vector<pair<string, function<bool(Solution&)>>> ops = {
        {"assign_unassigned", [&](Solution& s) { return local_search::assign_unassigned(s, inst); }},
        {"assign_with_ejection", [&](Solution& s) { return local_search::assign_with_ejection(s, inst); }},
        {"relocate_first", [&](Solution& s) { return local_search::relocate_first_improvement(s, inst); }},
        {"relocate_best", [&](Solution& s) { return local_search::relocate_best_improvement(s, inst); }},
        {"swap_first", [&](Solution& s) { return local_search::swap_first_improvement(s, inst); }},
        {"swap_best", [&](Solution& s) { return local_search::swap_best_improvement(s, inst); }},
        {"relocate_multiple", [&](Solution& s) { return local_search::relocate_multiple(s, inst, 3); }},
        {"swap_multiple", [&](Solution& s) { return local_search::swap_multiple(s, inst, 3); }},
        {"cyclic_exchange", [&](Solution& s) { return local_search::cyclic_exchange(s, inst, 5); }},
        {"close_warehouse", [&](Solution& s) { return local_search::close_warehouse(s, inst); }},
        {"open_warehouse", [&](Solution& s) { return local_search::open_warehouse(s, inst); }},
        {"swap_warehouses", [&](Solution& s) { return local_search::swap_warehouses(s, inst, 5); }},
    };
    for (const auto& [op_name, op] : ops) {
        if (!moves_ok.count(op_name)) moves_ok[op_name] = true;
        Solution s = random_start;
        for (int step = 0; step < 100000; step++) {
            double before = location_cost(s, inst);
            if (!op(s)) break;
            applied[op_name]++;
            double after = location_cost(s, inst);
            if (!(after < before - 1e-9 && fabs(s.total_cost - after) < EPS && feasible(s, inst))) {
                moves_ok[op_name] = false;
                break;
            }
        }
    }

    bool ok = true;
    Solution nn = constructive::nearest_neighbor(inst);
    Solution ri = constructive::regret_insertion(inst);
    Solution best = metaheuristics::best_constructive(inst);
    ok = ok && good(nn) && good(ri) && good(best);
    Solution partial = nn;
    for (int j = 0; j < n; j += 3)
        if (partial.assigned_warehouse[j] >= 0) partial.remove(partial.assigned_warehouse[j], j);
    Solution completed = partial;
    constructive::complete(inst, completed);
    for (int j = 0; j < n; j++)
        if (partial.assigned_warehouse[j] >= 0) ok = ok && completed.assigned_warehouse[j] == partial.assigned_warehouse[j];
    ok = ok && good(completed);
    Solution v = random_start;
    metaheuristics::vnd(v, inst);
    ok = ok && good(v) && v.total_cost <= random_start.total_cost + EPS;
    Solution init = metaheuristics::initial_solution(inst);
    ok = ok && good(init) && good(metaheuristics::ils(inst, 20, 3, 1)) && good(metaheuristics::lns(inst, 20, max(1, n / 2), 1));
    Solution tabu = ejection::search(inst, 0, 1, &random_start);
    ok = ok && good(tabu) && tabu.total_cost <= random_start.total_cost + EPS;
    ok = ok && good(lagrangian::heuristic_solution(inst, 0, 0));
    Solution rounded = mip::lp_rounding(inst, 60).solution;
    ok = ok && good(rounded);
    ok = ok && good(mip::shmoys_tardos(inst, 60).repaired);
    if (slow) {
        Solution lns = matheuristic::mip_lns(inst, 5, max(1, n / 2), 1, 0, 5.0, matheuristic::Destroy::MIXED,
                                             matheuristic::Start::LAGRANGIAN, &random_start);
        ok = ok && good(lns) && lns.total_cost <= random_start.total_cost + EPS;
        ok = ok && good(matheuristic::portfolio(inst, 0.5, 1));
    }
    return ok;
}

static void test_location(const string& dir, mt19937& rng) {
    cout << "== Facility location (fixed costs) ==\n";
    const double EPS = 1e-6;
    bool reader_ok = true, bounds_ok = true, fixing_ok = true, reduce_ok = true, heuristics_ok = true;
    int cases = 0, opened = 0;
    map<string, bool> moves_ok;     // per local search operator
    map<string, int> applied;       // moves applied by each operator
    for (int t = 0; t < 60; t++) {
        int m = 1 + rng() % 4, n = 3 + rng() % 5;
        double tight = (t % 3 == 0) ? 0.8 : (t % 3 == 1 ? 1.2 : 2.0);
        string name = "location_tiny" + to_string(t);
        Instance inst(random_location_instance(dir + "/" + name, m, n, tight, rng));
        double penalty = 1;
        for (const Warehouse& w : inst.warehouses) penalty += w.fixed_cost;
        for (int j = 0; j < n; j++) penalty += *max_element(inst.cost[j].begin(), inst.cost[j].end());
        reader_ok = reader_ok && inst.has_fixed_costs() && (int)inst.warehouses.size() == m
                    && (int)inst.sellers.size() == n && fabs(inst.penalty - penalty) < EPS;
        vector<vector<int>> optimal;
        double optimum = location_brute_force(inst, -1, -1, false, &optimal);
        Solution empty = inst.unassigned();
        cases++;

        // bounds: LP of the strong formulation <= Dantzig-Wolfe (bundle, column
        // generation with HiGHS) <= optimum, and the subgradient bound below it
        mip::Result lp = mip::lp_relaxation(inst, 60);
        lagrangian::Result lr = lagrangian::subgradient(inst, optimum, 2000, 0, 50);
        column_generation::Result b = column_generation::bundle(inst, 60, {}, &lr.multipliers);
        vector<pair<int, vector<int>>> seeds;
        lagrangian::subgradient(inst, empty.total_cost, 500, 0, 50, &seeds);
        column_generation::Result cg = column_generation::root(inst, 60, column_generation::Solver::SIMPLEX, seeds);
        bool ok = lp.dual <= optimum + EPS && lr.bound <= optimum + EPS && b.converged && b.bound <= optimum + EPS
                  && b.bound >= lp.dual - 1e-4 * max(1.0, fabs(lp.dual)) && cg.converged
                  && fabs(cg.bound - b.bound) < 1e-4 * max(1.0, fabs(b.bound));
        bounds_ok = bounds_ok && ok;
        if (!ok) {
            lock_guard<mutex> lock(g_print);
            cout << "    " << name << ": optimum " << optimum << ", LP " << lp.dual << ", subgradient " << lr.bound
                 << ", bundle " << b.bound << (b.converged ? "" : " (not converged)") << ", column generation "
                 << cg.bound << (cg.converged ? "" : " (not converged)") << "\n";
        }

        // fixing: every penalty is a lower bound of its restricted optimum, and the
        // reduction against optimum + 1 keeps some optimal assignment
        vector<vector<double>> with, without;
        vector<double> closed;
        fixing::penalties(inst, b.pi, with, without, &closed);
        for (int i = 0; i < m; i++) {
            // the bound with warehouse i closed, against the optimum without it
            Instance without_i = inst;
            without_i.warehouses[i].capacity = 0;
            double out_i = location_brute_force(without_i);
            if (closed[i] > out_i + EPS) {
                fixing_ok = false;
                lock_guard<mutex> lock(g_print);
                cout << "    " << name << ": warehouse " << i << " closed " << closed[i] << " > " << out_i << "\n";
            }
        }
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                if (inst.demand(j, i) > inst.warehouses[i].capacity) continue;
                double in = location_brute_force(inst, i, j, true), out = location_brute_force(inst, i, j, false);
                if (with[i][j] > in + EPS || without[i][j] > out + EPS) {
                    fixing_ok = false;
                    lock_guard<mutex> lock(g_print);
                    cout << "    " << name << ": pair (" << i << ", " << j << ") with " << with[i][j] << " > " << in
                         << " or without " << without[i][j] << " > " << out << "\n";
                }
            }
        }
        fixing::Reduction r = fixing::reduce(inst, optimum + 1, 0, 3, nullptr, false, nullptr, true);
        bool kept = false;
        for (const vector<int>& a : optimal) {
            bool fits = true;
            for (int j = 0; j < n && fits; j++) {
                int i = a[j];
                if (r.forced[j] >= 0) fits = r.forced[j] == i;
                else if (i >= 0) fits = r.allowed[j][i];
            }
            for (int i = 0; i < m && fits; i++)   // the warehouses opened by the fixing serve someone
                if (r.opened[i]) fits = find(a.begin(), a.end(), i) != a.end();
            kept = kept || fits;
        }
        reduce_ok = reduce_ok && !r.no_improving_solution && kept && r.bound <= optimum + EPS;
        opened += r.warehouses_opened;

        // exact methods from the empty start
        auto right = [&](const Solution& sol, double primal, bool optimal_flag) {
            return optimal_flag && fabs(primal - optimum) < EPS && feasible(sol, inst)
                   && fabs(location_cost(sol, inst) - optimum) < EPS
                   && fabs(metaheuristics::evaluate(sol, inst) - optimum) < EPS;
        };
        mip::Result mr = mip::solve(inst, 60, &empty);
        check(right(mr.solution, mr.primal, mr.optimal), name + ": compact model = brute force");
        mip::Result bc = mip::branch_and_cut(inst, 60, &empty);
        check(right(bc.solution, bc.primal, bc.optimal), name + ": branch-and-cut = brute force");
        mip::Result mf = mip::solve_with_fixing(inst, 60, empty);
        check(right(mf.solution, mf.primal, mf.optimal), name + ": compact model with fixing = brute force");
        branch_and_price::Result bp = branch_and_price::solve(inst, 60, &empty);
        check(right(bp.solution, bp.primal, bp.optimal) && bp.root_bound <= optimum + EPS,
              name + ": branch-and-price = brute force");
        branch_and_price::Result bd = branch_and_price::solve(inst, 60);
        check(right(bd.solution, bd.primal, bd.optimal), name + ": branch-and-price from its default start = brute force");
        branch_and_price::Options o;
        o.node_fixing = true;
        branch_and_price::Result nf = branch_and_price::solve(inst, 60, &empty, o);
        check(right(nf.solution, nf.primal, nf.optimal), name + ": branch-and-price with node fixing = brute force");
        branch_and_price::Result bf = branch_and_price::solve_with_fixing(inst, 60, empty);
        check(right(bf.solution, bf.primal, bf.optimal), name + ": branch-and-price with fixing = brute force");
        branch_and_price::Options with_cuts;
        with_cuts.master_cuts = true;
        branch_and_price::Result bk = branch_and_price::solve(inst, 60, &empty, with_cuts);
        check(right(bk.solution, bk.primal, bk.optimal) && bk.root_bound <= optimum + EPS,
              name + ": branch-and-price with cuts in the master = brute force");
        for (auto solver : {mip::DecisionSolver::SCIP, mip::DecisionSolver::BRANCH_AND_PRICE, mip::DecisionSolver::BOTH}) {
            mip::TargetOptions to;
            to.solver = solver;
            to.heuristic_share = 0.01;   // the portfolio on the first reduced instance, briefly
            mip::TargetSearch ts;
            mip::Result tr = mip::target_search(inst, 60, empty, &ts, to);
            bool steps_ok = ts.heuristic_cost >= optimum - EPS;
            for (const mip::TargetStep& step : ts.steps) {
                if (step.outcome == 'L' || step.outcome == 'M') steps_ok = steps_ok && step.target <= optimum - 1 + EPS;
                if (step.outcome == 'S') steps_ok = steps_ok && fabs(step.target - optimum) < EPS;
                steps_ok = steps_ok && step.outcome != 'T';
            }
            string label = solver == mip::DecisionSolver::SCIP ? "SCIP"
                         : solver == mip::DecisionSolver::BRANCH_AND_PRICE ? "branch-and-price" : "both solvers";
            check(right(tr.solution, tr.primal, tr.optimal) && steps_ok && ts.start_bound <= optimum + EPS,
                  name + ": search by targets with " + label + " = brute force");
        }
        // cut-and-solve from the empty start and from an optimum (which assigns
        // every seller when the instance allows it, so the sparse problems force
        // warehouses open from the first one)
        for (int from_optimum = 0; from_optimum < 2; from_optimum++) {
            mip::CutAndSolve cs;
            mip::Result cr = mip::cut_and_solve(inst, 60, from_optimum ? mr.solution : empty, &cs);
            bool steps_ok = cs.steps.empty() || cs.steps[0].dense_bound <= optimum + EPS;
            for (const mip::CutAndSolveStep& step : cs.steps) steps_ok = steps_ok && step.outcome != 'T';
            check(right(cr.solution, cr.primal, cr.optimal) && steps_ok,
                  name + ": cut-and-solve from " + (from_optimum ? "an optimum" : "the empty start") + " = brute force");
        }
        // semi-Lagrangian dual ascent: every subproblem value is a lower bound
        mip::SemiLagrangian sl;
        mip::Result sr = mip::semi_lagrangian(inst, 60, empty, &sl);
        bool values_ok = !sl.steps.empty();
        for (const mip::SemiLagrangianStep& step : sl.steps)
            values_ok = values_ok && step.value <= optimum + EPS && step.outcome != 'T';
        check(right(sr.solution, sr.primal, sr.optimal) && values_ok, name + ": semi-Lagrangian dual ascent = brute force");

        // heuristics: feasible, their cost is the one computed here, never below the optimum
        heuristics_ok = heuristics_ok && location_heuristics(inst, optimum, rng, t % 2 == 0, moves_ok, applied);
    }
    check(reader_ok, "facility location: format read, fixed costs and penalty");
    check(bounds_ok, "facility location: LP <= Dantzig-Wolfe (bundle = column generation) <= optimum, subgradient <= optimum");
    check(fixing_ok, "facility location: Lagrangian penalties (pairs and closed warehouses) below the restricted optima");
    check(reduce_ok, "facility location: reduction against optimum + 1 keeps an optimal assignment");
    check(heuristics_ok, "facility location: every heuristic feasible, with its cost, not below the optimum and not "
                         "worse than its start (tiny instances)");

    // medium instances, with room for every seller as in the benchmarks of facility
    // location (with too little capacity the optimum pays penalties and the bounds
    // are weak): the exact methods against each other
    for (int t = 0; t < 20; t++) {
        int m = 4 + rng() % 7, n = 15 + rng() % 26;
        double tight = 1.5 + 0.5 * (rng() % 3);
        string name = "location_medium" + to_string(t);
        Instance inst(random_location_instance(dir + "/" + name, m, n, tight, rng));
        Solution empty = inst.unassigned();
        mip::Result mr = mip::solve(inst, 120, &empty);
        branch_and_price::Options o;
        o.node_fixing = true;
        branch_and_price::Result nf = branch_and_price::solve(inst, 120, &empty, o);
        o.master_cuts = true;
        branch_and_price::Result nc = branch_and_price::solve(inst, 120, &empty, o);
        mip::TargetOptions to;
        to.heuristic_share = 0.01;
        mip::Result tr = mip::target_search(inst, 120, empty, nullptr, to);
        mip::Result cr = mip::cut_and_solve(inst, 120, empty);
        mip::Result sr = mip::semi_lagrangian(inst, 120, empty);
        bool ok = mr.optimal && nf.optimal && nc.optimal && tr.optimal && cr.optimal && sr.optimal
                  && fabs(mr.primal - nf.primal) < EPS && fabs(mr.primal - nc.primal) < EPS && feasible(nc.solution, inst)
                  && fabs(location_cost(nc.solution, inst) - nc.primal) < EPS
                  && fabs(mr.primal - tr.primal) < EPS && fabs(mr.primal - cr.primal) < EPS
                  && fabs(mr.primal - sr.primal) < EPS && feasible(sr.solution, inst)
                  && fabs(location_cost(sr.solution, inst) - sr.primal) < EPS
                  && feasible(nf.solution, inst) && feasible(tr.solution, inst) && feasible(cr.solution, inst)
                  && fabs(location_cost(tr.solution, inst) - tr.primal) < EPS
                  && fabs(location_cost(nf.solution, inst) - nf.primal) < EPS
                  && fabs(location_cost(cr.solution, inst) - cr.primal) < EPS;
        check(ok, name + ": compact model = branch-and-price with node fixing, without and with cuts in the master"
                         " = search by targets = cut-and-solve = semi-Lagrangian");
        check(mr.optimal && location_heuristics(inst, mr.primal, rng, true, moves_ok, applied),
              name + ": every heuristic feasible, with its cost, not below the optimum and not worse than its start");
        if (!ok) {
            lock_guard<mutex> lock(g_print);
            cout << "    compact " << mr.primal << (mr.optimal ? "*" : "") << ", branch-and-price " << nf.primal
                 << (nf.optimal ? "*" : "") << ", with cuts " << nc.primal << (nc.optimal ? "*" : "") << ", targets " << tr.primal << (tr.optimal ? "*" : "")
                 << ", cut-and-solve " << cr.primal << (cr.optimal ? "*" : "") << ", semi-Lagrangian " << sr.primal
                 << (sr.optimal ? "*" : "") << "\n";
        }
    }
    for (const auto& [op, ok] : moves_ok)
        check(ok, "facility location: " + op + " lowers the cost by its own change and keeps the solution feasible");
    for (const char* op : {"close_warehouse", "open_warehouse", "swap_warehouses"})
        check(applied[op] > 0, string("facility location: ") + op + " applied at least once");
    cout << "  " << cases << " tiny instances, " << opened << " warehouses opened by the fixing against optimum + 1\n";
    cout << "  moves applied from random starts:";
    for (const auto& [op, count] : applied) cout << " " << op << " " << count;
    cout << "\n";
}

// -----------------------------------------------------------------------------
//  The ideas added after the facility location extension, each on its own
// -----------------------------------------------------------------------------

static double seconds_since(chrono::steady_clock::time_point t0) {
    return chrono::duration<double>(chrono::steady_clock::now() - t0).count();
}

static void test_ideas(const string& dir, mt19937& rng) {
    cout << "== Ideas added after facility location ==\n";
    const double EPS = 1e-6;

    // the portfolio, the tabu search and the MIP-LNS stop at a target: with one
    // that any solution reaches they return at once, and with the optimum as the
    // target they still return a valid solution
    bool target_ok = true;
    for (int t = 0; t < 12; t++) {
        int m = 1 + rng() % 4, n = 2 + rng() % 7;
        double tight = (t % 3 == 0) ? 0.35 : (t % 3 == 1 ? 0.6 : 0.9);
        Instance inst(random_instance(dir + "/target" + to_string(t), m, n, tight, rng));
        double optimum = brute_force(inst);
        Solution start = metaheuristics::initial_solution(inst);
        auto valid = [&](const Solution& s) {
            return feasible(s, inst) && fabs(evaluate(s, inst) - s.total_cost) < EPS && s.total_cost >= optimum - EPS;
        };
        auto t0 = chrono::steady_clock::now();
        Solution any = matheuristic::portfolio(inst, 20, 1 + t, 1e299);
        bool quick = seconds_since(t0) < 5;
        ejection::Options eo;
        eo.target = 1e299;
        t0 = chrono::steady_clock::now();
        Solution tabu = ejection::search(inst, 20, 1 + t, &start, eo);
        quick = quick && seconds_since(t0) < 5;
        t0 = chrono::steady_clock::now();
        Solution lns = matheuristic::mip_lns(inst, 1000000000, max(1, n / 2), 1 + t, 20, 5.0,
                                             matheuristic::Destroy::WAREHOUSES, matheuristic::Start::LAGRANGIAN,
                                             &start, 1e299);
        quick = quick && seconds_since(t0) < 5;
        Solution aimed = matheuristic::portfolio(inst, 2, 1 + t, optimum);
        bool ok = quick && valid(any) && valid(tabu) && valid(lns) && valid(aimed);
        target_ok = target_ok && ok;
        if (!ok) {
            lock_guard<mutex> lock(g_print);
            cout << "    target" << t << ": optimum " << optimum << ", portfolio " << any.total_cost << ", tabu "
                 << tabu.total_cost << ", MIP-LNS " << lns.total_cost << ", portfolio aimed at the optimum "
                 << aimed.total_cost << (quick ? "" : ", too slow") << "\n";
        }
    }
    check(target_ok, "portfolio, tabu search and MIP-LNS stop at their target and return valid solutions");

    // lifted covers of one warehouse: valid for every subset of sellers that fits,
    // checked by enumeration, at random fractional points
    int lifted = 0, stronger = 0;
    bool lifting_ok = true;
    for (int t = 0; t < 300; t++) {
        int m = 1 + rng() % 3, n = 6 + rng() % 7;
        Instance inst(random_location_instance(dir + "/lift" + to_string(t % 10), m, n, 0.8, rng));
        vector<int> sellers(n), capacity(m);
        for (int j = 0; j < n; j++) sellers[j] = j;
        for (int i = 0; i < m; i++) capacity[i] = inst.warehouses[i].capacity;
        int i = rng() % m;
        vector<double> y(m, 0.0);
        vector<vector<double>> x(m, vector<double>(n, 0.0));
        y[i] = 0.3 + 0.7 * (rng() % 1000) / 1000.0;
        for (int j = 0; j < n; j++)
            if (rng() % 4 != 0) x[i][j] = y[i] * (rng() % 1001) / 1000.0;
        location_cuts::Cover cover;
        location_cuts::separate(inst, sellers, capacity, {i}, x, y, cover);
        if (cover.group.size() != 1 || !cover.complemented.empty() || cover.minimal.size() < 2) continue;
        location_cuts::LiftedCover lc;
        location_cuts::lift(inst, sellers, capacity, cover, x, y, lc);
        lifted++;
        vector<int> a(n, 0);
        for (auto [k, c] : lc.coefficients) a[k] = c;
        bool valid = lc.warehouse == i && lc.rhs == (int)cover.minimal.size() - 1;
        for (int k : cover.minimal) valid = valid && a[k] == 1;
        for (int mask = 0; mask < (1 << n) && valid; mask++) {
            long long weight = 0, left = 0;
            for (int j = 0; j < n; j++)
                if (mask >> j & 1) {
                    weight += inst.demand(j, i);
                    left += a[j];
                }
            if (weight <= capacity[i] && left > lc.rhs) valid = false;
        }
        lifting_ok = lifting_ok && valid;
        vector<bool> extended(n, false);
        for (int k : cover.sellers) extended[k] = true;
        for (auto [k, c] : lc.coefficients)
            if (c > 1 || !extended[k]) {
                stronger++;
                break;
            }
    }
    check(lifting_ok && lifted > 0, "lifted covers valid for every subset that fits (" + to_string(lifted) + " covers)");
    check(stronger > 0, "lifting raises some coefficient or adds a seller beyond the extended cover (" +
                        to_string(stronger) + " covers)");
    cout << "  " << lifted << " covers lifted, " << stronger << " of them stronger than the extended cover\n";

    // the compact model and cut-and-solve, which separate the lifted covers, against
    // brute force on tiny facility location instances
    bool exact_ok = true;
    for (int t = 0; t < 20; t++) {
        int m = 1 + rng() % 4, n = 3 + rng() % 6;
        double tight = (t % 3 == 0) ? 0.8 : (t % 3 == 1 ? 1.2 : 2.0);
        Instance inst(random_location_instance(dir + "/exact" + to_string(t), m, n, tight, rng));
        double optimum = location_brute_force(inst);
        Solution empty = inst.unassigned();
        mip::Result mr = mip::solve(inst, 60, &empty);
        mip::Result cr = mip::cut_and_solve(inst, 60, empty);
        for (const mip::Result* r : {&mr, &cr})
            exact_ok = exact_ok && r->optimal && fabs(r->primal - optimum) < EPS && feasible(r->solution, inst)
                       && fabs(location_cost(r->solution, inst) - optimum) < EPS;
    }
    check(exact_ok, "facility location: compact model and cut-and-solve with lifted covers = brute force");

    // kernel search: feasible, with its cost, between the optimum and its start
    bool kernel_ok = true;
    int kernel_improved = 0;
    for (int t = 0; t < 20; t++) {
        int m = 2 + rng() % 4, n = 4 + rng() % 6;
        double tight = (t % 3 == 0) ? 1.2 : (t % 3 == 1 ? 1.6 : 2.0);
        Instance inst(random_location_instance(dir + "/kernel" + to_string(t), m, n, tight, rng));
        double optimum = location_brute_force(inst);
        Solution start = metaheuristics::best_constructive(inst);
        start.total_cost = metaheuristics::evaluate(start, inst);
        matheuristic::KernelSearch ks;
        Solution k = matheuristic::kernel_search(inst, 5, start, &ks);
        bool ok = feasible(k, inst) && fabs(location_cost(k, inst) - k.total_cost) < EPS
                  && k.total_cost >= optimum - EPS && k.total_cost <= start.total_cost + EPS
                  && ks.kernel + ks.added <= m;
        kernel_ok = kernel_ok && ok;
        kernel_improved += ks.improvements > 0;
        if (!ok) {
            lock_guard<mutex> lock(g_print);
            cout << "    kernel" << t << ": optimum " << optimum << ", start " << start.total_cost << ", kernel search "
                 << k.total_cost << "\n";
        }
    }
    check(kernel_ok, "facility location: kernel search feasible, with its cost, between the optimum and its start");
    check(kernel_improved > 0, "facility location: some restricted model of the kernel search improves its start");
    cout << "  kernel search improved the start with a restricted model on " << kernel_improved << " of 20 instances\n";

    // corridor method: feasible, with its cost, between the optimum and its start,
    // and optimal whenever it says so
    bool corridor_ok = true;
    int corridor_proved = 0, corridor_improved = 0;
    for (int t = 0; t < 20; t++) {
        int m = 2 + rng() % 5, n = 4 + rng() % 6;
        double tight = (t % 3 == 0) ? 1.2 : (t % 3 == 1 ? 1.6 : 2.0);
        Instance inst(random_location_instance(dir + "/corridor" + to_string(t), m, n, tight, rng));
        double optimum = location_brute_force(inst);
        Solution start = metaheuristics::best_constructive(inst);
        start.total_cost = metaheuristics::evaluate(start, inst);
        mip::Corridor cs;
        mip::Result r = mip::corridor(inst, 20, start, 1, &cs);
        bool ok = r.has_solution && feasible(r.solution, inst)
                  && fabs(location_cost(r.solution, inst) - r.primal) < EPS && r.primal >= optimum - EPS
                  && r.primal <= start.total_cost + EPS && (!r.optimal || fabs(r.primal - optimum) < EPS);
        corridor_ok = corridor_ok && ok;
        corridor_proved += r.optimal;
        corridor_improved += cs.improvements > 0;
        if (!ok) {
            lock_guard<mutex> lock(g_print);
            cout << "    corridor" << t << ": optimum " << optimum << ", start " << start.total_cost << ", corridor "
                 << r.primal << (r.optimal ? " (optimal)" : "") << "\n";
        }
    }
    check(corridor_ok, "facility location: corridor method feasible, with its cost, between the optimum and its start, "
                       "and optimal when it says so");
    check(corridor_proved > 0 && corridor_improved > 0,
          "facility location: the corridor method improves some start and proves some optimum");
    cout << "  corridor method improved " << corridor_improved << " starts and proved " << corridor_proved
         << " optima out of 20\n";

    // multi-exchange from random starts: every move lowers the cost by its own
    // change and keeps the capacities, and some paths open or close warehouses; the
    // VND, which runs it with fixed costs, stays valid
    bool exchange_ok = true, vnd_ok = true;
    int exchanges = 0, openings = 0;
    for (int t = 0; t < 30; t++) {
        int m = 2 + rng() % 6, n = 6 + rng() % 25;
        if (t % 2 == 0) {
            m = 2 + rng() % 3;
            n = 5 + rng() % 4;
        }
        double tight = (t % 3 == 0) ? 1.2 : (t % 3 == 1 ? 1.6 : 2.0);
        Instance inst(random_location_instance(dir + "/exchange" + to_string(t), m, n, tight, rng));
        Solution sol = inst.unassigned();
        vector<int> room(m), order(n);
        for (int i = 0; i < m; i++) room[i] = inst.warehouses[i].capacity;
        for (int j = 0; j < n; j++) order[j] = j;
        shuffle(order.begin(), order.end(), rng);
        for (int j : order) {
            vector<int> fits;
            for (int i = 0; i < m; i++)
                if (inst.demand(j, i) <= room[i]) fits.push_back(i);
            if (fits.empty()) continue;
            int i = fits[rng() % fits.size()];
            sol.assign(i, j);
            room[i] -= inst.demand(j, i);
        }
        sol.total_cost = location_cost(sol, inst);
        Solution start = sol;
        auto open_count = [&](const Solution& s) {
            int c = 0;
            for (const auto& members : s.sellers_per_warehouse) c += !members.empty();
            return c;
        };
        for (int step = 0; step < 1000; step++) {
            double before = location_cost(sol, inst);
            int open_before = open_count(sol);
            if (!local_search::multi_exchange(sol, inst, 4, 3)) break;
            double after = location_cost(sol, inst);
            exchanges++;
            openings += open_count(sol) != open_before;
            exchange_ok = exchange_ok && feasible(sol, inst) && after < before - 1e-9
                          && fabs(sol.total_cost - after) < EPS;
        }
        if (n <= 8 && m <= 4) {
            double optimum = location_brute_force(inst);
            Solution v = start;
            metaheuristics::vnd(v, inst);
            vnd_ok = vnd_ok && feasible(v, inst) && fabs(location_cost(v, inst) - v.total_cost) < EPS
                     && v.total_cost >= optimum - EPS && v.total_cost <= start.total_cost + EPS;
        }
    }
    check(exchange_ok && exchanges > 0, "facility location: multi-exchange lowers the cost by its own change and keeps "
                                        "the capacities (" + to_string(exchanges) + " moves)");
    check(openings > 0, "facility location: some multi-exchange paths open or close a warehouse");
    check(vnd_ok, "facility location: VND with the multi-exchange feasible, with its cost, not below the optimum");
    cout << "  " << exchanges << " multi-exchange moves from random starts, " << openings
         << " of them opening or closing a warehouse\n";

    // semi-Lagrangian dual ascent with the repair of the optimum of each subproblem:
    // optimal, and every subproblem value below the optimum
    bool semi_ok = true;
    for (int t = 0; t < 20; t++) {
        int m = 1 + rng() % 4, n = 3 + rng() % 6;
        double tight = (t % 3 == 0) ? 0.8 : (t % 3 == 1 ? 1.2 : 2.0);
        Instance inst(random_location_instance(dir + "/semi" + to_string(t), m, n, tight, rng));
        double optimum = location_brute_force(inst);
        mip::SemiLagrangian sl;
        mip::Result sr = mip::semi_lagrangian(inst, 60, metaheuristics::best_constructive(inst), &sl);
        bool ok = sr.optimal && fabs(sr.primal - optimum) < EPS && feasible(sr.solution, inst)
                  && fabs(location_cost(sr.solution, inst) - optimum) < EPS && !sl.steps.empty();
        for (const mip::SemiLagrangianStep& step : sl.steps) {
            ok = ok && step.value <= optimum + EPS && step.outcome != 'T';
        }
        semi_ok = semi_ok && ok;
        if (!ok) {
            lock_guard<mutex> lock(g_print);
            cout << "    semi" << t << ": optimum " << optimum << ", semi-Lagrangian " << sr.primal
                 << (sr.optimal ? " (optimal)" : "") << ", steps:";
            for (const mip::SemiLagrangianStep& step : sl.steps)
                cout << " mu " << step.mu << " value " << step.value << " " << step.outcome << " (" << step.unassigned
                     << " unassigned)";
            cout << "\n";
        }
    }
    check(semi_ok, "facility location: semi-Lagrangian with the repair of its subproblems = brute force, values below "
                   "the optimum");
}

static void test_check() {
    cout << "== Correctness tests of the exact methods ==\n";
    const double EPS = 1e-6;
    char dir_template[] = "/tmp/gap_check_XXXXXX";
    string dir = mkdtemp(dir_template);
    mt19937 rng(12345);

    // knapsack against enumeration
    bool knapsack_ok = true;
    for (int trial = 0; trial < 20000; trial++) {
        int n = rng() % 13, capacity = rng() % 40;
        vector<double> profit(n);
        vector<int> weight(n);
        for (int k = 0; k < n; k++) {
            profit[k] = (int)(rng() % 41) - 10 + (rng() % 2 ? 0.5 : 0.0);
            weight[k] = 1 + rng() % 20;
        }
        double best = 0;
        for (int mask = 0; mask < (1 << n); mask++) {
            int w = 0;
            double p = 0;
            for (int k = 0; k < n; k++)
                if (mask >> k & 1) { w += weight[k]; p += profit[k]; }
            if (w <= capacity && p > best) best = p;
        }
        vector<int> chosen;
        double value = knapsack::solve(profit, weight, capacity, chosen);
        int w = 0;
        double p = 0;
        for (int k : chosen) { w += weight[k]; p += profit[k]; }
        knapsack_ok = knapsack_ok && fabs(value - best) < 1e-9 && fabs(p - value) < 1e-9 && w <= capacity;
    }
    check(knapsack_ok, "knapsack = enumeration on 20000 random cases");
    test_fixing(dir, rng);
    test_refixing(dir, rng);
    test_bundle(dir, rng);

    // tiny instances: every method against brute force
    for (int t = 0; t < 150; t++) {
        int m = 1 + rng() % 3, n = 1 + rng() % 8;
        double tight = (t % 3 == 0) ? 0.35 : (t % 3 == 1 ? 0.6 : 0.9);
        string name = "tiny" + to_string(t);
        Instance inst(random_instance(dir + "/" + name, m, n, tight, rng));
        double optimum = brute_force(inst);

        mip::Result r = mip::solve(inst, 60);
        check(r.optimal && fabs(r.primal - optimum) < EPS && feasible(r.solution, inst)
              && fabs(evaluate(r.solution, inst) - optimum) < EPS, name + ": compact model = brute force");

        branch_and_price::Result b = branch_and_price::solve(inst, 60);
        check(b.optimal && fabs(b.primal - optimum) < EPS && feasible(b.solution, inst)
              && fabs(evaluate(b.solution, inst) - optimum) < EPS, name + ": branch-and-price = brute force");

        // every technique of the branch-and-price switched off, one at a time and all
        for (int variant = 0; variant < 7; variant++) {
            branch_and_price::Options o;
            if (variant == 0 || variant == 6) o.early_termination = false;
            if (variant == 1 || variant == 6) o.extra_columns = false;
            if (variant == 2 || variant == 6) o.column_aging = false;
            if (variant == 3 || variant == 6) o.automatic_smoothing = false;
            if (variant == 4 || variant == 6) o.strong_branching = false;
            if (variant == 5 || variant == 6) o.restricted_master_heuristic = false;
            branch_and_price::Result v = branch_and_price::solve(inst, 60, nullptr, o);
            check(v.optimal && fabs(v.primal - optimum) < EPS && feasible(v.solution, inst),
                  name + ": branch-and-price variant " + to_string(variant) + " = brute force");
        }

        // without an initial solution the root is not pruned before the column
        // generation converges, so its bound is the Lagrangian dual
        Solution empty;
        empty.sellers_per_warehouse.assign(m, {});
        empty.assigned_warehouse.assign(n, -1);
        empty.total_cost = n * inst.penalty;
        branch_and_price::Result full = branch_and_price::solve(inst, 60, &empty);
        check(full.optimal && fabs(full.primal - optimum) < EPS, name + ": branch-and-price from scratch = brute force");

        // node fixing, from the default start and from scratch
        branch_and_price::Options with_fixing;
        with_fixing.node_fixing = true;
        branch_and_price::Result nf = branch_and_price::solve(inst, 60, nullptr, with_fixing);
        branch_and_price::Result nf_full = branch_and_price::solve(inst, 60, &empty, with_fixing);
        check(nf.optimal && fabs(nf.primal - optimum) < EPS && feasible(nf.solution, inst)
              && nf_full.optimal && fabs(nf_full.primal - optimum) < EPS && feasible(nf_full.solution, inst)
              && nf_full.root_bound <= optimum + EPS,
              name + ": branch-and-price with node fixing = brute force");

        check_target_search(inst, metaheuristics::initial_solution(inst), optimum, name);
        check_target_search(inst, empty, optimum, name + " from scratch");

        mip::Result lp = mip::lp_relaxation(inst, 60);
        lagrangian::Result lr = lagrangian::subgradient(inst, optimum, 3000);
        check(lp.dual <= optimum + EPS && lr.bound <= optimum + EPS, name + ": LP and Lagrangian bounds <= optimum");
        // the root may still be pruned once ceil(bound) reaches the incumbent (integer costs)
        check(full.root_bound >= lp.dual - EPS && full.root_bound <= optimum + EPS
              && lr.bound <= ceil(full.root_bound - EPS) + EPS,
              name + ": LP <= column generation bound, Lagrangian <= column generation bound");

        // every start and destruction operator of the matheuristic
        for (auto start : {matheuristic::Start::CONSTRUCTIVE, matheuristic::Start::LP_ROUNDING,
                           matheuristic::Start::LAGRANGIAN}) {
            for (auto op : {matheuristic::Destroy::RANDOM, matheuristic::Destroy::WAREHOUSES,
                            matheuristic::Destroy::MIXED}) {
                Solution mh = matheuristic::mip_lns(inst, 5, 3, 1, 0, 5.0, op, start);
                check(feasible(mh, inst) && mh.total_cost >= optimum - EPS
                      && fabs(mh.total_cost - evaluate(mh, inst)) < EPS,
                      name + ": matheuristic feasible and consistent");
            }
        }

        // rounding of the LP: basic solution with at most m split sellers
        mip::Rounding rounding = mip::lp_rounding(inst, 60);
        check(rounding.split <= m && feasible(rounding.solution, inst)
              && fabs(rounding.solution.total_cost - evaluate(rounding.solution, inst)) < EPS
              && fabs(rounding.lp_bound - lp.dual) < 1e-6 * max(1.0, fabs(lp.dual)),
              name + ": LP rounding feasible, at most m split sellers, same LP bound");

        // rounding of Shmoys and Tardos: cost at most the LP bound, load at most
        // b_i + max d_ij, and a feasible repair
        mip::ShmoysTardos st = mip::shmoys_tardos(inst, 60);
        check(st.cost <= lp.dual + 1e-6 && st.within_bound && fabs(st.lp_bound - lp.dual) < 1e-6
              && feasible(st.repaired, inst) && fabs(st.repaired.total_cost - evaluate(st.repaired, inst)) < EPS
              && fabs(st.cost - evaluate(st.assignment, inst)) < EPS,
              name + ": Shmoys-Tardos cost <= LP, load within the bound, feasible repair");

        // cover inequalities and the root of SCIP: valid bounds
        mip::CutResult covers = mip::cover_cuts(inst, 60);
        mip::Result root = mip::root_node(inst, 60);
        check(covers.bound >= lp.dual - EPS && covers.bound <= optimum + EPS && root.dual <= optimum + EPS,
              name + ": LP <= cover bound <= optimum, root bound <= optimum");

        // exact knapsack separation: the bound of the Dantzig-Wolfe master, which the
        // column generation with HiGHS also reaches (simplex and interior point)
        mip::CutResult exact = mip::exact_knapsack_cuts(inst, 60);
        vector<pair<int, vector<int>>> seed_columns;
        lagrangian::subgradient(inst, n * inst.penalty, 500, 0, 50, &seed_columns);
        column_generation::Result cg_simplex =
            column_generation::root(inst, 60, column_generation::Solver::SIMPLEX, seed_columns);
        column_generation::Result cg_interior =
            column_generation::root(inst, 60, column_generation::Solver::INTERIOR_POINT, seed_columns);
        check(exact.bound >= covers.bound - EPS && exact.bound <= optimum + EPS
              && cg_simplex.converged && cg_interior.converged
              && fabs(cg_simplex.bound - exact.bound) < 1e-4 * max(1.0, fabs(exact.bound))
              && fabs(cg_interior.bound - exact.bound) < 1e-4 * max(1.0, fabs(exact.bound)),
              name + ": covers <= exact separation = column generation (simplex, interior point) <= optimum");

        // branch-and-cut with exact separation
        mip::Result bc = mip::branch_and_cut(inst, 60);
        check(bc.optimal && fabs(bc.primal - optimum) < EPS && feasible(bc.solution, inst),
              name + ": branch-and-cut = brute force");

        // shadow prices of the capacities: the LP of HiGHS has the same optimum
        mip::CapacityDuals duals = mip::capacity_duals(inst, 60);
        bool prices_ok = duals.solved && fabs(duals.lp_bound - lp.dual) < 1e-6 * max(1.0, fabs(lp.dual));
        for (double price : duals.shadow_price) prices_ok = prices_ok && price >= 0;
        check(prices_ok, name + ": capacity duals of HiGHS consistent with the LP of SCIP");

        // Lagrangian heuristic
        lagrangian::Result heuristic = lagrangian::subgradient(inst, n * inst.penalty, 2000, 0, 50, nullptr, 100, 10);
        Solution from_relaxation = lagrangian::heuristic_solution(inst, 0, 0);
        check(heuristic.has_solution && feasible(heuristic.solution, inst)
              && fabs(heuristic.solution.total_cost - evaluate(heuristic.solution, inst)) < EPS
              && heuristic.solution.total_cost >= optimum - EPS && heuristic.bound <= optimum + EPS
              && feasible(from_relaxation, inst) && from_relaxation.total_cost >= optimum - EPS,
              name + ": Lagrangian heuristic feasible and consistent");
    }

    // medium instances with tight capacities: compact model against branch-and-price
    long long nodes = 0;
    long long nf_nodes = 0, nf_pairs = 0, nf_prunings = 0, nf_reductions = 0;
    int cover_cuts = 0, st_overloaded = 0;
    for (int t = 0; t < 40; t++) {
        int m = 3 + rng() % 6, n = 12 + rng() % 29;
        double tight = 0.5 + 0.1 * (rng() % 4);
        string name = "medium" + to_string(t);
        Instance inst(random_instance(dir + "/" + name, m, n, tight, rng));
        mip::Result r = mip::solve(inst, 120);
        branch_and_price::Result b = branch_and_price::solve(inst, 120);
        check(r.optimal && b.optimal && fabs(r.primal - b.primal) < EPS && feasible(b.solution, inst),
              name + ": compact model = branch-and-price");
        nodes += b.nodes;

        branch_and_price::Options with_fixing;
        with_fixing.node_fixing = true;
        branch_and_price::Result nf = branch_and_price::solve(inst, 120, nullptr, with_fixing);
        check(nf.optimal && fabs(r.primal - nf.primal) < EPS && feasible(nf.solution, inst),
              name + ": compact model = branch-and-price with node fixing");
        nf_nodes += nf.nodes;
        nf_pairs += nf.node_fixed_pairs;
        nf_prunings += nf.node_prunings;
        nf_reductions += nf.node_reductions;

        if (r.optimal) check_target_search(inst, metaheuristics::initial_solution(inst), r.primal, name);

        mip::Rounding rounding = mip::lp_rounding(inst, 60);
        mip::ShmoysTardos st = mip::shmoys_tardos(inst, 60);
        check(st.cost <= rounding.lp_bound + 1e-6 && st.within_bound && feasible(st.repaired, inst),
              name + ": Shmoys-Tardos cost <= LP, load within the bound, feasible repair");
        st_overloaded += st.overloaded;
        mip::CutResult covers = mip::cover_cuts(inst, 60);
        check(rounding.split <= m && feasible(rounding.solution, inst)
              && covers.bound >= rounding.lp_bound - EPS && covers.bound <= r.primal + EPS,
              name + ": at most m split sellers, LP <= cover bound <= optimum");
        cover_cuts += covers.cuts;

        Solution s = metaheuristics::initial_solution(inst);
        double before = s.total_cost;
        vector<int> freed;
        for (int j = 0; j < n; j += 2) freed.push_back(j);
        double delta = mip::reoptimize(inst, s, freed, 30);
        check(delta <= EPS && feasible(s, inst) && fabs(s.total_cost - evaluate(s, inst)) < EPS
              && fabs(before + delta - s.total_cost) < EPS, name + ": reoptimization never worsens");
    }
    string cleanup = "rm -rf " + dir;
    if (system(cleanup.c_str()) != 0) cout << "  could not remove " << dir << "\n";
    cout << "  branch-and-price nodes on the medium instances: " << nodes << "\n";
    cout << "  with node fixing: " << nf_nodes << " nodes, " << nf_pairs << " pairs fixed, " << nf_reductions
         << " nodes solved again, " << nf_prunings << " nodes pruned\n";
    cout << "  cover inequalities on the medium instances: " << cover_cuts << "\n";
    cout << "  warehouses overloaded by Shmoys-Tardos on the medium instances: " << st_overloaded << "\n";
    cout << "  " << g_pass << " PASS, " << g_fail << " FAIL\n";
}

// -----------------------------------------------------------------------------
//  main / dispatch
// -----------------------------------------------------------------------------

int main(int argc, char** argv) {
    string mode = (argc > 1) ? argv[1] : "check";

    if      (mode == "check") {
        test_check();
        char dir_template[] = "/tmp/gap_location_XXXXXX";
        mt19937 rng(1999);
        test_location(mkdtemp(dir_template), rng);
        char ideas_template[] = "/tmp/gap_ideas_XXXXXX";
        mt19937 ideas_rng(2718);
        test_ideas(mkdtemp(ideas_template), ideas_rng);
        cout << "  " << g_pass << " PASS, " << g_fail << " FAIL\n";
    }
    else if (mode == "ideas") {
        char dir_template[] = "/tmp/gap_ideas_XXXXXX";
        string dir = mkdtemp(dir_template);
        mt19937 rng(2718);
        test_ideas(dir, rng);
        string cleanup = "rm -rf " + dir;
        if (system(cleanup.c_str()) != 0) cout << "  could not remove " << dir << "\n";
        cout << "  " << g_pass << " PASS, " << g_fail << " FAIL\n";
    }
    else if (mode == "location") {
        char dir_template[] = "/tmp/gap_location_XXXXXX";
        mt19937 rng(1999);
        test_location(mkdtemp(dir_template), rng);
        cout << "  " << g_pass << " PASS, " << g_fail << " FAIL\n";
    }
    else if (mode == "bundle") {
        char dir_template[] = "/tmp/gap_bundle_XXXXXX";
        mt19937 rng(2027);
        test_bundle(mkdtemp(dir_template), rng);
        cout << "  " << g_pass << " PASS, " << g_fail << " FAIL\n";
    }
    else if (mode == "refixing") {
        char dir_template[] = "/tmp/gap_refixing_XXXXXX";
        mt19937 rng(2026);
        test_refixing(mkdtemp(dir_template), rng);
        cout << "  " << g_pass << " PASS, " << g_fail << " FAIL\n";
    }
    else if (mode == "targetcheck") {
        // search by targets against brute force (tiny) and the compact model (medium)
        char dir_template[] = "/tmp/gap_targetcheck_XXXXXX";
        string dir = mkdtemp(dir_template);
        mt19937 rng(4242);
        for (int t = 0; t < 150; t++) {
            int m = 1 + rng() % 3, n = 1 + rng() % 8;
            double tight = (t % 3 == 0) ? 0.35 : (t % 3 == 1 ? 0.6 : 0.9);
            string name = "tiny" + to_string(t);
            Instance inst(random_instance(dir + "/" + name, m, n, tight, rng));
            Solution empty;
            empty.sellers_per_warehouse.assign(m, {});
            empty.assigned_warehouse.assign(n, -1);
            double optimum = brute_force(inst);
            check_target_search(inst, metaheuristics::initial_solution(inst), optimum, name);
            check_target_search(inst, empty, optimum, name + " from scratch");
            if (t % 5 == 0) check_target_search(inst, empty, optimum, name + " from scratch", true);
        }
        for (int t = 0; t < 40; t++) {
            int m = 3 + rng() % 6, n = 12 + rng() % 29;
            double tight = 0.5 + 0.1 * (rng() % 4);
            string name = "medium" + to_string(t);
            Instance inst(random_instance(dir + "/" + name, m, n, tight, rng));
            mip::Result r = mip::solve(inst, 120);
            check(r.optimal, name + ": compact model solved");
            if (r.optimal) {
                check_target_search(inst, metaheuristics::initial_solution(inst), r.primal, name);
                check_target_search(inst, metaheuristics::initial_solution(inst), r.primal, name, true);
            }
        }
        string cleanup = "rm -rf " + dir;
        if (system(cleanup.c_str()) != 0) cout << "  could not remove " << dir << "\n";
        cout << "  " << g_pass << " PASS, " << g_fail << " FAIL\n";
    }
    else {
        cerr << "unknown mode: " << mode << "\n"
             << "usage: ./build/test_exact [check|refixing|bundle|targetcheck|location]\n";
        return 1;
    }

    if (g_fail > 0) {
        cerr << "\n*** " << g_fail << " test(s) failed ***\n";
        return 1;
    }
    return 0;
}
