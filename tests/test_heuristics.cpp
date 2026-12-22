// =============================================================================
//  test_heuristics.cpp - correctness of the heuristics for the GAP
//
//  Feasibility of every solution and incremental cost equal to the recomputed
//  one, for the constructive heuristics, the local search operators and the VND,
//  on one small instance of groups a, b and e. It needs no solver.
//
//  RUN (from the root of the repository):  ./build/test_heuristics
// =============================================================================


#include <atomic>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "gap/constructive_heuristics.h"
#include "gap/experiments.h"
#include "gap/instance.h"
#include "gap/local_search.h"
#include "gap/metaheuristics.h"
#include "gap/solution.h"

using namespace std;
using namespace experiments;

// -----------------------------------------------------------------------------
//  Correctness tests
// -----------------------------------------------------------------------------

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const string& desc) {
    if (ok) { g_pass++; }
    else { g_fail++; cout << "  [FAIL] " << desc << "\n"; }
}

static void test_check() {
    cout << "== Correctness tests ==\n";
    const double EPS = 1e-6;
    // small representative instances (one of each group)
    vector<string> cases = {
        "instances/gap/gap_a/a05100",
        "instances/gap/gap_b/b05100",
        "instances/gap/gap_e/e05100",
    };
    for (const string& path : cases) {
        Instance inst(path);

        // --- constructive heuristics: feasible and total_cost matches evaluate ---
        Solution nn = constructive::nearest_neighbor(inst);
        check(feasible(nn, inst), path + ": nearest_neighbor feasible");
        check(fabs(nn.total_cost - evaluate(nn, inst)) < EPS,
              path + ": nearest_neighbor total_cost == evaluate");

        Solution ri = constructive::regret_insertion(inst);
        check(feasible(ri, inst), path + ": regret_insertion feasible");
        check(fabs(ri.total_cost - evaluate(ri, inst)) < EPS,
              path + ": regret_insertion total_cost == evaluate");

        // --- regret heuristic of Martello and Toth: with the cost it is the regret
        //     insertion, and every measure gives a feasible, consistent solution ---
        Solution rc = constructive::regret_greedy(inst, constructive::Desirability::COST);
        check(rc.assigned_warehouse == ri.assigned_warehouse,
              path + ": regret_greedy(COST) == regret_insertion");
        for (auto d : {constructive::Desirability::DEMAND, constructive::Desirability::RELATIVE_DEMAND}) {
            Solution rg = constructive::regret_greedy(inst, d);
            check(feasible(rg, inst) && fabs(rg.total_cost - evaluate(rg, inst)) < EPS,
                  path + ": regret_greedy feasible and consistent");
        }

        // --- completion of a partial solution: feasible, consistent, and it keeps
        //     the sellers already assigned ---
        Solution partial = rc;
        for (int j = 0; j < (int)partial.assigned_warehouse.size(); j += 3) {
            if (partial.assigned_warehouse[j] >= 0) partial.remove(partial.assigned_warehouse[j], j);
        }
        Solution completed = partial;
        constructive::complete(inst, completed);
        bool kept = true;
        for (int j = 0; j < (int)partial.assigned_warehouse.size(); j++) {
            if (partial.assigned_warehouse[j] >= 0)
                kept = kept && completed.assigned_warehouse[j] == partial.assigned_warehouse[j];
        }
        check(kept && feasible(completed, inst) && fabs(completed.total_cost - evaluate(completed, inst)) < EPS
              && unassigned(completed) <= unassigned(partial),
              path + ": complete keeps the partial solution, feasible and consistent");

        // --- local search: the incremental cost (delta) still matches the
        //     recomputed one, and the solution stays feasible ---
        vector<pair<string, function<bool(Solution&, const Instance&)>>> ops = {
            {"relocate_first", local_search::relocate_first_improvement},
            {"relocate_best",  local_search::relocate_best_improvement},
            {"swap_first",     local_search::swap_first_improvement},
            {"swap_best",      local_search::swap_best_improvement},
        };
        for (auto& op : ops) {
            Solution s = nn;
            while (op.second(s, inst)) {}   // until a local optimum
            check(feasible(s, inst), path + ": " + op.first + " feasible");
            check(fabs(s.total_cost - evaluate(s, inst)) < EPS,
                  path + ": " + op.first + " incremental cost == evaluate");
            check(evaluate(s, inst) <= evaluate(nn, inst) + EPS,
                  path + ": " + op.first + " does not worsen");
        }

        // --- full VND: feasible and consistent cost ---
        Solution v = nn;
        metaheuristics::vnd(v, inst);
        check(feasible(v, inst), path + ": vnd feasible");
        check(fabs(v.total_cost - evaluate(v, inst)) < EPS, path + ": vnd consistent cost");
    }
    cout << "  " << g_pass << " PASS, " << g_fail << " FAIL\n";
}

// -----------------------------------------------------------------------------
//  E1 - Constructive heuristics (RQ1)
// -----------------------------------------------------------------------------

int main() {
    test_check();
    if (g_fail > 0) {
        cerr << "\n*** " << g_fail << " test(s) failed ***\n";
        return 1;
    }
    return 0;
}
