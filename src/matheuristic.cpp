#include "gap/matheuristic.h"
#include "gap/ejection_chains.h"
#include "gap/knapsack.h"
#include "gap/lagrangian_bound.h"
#include "gap/metaheuristics.h"
#include "gap/mip_model.h"
#include <algorithm>
#include <chrono>
#include <numeric>
#include <random>

using namespace std;

namespace matheuristic {

namespace {

// 'destroy' assigned sellers chosen at random.
vector<int> random_sellers(const Solution& sol, int destroy, mt19937& rng) {
    vector<int> assigned;
    for (int j = 0; j < (int)sol.assigned_warehouse.size(); j++) {
        if (sol.assigned_warehouse[j] >= 0) assigned.push_back(j);
    }
    shuffle(assigned.begin(), assigned.end(), rng);
    if ((int)assigned.size() > destroy) assigned.resize(destroy);
    return assigned;
}

// The sellers of the warehouses of a random seller, from its cheapest warehouse
// on, until at least 'destroy' sellers (or every warehouse) are taken.
vector<int> warehouse_sellers(const Instance& inst, const Solution& sol, int destroy, mt19937& rng) {
    int n = inst.sellers.size();
    int seed_seller = uniform_int_distribution<int>(0, n - 1)(rng);
    vector<int> freed;
    for (const auto& [distance, i] : inst.sellers[seed_seller].distances) {
        if ((int)freed.size() >= destroy) break;
        for (int j : sol.sellers_per_warehouse[i]) freed.push_back(j);
    }
    return freed;
}

}

Solution mip_lns(const Instance& inst, int iterations, int destroy, unsigned seed,
                 double seconds, double sub_time_limit, Destroy op, Start start_from, const Solution* initial,
                 double target) {
    mt19937 rng(seed);
    auto start = chrono::high_resolution_clock::now();
    auto elapsed = [&] {
        return chrono::duration_cast<chrono::milliseconds>(
            chrono::high_resolution_clock::now() - start).count() / 1000.0;
    };
    auto left = [&] { return seconds > 0 ? max(1e-3, seconds - elapsed()) : 0.0; };

    Solution best;
    if (initial != nullptr) {
        best = *initial;
        best.total_cost = metaheuristics::evaluate(best, inst);
    } else if (start_from == Start::LAGRANGIAN) {
        best = lagrangian::heuristic_solution(inst, 0.6 * seconds, seconds);
    } else {
        best = metaheuristics::initial_solution(inst, seconds > 0 ? seconds / 2 : 0);
        if (start_from == Start::LP_ROUNDING && (seconds <= 0 || elapsed() < seconds)) {
            Solution rounded = mip::lp_rounding(inst, left()).solution;
            metaheuristics::vnd(rounded, inst, left());
            rounded.total_cost = metaheuristics::evaluate(rounded, inst);
            if (rounded.total_cost < best.total_cost) best = rounded;
        }
    }

    int n_sellers = inst.sellers.size();
    for (int it = 0; (seconds > 0 || it < iterations) && best.total_cost > target + 1e-9; it++) {
        double limit = sub_time_limit;
        if (seconds > 0) {
            if (elapsed() >= seconds) break;
            limit = min(limit, left());
        }
        bool by_warehouses = op == Destroy::WAREHOUSES
                          || (op == Destroy::MIXED && uniform_int_distribution<int>(0, 1)(rng) == 1);
        vector<int> freed = by_warehouses ? warehouse_sellers(inst, best, destroy, rng)
                                          : random_sellers(best, destroy, rng);
        for (int j = 0; j < n_sellers; j++) {
            if (best.assigned_warehouse[j] < 0) freed.push_back(j);
        }
        // Repair: SCIP reassigns the freed sellers optimally (or as well as it can
        // within the limit); the solution only changes if it improves.
        mip::reoptimize(inst, best, freed, limit);
    }
    best.total_cost = metaheuristics::evaluate(best, inst);
    return best;
}

Solution portfolio(const Instance& inst, double seconds, unsigned seed, double target) {
    auto start = chrono::high_resolution_clock::now();
    auto elapsed = [&] {
        return chrono::duration_cast<chrono::milliseconds>(
            chrono::high_resolution_clock::now() - start).count() / 1000.0;
    };
    auto until = [&](double fraction) { return max(1e-3, fraction * seconds - elapsed()); };
    auto reached = [&](const Solution& s) { return s.total_cost <= target + 1e-9; };
    Solution best = mip::lp_rounding(inst, until(0.15)).solution;
    metaheuristics::vnd(best, inst, until(0.2));
    best.total_cost = metaheuristics::evaluate(best, inst);
    if (reached(best)) return best;
    Solution lagrangian_start = lagrangian::heuristic_solution(inst, until(0.3), until(0.4));
    if (lagrangian_start.total_cost < best.total_cost) best = lagrangian_start;
    if (reached(best)) return best;
    ejection::Options tabu_options;
    tabu_options.target = target;
    Solution tabu = ejection::search(inst, until(0.6), seed, &best, tabu_options);
    if (tabu.total_cost < best.total_cost) best = tabu;
    if (reached(best)) return best;
    int n = inst.sellers.size();
    best = mip_lns(inst, 1000000000, min(100, n / 2), seed, until(1.0), 5.0, Destroy::WAREHOUSES, Start::LAGRANGIAN, &best,
                   target);
    best.total_cost = metaheuristics::evaluate(best, inst);
    return best;
}

Solution kernel_search(const Instance& inst, double seconds, const Solution& start, KernelSearch* stats) {
    auto t0 = chrono::high_resolution_clock::now();
    auto left = [&] {
        double spent = chrono::duration_cast<chrono::milliseconds>(chrono::high_resolution_clock::now() - t0).count()
                       / 1000.0;
        return max(1e-3, seconds - spent);
    };
    KernelSearch st;
    Solution best = start;
    best.total_cost = metaheuristics::evaluate(best, inst);
    int m = inst.warehouses.size(), n = inst.sellers.size();
    if (inst.has_fixed_costs() && m > 0) {
        // reduced cost of opening each warehouse for the multipliers of the subgradient method
        lagrangian::Result lr = lagrangian::subgradient(inst, best.total_cost, 2000, 0.1 * seconds, 50);
        vector<double> reduced(m, 0.0);
        for (int i = 0; i < m; i++) {
            vector<double> profit(n, 0.0);
            vector<int> weight(n), chosen;
            for (int j = 0; j < n; j++) {
                if (!lr.multipliers.empty()) profit[j] = lr.multipliers[j] - inst.cost[j][i];
                weight[j] = inst.demand(j, i);
            }
            reduced[i] = inst.warehouses[i].fixed_cost
                         - knapsack::solve(profit, weight, inst.warehouses[i].capacity, chosen);
        }
        vector<int> order(m);
        iota(order.begin(), order.end(), 0);
        stable_sort(order.begin(), order.end(), [&](int a, int b) { return reduced[a] < reduced[b]; });
        vector<bool> in_kernel(m, false);
        for (int i = 0; i < m; i++)
            in_kernel[i] = !best.sellers_per_warehouse[i].empty() || reduced[i] < 0;
        vector<int> rest;
        for (int i : order)
            if (!in_kernel[i]) rest.push_back(i);
        st.kernel = m - rest.size();
        int count = min(10, (int)rest.size());
        vector<vector<int>> buckets(count);
        for (int t = 0; t < (int)rest.size(); t++) buckets[t * count / rest.size()].push_back(rest[t]);
        st.buckets = count;
        // the kernel alone (bucket -1), then the kernel with each bucket
        for (int b = -1; b < count; b++) {
            double limit = left() / (count - b);
            Instance restricted = inst;
            vector<bool> allowed = in_kernel;
            if (b >= 0)
                for (int i : buckets[b]) allowed[i] = true;
            for (int i = 0; i < m; i++) {
                if (allowed[i]) continue;
                restricted.warehouses[i].capacity = 0;
                restricted.warehouses[i].fixed_cost = 0;
            }
            mip::Result r = mip::solve(restricted, limit, &best);
            if (!r.has_solution) continue;
            Solution candidate = r.solution;
            candidate.total_cost = metaheuristics::evaluate(candidate, inst);
            if (candidate.total_cost >= best.total_cost - 1e-9) continue;
            best = candidate;
            st.improvements++;
            if (b < 0) continue;
            for (int i : buckets[b]) {
                if (best.sellers_per_warehouse[i].empty() || in_kernel[i]) continue;
                in_kernel[i] = true;
                st.added++;
            }
        }
    }
    metaheuristics::vnd(best, inst, left());
    best.total_cost = metaheuristics::evaluate(best, inst);
    if (stats != nullptr) *stats = st;
    return best;
}

}
