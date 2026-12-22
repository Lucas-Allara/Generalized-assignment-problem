// =============================================================================
//  gap_exact_experiments.cpp - experiments of the lower bounds, the exact methods
//  and the matheuristic (they need SCIP)
//
//  RUN (from the root of the repository):
//    ./build/gap_exact_experiments e7 [threads]     relaxations, their heuristics and the exact methods
//    ./build/gap_exact_experiments e8 [threads]     tuning of the matheuristic
//    ./build/gap_exact_experiments e9 [threads]     LNS against the matheuristic on the 58 instances
//    ./build/gap_exact_experiments e11 [threads]    covers and exact knapsack cuts against the Lagrangian
//                                                   bound (reads e7)
//    ./build/gap_exact_experiments e12 [threads]    rounding of Shmoys and Tardos against the simple one
//    ./build/gap_exact_experiments e13 [threads]    ablation of the techniques of the branch-and-price
//    ./build/gap_exact_experiments e14 [threads]    simplex, interior point and bundle method for the root master
//    ./build/gap_exact_experiments e15 [threads]    shadow prices and sensitivity of the real instance
//    ./build/gap_exact_experiments e16 [threads]    better start (MIP-LNS) and re-fixing against the fixing
//                                                   of E7 (reads e7)
//    ./build/gap_exact_experiments e17 [threads]    stronger heuristics for type d and the bundle master on
//                                                   the instances still open (reads the table of gaps)
//    ./build/gap_exact_experiments gaps             true gaps of every method (reads e5, e7, e9 and, if
//                                                   present, e16 and e17 for the best bounds)
//
//  The instances are distributed among 'threads' threads (default 8), each with
//  its own SCIP; the times are therefore measured with several runs in parallel.
//  The CSV files are written to results/.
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
#include "gap/matheuristic.h"
#include "gap/metaheuristics.h"
#include "gap/mip_model.h"
#include "gap/variable_fixing.h"

using namespace std;
using namespace experiments;


// time limit (seconds) of the compact model and of the branch-and-price in E7
static const double EXACT_TIME_LIMIT = 600;

// configuration of the matheuristic in E9, chosen with the tuning of E8: the
// Lagrangian start was the best on all five tuning instances (from the
// constructive solution the instances of type e stay far from the optimum, and on
// e801600 the LP takes too much of the budget for the rounding), and freeing the
// sellers of related warehouses, 100 at a time, had the lowest mean excess over the
// best configuration (0.10%, tied with the mixed operator). The size is capped at
// half of the sellers so that the sub-MIP remains a neighborhood.
static const matheuristic::Start MIP_LNS_START = matheuristic::Start::LAGRANGIAN;
static const matheuristic::Destroy MIP_LNS_OPERATOR = matheuristic::Destroy::WAREHOUSES;
static int mip_lns_destroy(int n) { return min(100, n / 2); }

static mutex g_print;
static int g_pass = 0, g_fail = 0;
static void check(bool ok, const string& desc) {
    lock_guard<mutex> lock(g_print);
    if (ok) { g_pass++; }
    else { g_fail++; cout << "  [FAIL] " << desc << "\n"; }
}

// Runs task(k) for k = 0..count-1 on 'threads' threads.
static void parallel_for(int count, int threads, const function<void(int)>& task) {
    atomic<int> next(0);
    vector<thread> pool;
    for (int t = 0; t < max(1, threads); t++) {
        pool.emplace_back([&] {
            for (int k = next++; k < count; k = next++) task(k);
        });
    }
    for (thread& th : pool) th.join();
}

// Results of the tasks already finished by an interrupted run: each task appends a
// line "key<TAB>value" to results/<name>.partial when it ends, and a new run of the
// same experiment reuses those values. The file is removed when the experiment ends.
class Checkpoint {
public:
    explicit Checkpoint(const string& name) : path_(output(name + ".partial")) {
        ifstream input(path_);
        string line;
        while (getline(input, line)) {
            size_t tab = line.find('\t');
            if (tab != string::npos) done_[line.substr(0, tab)] = line.substr(tab + 1);
        }
        if (!done_.empty()) cout << "  resuming: " << done_.size() << " tasks already done\n";
        out_.open(path_, ios::app);
    }
    bool get(const string& key, string& value) {
        lock_guard<mutex> lock(mutex_);
        auto it = done_.find(key);
        if (it == done_.end()) return false;
        value = it->second;
        return true;
    }
    void put(const string& key, const string& value) {
        lock_guard<mutex> lock(mutex_);
        done_[key] = value;
        out_ << key << '\t' << value << '\n';
        out_.flush();
    }
    void finish() {
        out_.close();
        remove(path_.c_str());
    }

private:
    string path_;
    map<string, string> done_;
    ofstream out_;
    mutex mutex_;
};

static bool integral_costs(const Instance& inst) {
    for (const auto& row : inst.cost)
        for (double c : row)
            if (c != floor(c)) return false;
    return true;
}

//  E7 - Relaxations, relaxation-based heuristics and exact methods
// -----------------------------------------------------------------------------

static void exp_e7(int threads) {
    cout << "== E7: relaxations, relaxation-based heuristics and exact methods ==\n";
    vector<InstanceInfo> list = instances();
    vector<string> rows(list.size());
    Checkpoint checkpoint("e7_exact");
    parallel_for(list.size(), threads, [&](int k) {
        const InstanceInfo& I = list[k];
        if (checkpoint.get(I.name, rows[k])) { rows[k] += "\n"; return; }
        Instance inst(I.path);
        // the LNS of E5 with seed 1: the best method of the original project
        Solution lns = metaheuristics::lns(inst, 1000000000, lns_destroy(I.n), 1, time_budget(I.n));

        // linear relaxation and its rounding (+ VND)
        mip::Rounding rounding = mip::lp_rounding(inst, EXACT_TIME_LIMIT);
        Solution rounded = rounding.solution;
        double rounding_cost = evaluate(rounded, inst);
        metaheuristics::vnd(rounded, inst);
        check(feasible(rounded, inst), I.name + ": LP rounding feasible");
        check(rounding.split <= (int)inst.warehouses.size(), I.name + ": at most m split sellers");

        // Lagrangian relaxation with the Lagrangian heuristic (+ VND)
        lagrangian::Result lr;
        double lr_seconds = timed([&] {
            Solution constructive = metaheuristics::best_constructive(inst);
            lr = lagrangian::subgradient(inst, constructive.total_cost, 1000000, 60, 50, nullptr, 100, 10);
        });
        Solution repaired = lr.solution;
        double repaired_cost = evaluate(repaired, inst);
        metaheuristics::vnd(repaired, inst);
        check(lr.has_solution && feasible(repaired, inst), I.name + ": Lagrangian heuristic feasible");

        // the exact methods start from the best of the three solutions
        Solution start = lns;
        if (evaluate(rounded, inst) < evaluate(start, inst)) start = rounded;
        if (evaluate(repaired, inst) < evaluate(start, inst)) start = repaired;
        start.total_cost = evaluate(start, inst);
        mip::Result r = mip::solve(inst, EXACT_TIME_LIMIT, &start);
        fixing::Reduction reduction;
        mip::Result rf = mip::solve_with_fixing(inst, EXACT_TIME_LIMIT, start, &reduction);
        branch_and_price::Result b = branch_and_price::solve_with_fixing(inst, EXACT_TIME_LIMIT, start);
        check(!r.has_solution || feasible(r.solution, inst), I.name + ": compact model solution feasible");
        check(feasible(rf.solution, inst) && feasible(b.solution, inst), I.name + ": solutions with fixing feasible");

        double upper = min({start.total_cost, r.primal, rf.primal, b.primal});
        double lower = max({rounding.lp_bound, lr.bound, r.dual, rf.dual, b.dual});
        if (integral_costs(inst)) lower = ceil(lower - 1e-6);
        check(lower <= upper + 1e-6, I.name + ": lower bound <= upper bound");
        double gap = upper > 0 ? max(0.0, (upper - lower) / upper * 100.0) : 0.0;

        ostringstream row;
        row << fixed << setprecision(2)
            << I.name << "," << I.group << "," << I.n << "," << inst.warehouses.size() << ","
            << evaluate(lns, inst) << ","
            << rounding.lp_bound << "," << rounding.seconds << "," << rounding.split << ","
            << rounding_cost << "," << evaluate(rounded, inst) << ","
            << lr.bound << "," << lr.iterations << "," << lr_seconds << ","
            << repaired_cost << "," << evaluate(repaired, inst) << ","
            << start.total_cost << ","
            << r.primal << "," << r.dual << "," << r.optimal << "," << r.seconds << "," << r.nodes << ","
            << 100.0 * reduction.fixed_to_zero / max(1LL, reduction.pairs) << "," << reduction.fixed_to_one << ","
            << reduction.seconds << ","
            << rf.primal << "," << rf.dual << "," << rf.optimal << "," << rf.seconds << ","
            << b.primal << "," << b.dual << "," << b.root_bound << "," << b.optimal << ","
            << b.seconds << "," << b.nodes << "," << b.columns << ","
            << upper << "," << lower << "," << gap << "\n";
        rows[k] = row.str();
        checkpoint.put(I.name, rows[k].substr(0, rows[k].size() - 1));
        lock_guard<mutex> lock(g_print);
        cout << "  " << I.name << " lp=" << rounding.lp_bound << " lagrangian=" << lr.bound
             << " start=" << start.total_cost
             << " mip=" << r.primal << "/" << r.dual << (r.optimal ? " (optimal)" : "")
             << " mip+fixing=" << rf.primal << "/" << rf.dual << (rf.optimal ? " (optimal)" : "")
             << " bnp+fixing=" << b.primal << "/" << b.dual << (b.optimal ? " (optimal)" : "") << endl;
    });
    ofstream csv(output("e7_exact.csv"));
    csv << "instance,group,n,m,lns_cost,"
        << "lp_bound,lp_time_s,lp_split,lp_rounding_cost,lp_rounding_vnd_cost,"
        << "lagrangian_bound,lagrangian_iterations,lagrangian_time_s,"
        << "lagrangian_heuristic_cost,lagrangian_heuristic_vnd_cost,start_cost,"
        << "mip_best,mip_bound,mip_optimal,mip_time_s,mip_nodes,"
        << "fixed_pairs_pct,fixed_sellers,fixing_time_s,"
        << "mipfix_best,mipfix_bound,mipfix_optimal,mipfix_time_s,"
        << "bnp_best,bnp_bound,bnp_root_bound,bnp_optimal,bnp_time_s,bnp_nodes,bnp_columns,"
        << "best_upper,best_lower,gap_pct\n";
    for (const string& row : rows) csv << row;
    checkpoint.finish();
    cout << "  -> " << output("e7_exact.csv") << "\n";
}

// -----------------------------------------------------------------------------
//  E8 - Tuning of the matheuristic
// -----------------------------------------------------------------------------

static const char* start_name(matheuristic::Start s) {
    switch (s) {
        case matheuristic::Start::CONSTRUCTIVE: return "constructive";
        case matheuristic::Start::LP_ROUNDING: return "lp_rounding";
        default: return "lagrangian";
    }
}

static const char* destroy_name(matheuristic::Destroy d) {
    switch (d) {
        case matheuristic::Destroy::RANDOM: return "random";
        case matheuristic::Destroy::WAREHOUSES: return "warehouses";
        default: return "mixed";
    }
}

static void exp_e8(int threads) {
    cout << "== E8: tuning of the matheuristic (start, destruction operator and size) ==\n";
    vector<InstanceInfo> subset = {
        {"instances/gap/gap_b/b10200", "b10200", 'b', 200},
        {"instances/gap/gap_e/e20200", "e20200", 'e', 200},
        {"instances/gap/gap_e/e15900", "e15900", 'e', 900},
        {"instances/gap/gap_e/e801600", "e801600", 'e', 1600},
        {"instances/real/real_instance", "real", 'r', 1100},
    };
    vector<matheuristic::Start> starts = {matheuristic::Start::CONSTRUCTIVE, matheuristic::Start::LP_ROUNDING,
                                          matheuristic::Start::LAGRANGIAN};
    vector<matheuristic::Destroy> operators = {matheuristic::Destroy::RANDOM, matheuristic::Destroy::WAREHOUSES,
                                               matheuristic::Destroy::MIXED};
    vector<int> destroys = {50, 100, 200};
    struct Job { int instance; int start; int op; int destroy; unsigned seed; };
    vector<Job> jobs;
    for (int k = 0; k < (int)subset.size(); k++)
        for (int a = 0; a < (int)starts.size(); a++)
            for (int o = 0; o < (int)operators.size(); o++)
                for (int d : destroys)
                    for (unsigned s = 1; s <= SEEDS; s++) jobs.push_back({k, a, o, d, s});
    vector<double> costs(jobs.size());
    Checkpoint checkpoint("e8_tuning");
    parallel_for(jobs.size(), threads, [&](int k) {
        const Job& job = jobs[k];
        const InstanceInfo& I = subset[job.instance];
        string key = I.name + "|" + to_string(job.start) + "|" + to_string(job.op) + "|"
                   + to_string(job.destroy) + "|" + to_string(job.seed);
        string saved;
        if (checkpoint.get(key, saved)) { costs[k] = stod(saved); return; }
        Instance inst(I.path);
        Solution sol = matheuristic::mip_lns(inst, 1000000000, job.destroy, job.seed, time_budget(I.n), 5.0,
                                             operators[job.op], starts[job.start]);
        check(feasible(sol, inst), I.name + ": matheuristic solution feasible");
        costs[k] = evaluate(sol, inst);
        ostringstream value;
        value << setprecision(17) << costs[k];
        checkpoint.put(key, value.str());
    });
    ofstream csv(output("e8_tuning.csv"));
    csv << "instance,group,start,operator,destroy,seconds,seeds,best_cost,worst_cost,mean_cost,std_dev\n";
    csv << fixed << setprecision(2);
    for (int k = 0; k < (int)subset.size(); k++) {
        const InstanceInfo& I = subset[k];
        for (int a = 0; a < (int)starts.size(); a++) {
            for (int o = 0; o < (int)operators.size(); o++) {
                for (int d : destroys) {
                    vector<double> v;
                    for (int t = 0; t < (int)jobs.size(); t++) {
                        const Job& job = jobs[t];
                        if (job.instance == k && job.start == a && job.op == o && job.destroy == d) v.push_back(costs[t]);
                    }
                    Stats st = summarize(v);
                    csv << I.name << "," << I.group << "," << start_name(starts[a]) << ","
                        << destroy_name(operators[o]) << "," << d << "," << time_budget(I.n) << "," << SEEDS << ","
                        << st.best << "," << st.worst << "," << st.mean << "," << st.std_dev << "\n";
                }
            }
        }
        cout << "  " << I.name << " done\n";
    }
    checkpoint.finish();
    cout << "  -> " << output("e8_tuning.csv") << "\n";
}

// -----------------------------------------------------------------------------
//  E9 - LNS against the matheuristic
// -----------------------------------------------------------------------------

// The three methods of E9, with the same time budget: the LNS of the original
// project, the same LNS started from the Lagrangian heuristic (which separates the
// effect of the start from that of the repair) and the matheuristic.
enum class Method { LNS, LNS_LAGRANGIAN, MIP_LNS };

static Solution run_method(Method method, const Instance& inst, int n, unsigned seed) {
    double seconds = time_budget(n);
    if (method == Method::LNS) return metaheuristics::lns(inst, 1000000000, lns_destroy(n), seed, seconds);
    if (method == Method::MIP_LNS)
        return matheuristic::mip_lns(inst, 1000000000, mip_lns_destroy(n), seed, seconds, 5.0,
                                     MIP_LNS_OPERATOR, MIP_LNS_START);
    auto t0 = chrono::high_resolution_clock::now();
    Solution start = lagrangian::heuristic_solution(inst, 0.6 * seconds, seconds);
    double spent = chrono::duration_cast<chrono::milliseconds>(
        chrono::high_resolution_clock::now() - t0).count() / 1000.0;
    return metaheuristics::lns(inst, 1000000000, lns_destroy(n), seed, max(1e-3, seconds - spent), &start);
}

static void exp_e9(int threads) {
    cout << "== E9: LNS against the matheuristic ==\n";
    vector<InstanceInfo> list = instances();
    vector<Method> methods = {Method::LNS, Method::LNS_LAGRANGIAN, Method::MIP_LNS};
    struct Job { int instance; int method; unsigned seed; };
    vector<Job> jobs;
    for (int k = 0; k < (int)list.size(); k++)
        for (int q = 0; q < (int)methods.size(); q++)
            for (unsigned s = 1; s <= SEEDS; s++) jobs.push_back({k, q, s});
    vector<double> costs(jobs.size()), times(jobs.size());
    Checkpoint checkpoint("e9_matheuristic");
    parallel_for(jobs.size(), threads, [&](int k) {
        const Job& job = jobs[k];
        const InstanceInfo& I = list[job.instance];
        string key = I.name + "|" + to_string(job.method) + "|" + to_string(job.seed);
        string saved;
        if (checkpoint.get(key, saved)) {
            istringstream values(saved);
            values >> costs[k] >> times[k];
            return;
        }
        Instance inst(I.path);
        Solution sol;
        times[k] = timed([&] { sol = run_method(methods[job.method], inst, I.n, job.seed); });
        check(feasible(sol, inst), I.name + ": solution feasible");
        costs[k] = evaluate(sol, inst);
        ostringstream value;
        value << setprecision(17) << costs[k] << " " << times[k];
        checkpoint.put(key, value.str());
    });
    ofstream csv(output("e9_matheuristic.csv"));
    csv << "instance,group,n,seconds";
    for (string prefix : {"lns", "lns_lagrangian", "mip_lns"})
        csv << "," << prefix << "_best," << prefix << "_worst," << prefix << "_mean,"
            << prefix << "_std," << prefix << "_mean_time_s";
    csv << "\n" << fixed << setprecision(2);
    for (int k = 0; k < (int)list.size(); k++) {
        const InstanceInfo& I = list[k];
        csv << I.name << "," << I.group << "," << I.n << "," << time_budget(I.n);
        for (int q = 0; q < (int)methods.size(); q++) {
            vector<double> v, t;
            for (int j = 0; j < (int)jobs.size(); j++) {
                if (jobs[j].instance == k && jobs[j].method == q) {
                    v.push_back(costs[j]);
                    t.push_back(times[j]);
                }
            }
            Stats st = summarize(v);
            csv << "," << st.best << "," << st.worst << "," << st.mean << "," << st.std_dev << ","
                << accumulate(t.begin(), t.end(), 0.0) / t.size();
        }
        csv << "\n";
    }
    checkpoint.finish();
    cout << "  -> " << output("e9_matheuristic.csv") << "\n";
}

// -----------------------------------------------------------------------------
//  E11 - Rows against columns: cover inequalities, exact knapsack separation and
//  the Lagrangian bound
// -----------------------------------------------------------------------------

static vector<map<string, string>> read_csv(const string& file);

static void exp_e11(int threads) {
    cout << "== E11: cutting planes against the bound of the columns ==\n";
    map<string, map<string, string>> e7;
    for (const auto& row : read_csv(output("e7_exact.csv"))) e7[row.at("instance")] = row;
    vector<InstanceInfo> list = instances();
    vector<string> rows(list.size());
    Checkpoint checkpoint("e11_cuts");
    parallel_for(list.size(), threads, [&](int k) {
        const InstanceInfo& I = list[k];
        if (checkpoint.get(I.name, rows[k])) { rows[k] += "\n"; return; }
        Instance inst(I.path);
        mip::CutResult covers = mip::cover_cuts(inst, EXACT_TIME_LIMIT);
        mip::CutResult exact = mip::exact_knapsack_cuts(inst, EXACT_TIME_LIMIT);
        mip::Result root = mip::root_node(inst, EXACT_TIME_LIMIT);
        const auto& row7 = e7.at(I.name);
        double lp = stod(row7.at("lp_bound"));
        double lagrangian = stod(row7.at("lagrangian_bound"));
        double upper = stod(row7.at("best_upper"));
        // The bound of the Dantzig-Wolfe master (the Lagrangian dual): the exact
        // separation reaches it when it converges, and every Lagrangian bound is
        // below it, so the larger of both is the reference.
        double master = max(lagrangian, exact.bound);
        check(covers.bound >= lp - 1e-6 && covers.bound <= upper + 1e-6, I.name + ": LP <= covers <= upper bound");
        check(exact.bound >= lp - 1e-6 && exact.bound <= upper + 1e-6, I.name + ": LP <= exact cuts <= upper bound");
        check(root.dual <= upper + 1e-6, I.name + ": root bound of SCIP <= upper bound");
        auto closed = [&](double bound) {
            return master - lp > 1e-9 ? (bound - lp) / (master - lp) * 100.0 : 100.0;
        };
        ostringstream out;
        out << fixed << setprecision(2)
            << I.name << "," << I.group << "," << I.n << "," << inst.warehouses.size() << ","
            << lp << "," << covers.bound << "," << covers.cuts << "," << covers.rounds << "," << covers.seconds << ","
            << exact.bound << "," << exact.cuts << "," << exact.rounds << "," << exact.seconds << ","
            << root.dual << "," << root.seconds << "," << lagrangian << "," << master << "," << upper << ","
            << closed(covers.bound) << "," << closed(exact.bound) << "," << closed(root.dual) << ","
            << closed(lagrangian) << "\n";
        rows[k] = out.str();
        checkpoint.put(I.name, rows[k].substr(0, rows[k].size() - 1));
        lock_guard<mutex> lock(g_print);
        cout << "  " << I.name << " lp=" << lp << " covers=" << covers.bound << " exact=" << exact.bound
             << " (" << exact.cuts << " cuts, " << exact.seconds << " s) scip_root=" << root.dual
             << " lagrangian=" << lagrangian << endl;
    });
    ofstream csv(output("e11_cuts.csv"));
    csv << "instance,group,n,m,lp_bound,cover_bound,cover_cuts,cover_rounds,cover_time_s,"
        << "exact_bound,exact_cuts,exact_rounds,exact_time_s,"
        << "scip_root_bound,scip_root_time_s,lagrangian_bound,master_bound,best_upper,"
        << "closed_covers_pct,closed_exact_pct,closed_scip_root_pct,closed_lagrangian_pct\n";
    for (const string& row : rows) csv << row;
    checkpoint.finish();
    cout << "  -> " << output("e11_cuts.csv") << "\n";
}

// -----------------------------------------------------------------------------
//  E13 - What each technique of the branch-and-price contributes
// -----------------------------------------------------------------------------

static void exp_e13(int threads) {
    cout << "== E13: ablation of the branch-and-price ==\n";
    // instances that the branch-and-price closes within the limit, so that the
    // variants can be compared by their times (on the harder ones every variant
    // reaches the limit)
    vector<InstanceInfo> subset;
    for (const InstanceInfo& I : instances()) {
        for (string name : {"b05100", "b10200", "c05100", "c10200", "e05100", "e10100", "e20100", "e20200"})
            if (I.name == name) subset.push_back(I);
    }
    vector<string> variants = {"all", "no_early_termination", "no_extra_columns", "no_column_aging",
                               "no_automatic_smoothing", "no_strong_branching", "no_restricted_master",
                               "none"};
    struct Job { int instance; int variant; };
    vector<Job> jobs;
    for (int k = 0; k < (int)subset.size(); k++)
        for (int v = 0; v < (int)variants.size(); v++) jobs.push_back({k, v});
    vector<string> rows(jobs.size());
    Checkpoint checkpoint("e13_ablation");
    parallel_for(jobs.size(), threads, [&](int k) {
        const InstanceInfo& I = subset[jobs[k].instance];
        const string& variant = variants[jobs[k].variant];
        string key = I.name + "|" + variant;
        if (checkpoint.get(key, rows[k])) { rows[k] += "\n"; return; }
        Instance inst(I.path);
        branch_and_price::Options o;
        bool none = variant == "none";
        o.early_termination = !(none || variant == "no_early_termination");
        o.extra_columns = !(none || variant == "no_extra_columns");
        o.column_aging = !(none || variant == "no_column_aging");
        o.automatic_smoothing = !(none || variant == "no_automatic_smoothing");
        o.strong_branching = !(none || variant == "no_strong_branching");
        o.restricted_master_heuristic = !(none || variant == "no_restricted_master");
        // a common start: the best constructive solution + VND (no fixing, so that
        // the branch-and-price itself is measured)
        Solution start = metaheuristics::initial_solution(inst);
        branch_and_price::Result r = branch_and_price::solve(inst, EXACT_TIME_LIMIT, &start, o);
        check(!r.has_solution || feasible(r.solution, inst), I.name + ": branch-and-price solution feasible");
        ostringstream out;
        out << fixed << setprecision(2) << I.name << "," << I.group << "," << variant << ","
            << r.primal << "," << r.dual << "," << r.root_bound << "," << r.optimal << "," << r.seconds << ","
            << r.nodes << "," << r.columns << "," << r.lp_iterations << "," << r.early_stops << ","
            << r.mispricings << "," << r.heuristic_improvements << "\n";
        rows[k] = out.str();
        checkpoint.put(key, rows[k].substr(0, rows[k].size() - 1));
        lock_guard<mutex> lock(g_print);
        cout << "  " << I.name << " " << variant << ": " << r.primal << "/" << r.dual
             << (r.optimal ? " (optimal)" : "") << " in " << r.seconds << " s, " << r.nodes << " nodes" << endl;
    });
    ofstream csv(output("e13_ablation.csv"));
    csv << "instance,group,variant,best,bound,root_bound,optimal,time_s,nodes,columns,lp_iterations,"
        << "early_stops,mispricings,heuristic_improvements\n";
    for (const string& row : rows) csv << row;
    checkpoint.finish();
    cout << "  -> " << output("e13_ablation.csv") << "\n";
}

// -----------------------------------------------------------------------------
//  E14 - Solver of the master LP: simplex against interior point (HiGHS)
// -----------------------------------------------------------------------------

static void exp_e14(int threads) {
    cout << "== E14: master of the root: simplex, interior point method and bundle method ==\n";
    // the LP masters on 8 instances (they rarely converge on the large ones), the
    // bundle method on all of them
    vector<InstanceInfo> subset = instances();
    auto with_lp = [](const string& name) {
        for (string s : {"b05200", "c10200", "d10200", "e05100", "e10200", "e20400", "e15900", "real"})
            if (s == name) return true;
        return false;
    };
    const double LIMIT = 300;
    const char* names[] = {"simplex", "interior_point", "bundle"};
    const column_generation::Solver solvers[] = {column_generation::Solver::SIMPLEX,
                                                 column_generation::Solver::INTERIOR_POINT,
                                                 column_generation::Solver::BUNDLE};
    struct Job { int instance; int solver; };
    vector<Job> jobs;
    for (int k = 0; k < (int)subset.size(); k++)
        for (int v = 0; v < 3; v++)
            if (v == 2 || with_lp(subset[k].name)) jobs.push_back({k, v});
    vector<string> rows(jobs.size());
    Checkpoint checkpoint("e14_master");
    parallel_for(jobs.size(), threads, [&](int k) {
        const InstanceInfo& I = subset[jobs[k].instance];
        string solver = names[jobs[k].solver];
        string key = I.name + "|" + solver;
        if (checkpoint.get(key, rows[k])) { rows[k] += "\n"; return; }
        Instance inst(I.path);
        // the same initial columns for all: the knapsack solutions of the
        // subgradient method, whose multipliers start the bundle method
        Solution constructive = metaheuristics::best_constructive(inst);
        vector<pair<int, vector<int>>> columns;
        lagrangian::Result lr = lagrangian::subgradient(inst, constructive.total_cost, 5000, 60, 50, &columns, 100, 10);
        column_generation::Result r = column_generation::root(inst, LIMIT, solvers[jobs[k].solver], columns,
                                                              &lr.multipliers);
        ostringstream out;
        out << fixed << setprecision(3) << I.name << "," << I.group << "," << solver << "," << lr.bound << ","
            << r.bound << "," << r.lp_value << "," << r.converged << "," << r.rounds << "," << r.columns.size() << ","
            << r.seconds << "," << r.lp_seconds << "," << (r.rounds > 0 ? r.lp_seconds / r.rounds : 0.0) << ","
            << r.crossovers << "\n";
        rows[k] = out.str();
        checkpoint.put(key, rows[k].substr(0, rows[k].size() - 1));
        lock_guard<mutex> lock(g_print);
        cout << "  " << I.name << " " << solver << ": bound " << r.bound << ", LP " << r.lp_value
             << (r.converged ? " (converged)" : "") << ", " << r.rounds << " rounds in " << r.seconds << " s" << endl;
    });
    ofstream csv(output("e14_master.csv"));
    csv << "instance,group,solver,lagrangian_bound,bound,lp_value,converged,rounds,columns,time_s,lp_time_s,"
        << "lp_time_per_round_s,crossovers\n";
    for (const string& row : rows) csv << row;
    checkpoint.finish();
    cout << "  -> " << output("e14_master.csv") << "\n";
}

// -----------------------------------------------------------------------------
//  E15 - Sensitivity of the real instance: value of the capacity of each
//  warehouse and robustness to closures and to demand growth
// -----------------------------------------------------------------------------

static Instance with_capacity(const Instance& base, int warehouse, int capacity) {
    Instance inst = base;
    inst.warehouses[warehouse].capacity = capacity;
    return inst;
}

static Instance with_demand_factor(const Instance& base, double factor) {
    Instance inst = base;
    for (Seller& s : inst.sellers)
        for (int& d : s.demand) d = (int)ceil(d * factor - 1e-9);
    return inst;
}

static void exp_e15(int threads) {
    cout << "== E15: sensitivity of the real instance ==\n";
    Instance base("instances/real/real_instance");
    int m = base.warehouses.size();
    const double LIMIT = 300;
    // the optimum of the real instance, start of every re-solve
    Solution start = lagrangian::heuristic_solution(base, 60, 0);
    mip::Result optimum = mip::solve_with_fixing(base, LIMIT, start);
    check(optimum.optimal, "real: optimum proven");
    mip::CapacityDuals duals = mip::capacity_duals(base, LIMIT);
    vector<int> load(m, 0);
    for (int j = 0; j < (int)base.sellers.size(); j++) {
        int i = optimum.solution.assigned_warehouse[j];
        if (i >= 0) load[i] += base.demand(j, i);
    }
    // warehouses studied: the 15 largest shadow prices (capacity worth adding) and
    // the 15 most loaded ones (closures)
    vector<int> by_price(m), by_load(m);
    for (int i = 0; i < m; i++) by_price[i] = by_load[i] = i;
    sort(by_price.begin(), by_price.end(), [&](int a, int b) { return duals.shadow_price[a] > duals.shadow_price[b]; });
    sort(by_load.begin(), by_load.end(), [&](int a, int b) { return load[a] > load[b]; });
    const int EXTRA = 10;   // about the demand of one seller
    struct Job { int warehouse; string scenario; double factor; };
    vector<Job> jobs;
    for (int t = 0; t < 15; t++) jobs.push_back({by_price[t], "capacity_plus_10", 1.0});
    for (int t = 0; t < 15; t++) jobs.push_back({by_load[t], "closure", 1.0});
    for (double f : {1.05, 1.10, 1.20}) jobs.push_back({-1, "demand", f});
    vector<string> rows(jobs.size());
    Checkpoint checkpoint("e15_sensitivity");
    parallel_for(jobs.size(), threads, [&](int k) {
        const Job& job = jobs[k];
        ostringstream key_stream;
        key_stream << job.scenario << "|" << job.warehouse << "|" << job.factor;
        string key = key_stream.str();
        if (checkpoint.get(key, rows[k])) { rows[k] += "\n"; return; }
        Instance inst = base;
        if (job.scenario == "capacity_plus_10")
            inst = with_capacity(base, job.warehouse, base.warehouses[job.warehouse].capacity + EXTRA);
        else if (job.scenario == "closure")
            inst = with_capacity(base, job.warehouse, 0);
        else
            inst = with_demand_factor(base, job.factor);
        // start: the optimal assignment, repaired for the new capacities
        Solution s = optimum.solution;
        vector<int> capacity;
        for (const Warehouse& w : inst.warehouses) capacity.push_back(w.capacity);
        for (int j = 0; j < (int)inst.sellers.size(); j++) {
            int i = s.assigned_warehouse[j];
            if (i < 0) continue;
            if (capacity[i] >= inst.demand(j, i)) capacity[i] -= inst.demand(j, i);
            else s.remove(i, j);
        }
        constructive::complete(inst, s);
        metaheuristics::vnd(s, inst);
        s.total_cost = evaluate(s, inst);
        mip::Result r = mip::solve_with_fixing(inst, LIMIT, s);
        double price = job.warehouse >= 0 ? duals.shadow_price[job.warehouse] : 0.0;
        ostringstream out;
        out << fixed << setprecision(3) << job.scenario << "," << job.warehouse << "," << job.factor << ","
            << (job.warehouse >= 0 ? base.warehouses[job.warehouse].capacity : 0) << ","
            << (job.warehouse >= 0 ? load[job.warehouse] : 0) << "," << price << ","
            << (job.scenario == "capacity_plus_10" ? -EXTRA * price : 0.0) << ","
            << optimum.primal << "," << r.primal << "," << r.dual << "," << r.optimal << ","
            << r.primal - optimum.primal << "," << unassigned(r.solution) << "," << r.seconds << "\n";
        rows[k] = out.str();
        checkpoint.put(key, rows[k].substr(0, rows[k].size() - 1));
        lock_guard<mutex> lock(g_print);
        cout << "  " << job.scenario << " " << job.warehouse << " " << job.factor << ": " << r.primal
             << " (change " << r.primal - optimum.primal << ")" << (r.optimal ? " optimal" : "") << endl;
    });
    ofstream csv(output("e15_sensitivity.csv"));
    csv << "scenario,warehouse,demand_factor,capacity,load,lp_shadow_price,lp_estimated_change,"
        << "base_cost,cost,bound,optimal,change,unassigned,time_s\n";
    for (const string& row : rows) csv << row;
    checkpoint.finish();
    // shadow price of every warehouse, for the figure
    ofstream prices(output("e15_shadow_prices.csv"));
    prices << "warehouse,capacity,load,lp_shadow_price\n" << fixed << setprecision(4);
    for (int i = 0; i < m; i++)
        prices << i << "," << base.warehouses[i].capacity << "," << load[i] << "," << duals.shadow_price[i] << "\n";
    cout << "  -> " << output("e15_sensitivity.csv") << ", " << output("e15_shadow_prices.csv") << "\n";
}

// -----------------------------------------------------------------------------
//  E16 - Better start and re-fixing
// -----------------------------------------------------------------------------

// time limit of the exact part in E16 and time of the MIP-LNS start (a quick
// trial run, "./build/gap_exact_experiments e16-smoke", uses 10 and 5 seconds on two instances)
static double E16_TIME_LIMIT = 300;
static double E16_MIP_LNS_SECONDS = 60;

// The start of E7: the best of the LNS, the LP rounding + VND and the Lagrangian
// heuristic + VND.
static Solution e7_start(const Instance& inst, int n) {
    Solution best = metaheuristics::lns(inst, 1000000000, lns_destroy(n), 1, time_budget(n));
    mip::Rounding rounding = mip::lp_rounding(inst, EXACT_TIME_LIMIT);
    Solution rounded = rounding.solution;
    metaheuristics::vnd(rounded, inst);
    Solution constructive = metaheuristics::best_constructive(inst);
    lagrangian::Result lr = lagrangian::subgradient(inst, constructive.total_cost, 1000000, 60, 50, nullptr, 100, 10);
    if (evaluate(rounded, inst) < evaluate(best, inst)) best = rounded;
    if (lr.has_solution) {
        Solution repaired = lr.solution;
        metaheuristics::vnd(repaired, inst);
        if (evaluate(repaired, inst) < evaluate(best, inst)) best = repaired;
    }
    best.total_cost = evaluate(best, inst);
    return best;
}

// "cost seconds w_0 w_1 ..." (warehouse of each seller, -1 if unassigned) and back
static string encode_start(const Solution& sol, double seconds) {
    ostringstream out;
    out << fixed << setprecision(2) << sol.total_cost << " " << seconds;
    for (int w : sol.assigned_warehouse) out << " " << w;
    return out.str();
}

static Solution decode_start(const Instance& inst, const string& text, double& seconds) {
    istringstream in(text);
    double cost;
    in >> cost >> seconds;
    Solution sol;
    sol.sellers_per_warehouse.assign(inst.warehouses.size(), {});
    sol.assigned_warehouse.assign(inst.sellers.size(), -1);
    for (int j = 0; j < (int)inst.sellers.size(); j++) {
        int w;
        in >> w;
        if (w >= 0) sol.assign(w, j);
    }
    sol.total_cost = evaluate(sol, inst);
    return sol;
}

// The two ideas against the single fixing of E7, on the instances that it does
// not close within 100 s: a better upper bound for the fixing (the MIP-LNS, the
// best heuristic of E9) and the re-fixing during the search, for the compact
// model and for the branch-and-price. The starts are computed once per instance
// and shared by its variants; their time is reported apart (as in E7).
static void exp_e16(int threads, bool smoke = false) {
    cout << "== E16: better start and re-fixing ==\n";
    if (smoke) {
        E16_TIME_LIMIT = 10;
        E16_MIP_LNS_SECONDS = 5;
    }
    map<string, map<string, string>> e7;
    for (const auto& row : read_csv(output("e7_exact.csv"))) e7[row.at("instance")] = row;
    vector<InstanceInfo> subset;
    for (const InstanceInfo& I : instances()) {
        const auto& row = e7.at(I.name);
        if (stoi(row.at("mipfix_optimal")) == 0 || stod(row.at("mipfix_time_s")) > 100) subset.push_back(I);
    }
    if (smoke) subset.resize(2);
    const vector<string> variants = {"fix", "refix", "lns_fix", "lns_refix", "lns_bnp_fix", "lns_bnp_refix"};
    string name = smoke ? "e16_smoke" : "e16_refixing";
    Checkpoint checkpoint(name);

    // starts: that of E7 and the MIP-LNS (Lagrangian start, warehouse destroy)
    vector<Solution> start_e7(subset.size()), start_lns(subset.size());
    vector<double> time_e7(subset.size()), time_lns(subset.size());
    parallel_for(subset.size(), threads, [&](int k) {
        const InstanceInfo& I = subset[k];
        bool needed = false;
        string value;
        for (const string& v : variants) needed = needed || !checkpoint.get(I.name + "|" + v, value);
        if (!needed) return;
        Instance inst(I.path);
        if (checkpoint.get("start|" + I.name + "|e7", value)) {
            start_e7[k] = decode_start(inst, value, time_e7[k]);
        } else {
            time_e7[k] = timed([&] { start_e7[k] = e7_start(inst, I.n); });
            checkpoint.put("start|" + I.name + "|e7", encode_start(start_e7[k], time_e7[k]));
        }
        if (checkpoint.get("start|" + I.name + "|lns", value)) {
            start_lns[k] = decode_start(inst, value, time_lns[k]);
        } else {
            time_lns[k] = timed([&] {
                start_lns[k] = matheuristic::mip_lns(inst, 1000000000, mip_lns_destroy(I.n), 1, E16_MIP_LNS_SECONDS,
                                                     5.0, MIP_LNS_OPERATOR, MIP_LNS_START);
            });
            start_lns[k].total_cost = evaluate(start_lns[k], inst);
            checkpoint.put("start|" + I.name + "|lns", encode_start(start_lns[k], time_lns[k]));
        }
        lock_guard<mutex> lock(g_print);
        cout << "  " << I.name << " starts: E7 " << start_e7[k].total_cost << " (" << time_e7[k] << " s), MIP-LNS "
             << start_lns[k].total_cost << " (" << time_lns[k] << " s)" << endl;
    });

    struct Job { int instance; int variant; };
    vector<Job> jobs;
    for (int k = 0; k < (int)subset.size(); k++)
        for (int v = 0; v < (int)variants.size(); v++) jobs.push_back({k, v});
    vector<string> rows(jobs.size());
    parallel_for(jobs.size(), threads, [&](int t) {
        const InstanceInfo& I = subset[jobs[t].instance];
        const string& variant = variants[jobs[t].variant];
        string key = I.name + "|" + variant;
        if (checkpoint.get(key, rows[t])) { rows[t] += "\n"; return; }
        Instance inst(I.path);
        int k = jobs[t].instance;
        bool lns = variant.rfind("lns", 0) == 0;
        const Solution& start = lns ? start_lns[k] : start_e7[k];
        double start_time = lns ? time_lns[k] : time_e7[k];
        double best = 1e300, bound = -1e300, seconds = 0, first_pct = 0, final_pct = 0, fixing_time = 0;
        bool optimal = false;
        long long nodes = 0;
        int fixed_sellers = 0, incumbents = 0, lagrangian_solutions = 0;
        Solution solution;
        long long pairs = 1;
        if (variant == "fix" || variant == "lns_fix") {
            fixing::Reduction red;
            mip::Result r = mip::solve_with_fixing(inst, E16_TIME_LIMIT, start, &red);
            pairs = max(1LL, red.pairs);
            first_pct = final_pct = 100.0 * red.fixed_to_zero / pairs;
            fixed_sellers = red.fixed_to_one;
            fixing_time = red.seconds;
            best = r.primal; bound = r.dual; optimal = r.optimal; seconds = r.seconds; nodes = r.nodes;
            solution = r.solution;
        } else if (variant == "refix" || variant == "lns_refix") {
            mip::Refixing st;
            mip::Result r = mip::solve_with_refixing(inst, E16_TIME_LIMIT, start, &st);
            pairs = max(1LL, st.pairs);
            first_pct = st.first_fixed_pct;
            final_pct = 100.0 * st.fixed_to_zero / pairs;
            fixed_sellers = st.fixed_to_one;
            incumbents = st.incumbents;
            lagrangian_solutions = st.lagrangian_solutions;
            fixing_time = st.seconds;
            best = r.primal; bound = r.dual; optimal = r.optimal; seconds = r.seconds; nodes = r.nodes;
            solution = r.solution;
        } else if (variant == "lns_bnp_fix") {
            fixing::Reduction red;
            branch_and_price::Result r = branch_and_price::solve_with_fixing(inst, E16_TIME_LIMIT, start,
                                                                            branch_and_price::Options(), &red);
            pairs = max(1LL, red.pairs);
            first_pct = final_pct = 100.0 * red.fixed_to_zero / pairs;
            fixed_sellers = red.fixed_to_one;
            fixing_time = red.seconds;
            best = r.primal; bound = r.dual; optimal = r.optimal; seconds = r.seconds; nodes = r.nodes;
            solution = r.solution;
        } else {
            branch_and_price::Options o;
            o.refixing = true;
            branch_and_price::Result r = branch_and_price::solve(inst, E16_TIME_LIMIT, &start, o);
            pairs = max(1LL, r.pairs);
            first_pct = r.first_fixed_pct;
            final_pct = 100.0 * r.fixed_to_zero / pairs;
            fixed_sellers = r.fixed_to_one;
            incumbents = r.refixing_incumbents;
            lagrangian_solutions = r.lagrangian_solutions;
            fixing_time = r.fixing_seconds;
            best = r.primal; bound = r.dual; optimal = r.optimal; seconds = r.seconds; nodes = r.nodes;
            solution = r.solution;
        }
        const auto& row7 = e7.at(I.name);
        double upper7 = stod(row7.at("best_upper")), lower7 = stod(row7.at("best_lower"));
        check(feasible(solution, inst) && fabs(evaluate(solution, inst) - best) < 1e-6 && best <= start.total_cost + 1e-6,
              key + ": solution feasible, its cost, not worse than the start");
        check(bound <= min(best, upper7) + 1e-6 && best >= lower7 - 1e-6, key + ": bounds consistent with E7");
        ostringstream out;
        out << fixed << setprecision(2) << I.name << "," << I.group << "," << I.n << "," << inst.warehouses.size()
            << "," << variant << "," << start.total_cost << "," << start_time << "," << best << "," << bound << ","
            << optimal << "," << seconds << "," << nodes << "," << first_pct << "," << final_pct << ","
            << fixed_sellers << "," << incumbents << "," << lagrangian_solutions << "," << fixing_time << "\n";
        rows[t] = out.str();
        checkpoint.put(key, rows[t].substr(0, rows[t].size() - 1));
        lock_guard<mutex> lock(g_print);
        cout << "  " << I.name << " " << variant << ": " << best << "/" << bound << (optimal ? " (optimal)" : "")
             << " in " << seconds << " s, fixed " << first_pct << "% -> " << final_pct << "%" << endl;
    });
    ofstream csv(output(name + ".csv"));
    csv << "instance,group,n,m,variant,start_cost,start_time_s,best,bound,optimal,time_s,nodes,"
        << "first_fixed_pct,final_fixed_pct,fixed_sellers,incumbents,lagrangian_solutions,fixing_time_s\n";
    for (const string& row : rows) csv << row;
    checkpoint.finish();
    cout << "  -> " << output(name + ".csv") << "\n";
}

// -----------------------------------------------------------------------------
//  E12 - Rounding of the LP: simple rounding against Shmoys and Tardos
// -----------------------------------------------------------------------------

// -----------------------------------------------------------------------------
//  E17 - Stronger heuristics for type d and the bundle master, on the instances
//  still open
// -----------------------------------------------------------------------------

static const double E17_HEURISTIC_SECONDS = 120;
static const double E17_TIME_LIMIT = 600;

// Phase 1: four heuristics with the same time (seed 1): the MIP-LNS of E9 and
// E16 (Lagrangian start), the tabu search with ejection chains, the MIP-LNS from
// the rounding of the LP and the portfolio. Phase 2: from the solution of the
// portfolio, the compact model with re-fixing (with the multipliers of the
// subgradient method and refined by the bundle method) and the branch-and-price
// with re-fixing (with its usual root and with the bundle root).
static void exp_e17(int threads) {
    cout << "== E17: stronger heuristics and the bundle master on the open instances ==\n";
    vector<InstanceInfo> subset;
    map<string, map<string, string>> gaps;
    for (const auto& row : read_csv(output("e10_true_gaps.csv"))) gaps[row.at("instance")] = row;
    for (const InstanceInfo& I : instances())
        if (gaps.count(I.name) && gaps.at(I.name).at("proven_optimal") == "0") subset.push_back(I);
    const vector<string> heuristics = {"mip_lns", "tabu", "rounding_mip_lns", "portfolio"};
    const vector<string> exact = {"mip_refix", "mip_refix_bundle", "bnp_refix", "bnp_refix_bundle"};
    Checkpoint checkpoint("e17_open");

    // phase 1
    struct Job { int instance; int method; };
    vector<Job> jobs;
    for (int k = 0; k < (int)subset.size(); k++)
        for (int h = 0; h < (int)heuristics.size(); h++) jobs.push_back({k, h});
    vector<string> rows(jobs.size());
    vector<Solution> portfolio(subset.size());
    vector<double> portfolio_time(subset.size());
    parallel_for(jobs.size(), threads, [&](int t) {
        const InstanceInfo& I = subset[jobs[t].instance];
        const string& method = heuristics[jobs[t].method];
        string key = I.name + "|" + method;
        Instance inst(I.path);
        string value;
        if (checkpoint.get(key, value)) {
            rows[t] = value + "\n";
            if (method == "portfolio" && checkpoint.get("start|" + I.name, value))
                portfolio[jobs[t].instance] = decode_start(inst, value, portfolio_time[jobs[t].instance]);
            return;
        }
        int n = I.n;
        Solution sol;
        double seconds = timed([&] {
            if (method == "mip_lns") {
                sol = matheuristic::mip_lns(inst, 1000000000, mip_lns_destroy(n), 1, E17_HEURISTIC_SECONDS, 5.0,
                                            MIP_LNS_OPERATOR, MIP_LNS_START);
            } else if (method == "tabu") {
                sol = ejection::search(inst, E17_HEURISTIC_SECONDS, 1);
            } else if (method == "rounding_mip_lns") {
                Solution rounded = mip::lp_rounding(inst, 0.25 * E17_HEURISTIC_SECONDS).solution;
                metaheuristics::vnd(rounded, inst, 0.05 * E17_HEURISTIC_SECONDS);
                rounded.total_cost = evaluate(rounded, inst);
                sol = matheuristic::mip_lns(inst, 1000000000, mip_lns_destroy(n), 1, 0.7 * E17_HEURISTIC_SECONDS, 5.0,
                                            MIP_LNS_OPERATOR, MIP_LNS_START, &rounded);
            } else {
                sol = matheuristic::portfolio(inst, E17_HEURISTIC_SECONDS, 1);
            }
        });
        sol.total_cost = evaluate(sol, inst);
        check(feasible(sol, inst), key + ": feasible");
        double lower = stod(gaps.at(I.name).at("lower_bound"));
        ostringstream out;
        out << fixed << setprecision(2) << I.name << "," << I.group << "," << I.n << "," << inst.warehouses.size()
            << ",heuristic," << method << "," << sol.total_cost << "," << lower << ",0," << seconds
            << ",0,0,0,0,0";
        rows[t] = out.str() + "\n";
        if (method == "portfolio") {
            portfolio[jobs[t].instance] = sol;
            portfolio_time[jobs[t].instance] = seconds;
            checkpoint.put("start|" + I.name, encode_start(sol, seconds));
        }
        checkpoint.put(key, out.str());
        lock_guard<mutex> lock(g_print);
        cout << "  " << I.name << " " << method << ": " << sol.total_cost << " (lower bound " << lower << ")" << endl;
    });

    // phase 2
    vector<Job> exact_jobs;
    for (int k = 0; k < (int)subset.size(); k++)
        for (int v = 0; v < (int)exact.size(); v++) exact_jobs.push_back({k, v});
    vector<string> exact_rows(exact_jobs.size());
    parallel_for(exact_jobs.size(), threads, [&](int t) {
        const InstanceInfo& I = subset[exact_jobs[t].instance];
        const string& method = exact[exact_jobs[t].method];
        string key = I.name + "|" + method;
        if (checkpoint.get(key, exact_rows[t])) { exact_rows[t] += "\n"; return; }
        Instance inst(I.path);
        const Solution& start = portfolio[exact_jobs[t].instance];
        bool bundle = method.find("bundle") != string::npos;
        double best, bound, seconds, first, final_pct;
        bool optimal;
        long long nodes;
        Solution sol;
        if (method.rfind("mip", 0) == 0) {
            mip::Refixing st;
            mip::Result r = mip::solve_with_refixing(inst, E17_TIME_LIMIT, start, &st, bundle);
            best = r.primal; bound = r.dual; optimal = r.optimal; seconds = r.seconds; nodes = r.nodes; sol = r.solution;
            first = st.first_fixed_pct;
            final_pct = 100.0 * st.fixed_to_zero / max(1LL, st.pairs);
        } else {
            branch_and_price::Options o;
            o.refixing = true;
            o.bundle_root = bundle;
            branch_and_price::Result r = branch_and_price::solve(inst, E17_TIME_LIMIT, &start, o);
            best = r.primal; bound = r.dual; optimal = r.optimal; seconds = r.seconds; nodes = r.nodes; sol = r.solution;
            first = r.first_fixed_pct;
            final_pct = 100.0 * r.fixed_to_zero / max(1LL, r.pairs);
        }
        double lower = stod(gaps.at(I.name).at("lower_bound")), upper = stod(gaps.at(I.name).at("best_upper"));
        check(feasible(sol, inst) && fabs(evaluate(sol, inst) - best) < 1e-6 && best <= start.total_cost + 1e-6,
              key + ": solution feasible, its cost, not worse than the start");
        check(bound <= min(best, upper) + 1e-6 && best >= lower - 1e-6, key + ": bounds consistent with the table of gaps");
        ostringstream out;
        out << fixed << setprecision(2) << I.name << "," << I.group << "," << I.n << "," << inst.warehouses.size()
            << ",exact," << method << "," << best << "," << bound << "," << optimal << "," << seconds << ","
            << nodes << "," << first << "," << final_pct << "," << start.total_cost << "," << portfolio_time[exact_jobs[t].instance];
        exact_rows[t] = out.str() + "\n";
        checkpoint.put(key, out.str());
        lock_guard<mutex> lock(g_print);
        cout << "  " << I.name << " " << method << ": " << best << "/" << bound << (optimal ? " (optimal)" : "")
             << " in " << seconds << " s, fixed " << first << "% -> " << final_pct << "%" << endl;
    });
    ofstream csv(output("e17_open.csv"));
    csv << "instance,group,n,m,phase,method,best,bound,optimal,time_s,nodes,first_fixed_pct,final_fixed_pct,"
        << "start_cost,start_time_s\n";
    for (const string& row : rows) csv << row;
    for (const string& row : exact_rows) csv << row;
    checkpoint.finish();
    cout << "  -> " << output("e17_open.csv") << "\n";
}

static void exp_e12(int threads) {
    cout << "== E12: rounding of Shmoys and Tardos ==\n";
    vector<InstanceInfo> list = instances();
    vector<string> rows(list.size());
    Checkpoint checkpoint("e12_rounding");
    parallel_for(list.size(), threads, [&](int k) {
        const InstanceInfo& I = list[k];
        if (checkpoint.get(I.name, rows[k])) { rows[k] += "\n"; return; }
        Instance inst(I.path);
        mip::ShmoysTardos st = mip::shmoys_tardos(inst, EXACT_TIME_LIMIT);
        Solution repaired = st.repaired;
        double repaired_cost = evaluate(repaired, inst);
        metaheuristics::vnd(repaired, inst);
        mip::Rounding simple = mip::lp_rounding(inst, EXACT_TIME_LIMIT);
        Solution rounded = simple.solution;
        metaheuristics::vnd(rounded, inst);
        check(st.cost <= st.lp_bound + 1e-6 && st.within_bound, I.name + ": Shmoys-Tardos guarantee");
        check(feasible(repaired, inst) && feasible(rounded, inst), I.name + ": roundings feasible");
        ostringstream out;
        out << fixed << setprecision(2)
            << I.name << "," << I.group << "," << I.n << "," << inst.warehouses.size() << ","
            << st.lp_bound << "," << st.cost << "," << st.overloaded << "," << 100.0 * st.largest_overload << ","
            << st.within_bound << "," << repaired_cost << "," << evaluate(repaired, inst) << "," << st.seconds << ","
            << simple.split << "," << simple.solution.total_cost << "," << evaluate(rounded, inst) << "\n";
        rows[k] = out.str();
        checkpoint.put(I.name, rows[k].substr(0, rows[k].size() - 1));
        lock_guard<mutex> lock(g_print);
        cout << "  " << I.name << " lp=" << st.lp_bound << " st=" << st.cost << " overloaded=" << st.overloaded
             << " repaired+vnd=" << evaluate(repaired, inst) << " simple+vnd=" << evaluate(rounded, inst) << "\n";
    });
    ofstream csv(output("e12_rounding.csv"));
    csv << "instance,group,n,m,lp_bound,st_cost,st_overloaded,st_largest_overload_pct,st_within_bound,"
        << "st_repaired_cost,st_repaired_vnd_cost,st_time_s,simple_split,simple_cost,simple_vnd_cost\n";
    for (const string& row : rows) csv << row;
    checkpoint.finish();
    cout << "  -> " << output("e12_rounding.csv") << "\n";
}

// -----------------------------------------------------------------------------
//  True gaps: every method against the best lower bound
// -----------------------------------------------------------------------------

// rows of a CSV file as maps from the column name to the value
static vector<map<string, string>> read_csv(const string& file) {
    vector<map<string, string>> rows;
    ifstream input(file);
    if (!input.is_open()) {
        cerr << "missing " << file << "\n";
        exit(1);
    }
    auto split = [](const string& line) {
        vector<string> fields;
        string field;
        stringstream stream(line);
        while (getline(stream, field, ',')) fields.push_back(field);
        return fields;
    };
    string line;
    getline(input, line);
    vector<string> header = split(line);
    while (getline(input, line)) {
        vector<string> fields = split(line);
        map<string, string> row;
        for (int c = 0; c < (int)header.size() && c < (int)fields.size(); c++) row[header[c]] = fields[c];
        rows.push_back(row);
    }
    return rows;
}

static void exp_gaps() {
    cout << "== True gaps against the best lower bound ==\n";
    auto by_instance = [](const vector<map<string, string>>& rows) {
        map<string, map<string, string>> index;
        for (const auto& row : rows) index[row.at("instance")] = row;
        return index;
    };
    auto e5 = by_instance(read_csv(output("e5_final.csv")));
    auto e7 = by_instance(read_csv(output("e7_exact.csv")));
    auto e9 = by_instance(read_csv(output("e9_matheuristic.csv")));
    vector<map<string, string>> e16;
    if (ifstream(output("e16_refixing.csv")).good()) e16 = read_csv(output("e16_refixing.csv"));
    vector<map<string, string>> e17;
    if (ifstream(output("e17_open.csv")).good()) e17 = read_csv(output("e17_open.csv"));

    // (column of the output, table, column of the table)
    vector<tuple<string, map<string, map<string, string>>*, string>> methods = {
        {"constructive", &e5, "constructive_cost"}, {"vnd", &e5, "vnd_cost"},
        {"ils_best", &e5, "ils_best"}, {"ils_mean", &e5, "ils_mean"},
        {"lns_best", &e5, "lns_best"}, {"lns_mean", &e5, "lns_mean"},
        {"lp_rounding", &e7, "lp_rounding_vnd_cost"}, {"lagrangian_heuristic", &e7, "lagrangian_heuristic_vnd_cost"},
        {"lns_lagrangian_best", &e9, "lns_lagrangian_best"}, {"lns_lagrangian_mean", &e9, "lns_lagrangian_mean"},
        {"mip_lns_best", &e9, "mip_lns_best"}, {"mip_lns_mean", &e9, "mip_lns_mean"},
        {"mip", &e7, "mip_best"}, {"mip_fixing", &e7, "mipfix_best"}, {"bnp_fixing", &e7, "bnp_best"}};

    ofstream csv(output("e10_true_gaps.csv"));
    csv << "instance,group,lower_bound,best_upper,proven_optimal";
    for (const auto& method : methods) csv << ",gap_" << get<0>(method) << "_pct";
    csv << "\n" << fixed << setprecision(3);
    for (const InstanceInfo& I : instances()) {
        auto value = [&](map<string, map<string, string>>& table, const string& column) {
            return stod(table.at(I.name).at(column));
        };
        double lower = value(e7, "best_lower");
        double upper = value(e7, "best_upper");
        for (const auto& method : methods) upper = min(upper, value(*get<1>(method), get<2>(method)));
        // the bounds and solutions of E16 and E17, if they ran
        for (const auto& row : e16) {
            if (row.at("instance") != I.name) continue;
            lower = max(lower, stod(row.at("bound")));
            upper = min(upper, stod(row.at("best")));
        }
        for (const auto& row : e17) {
            if (row.at("instance") != I.name) continue;
            if (row.at("phase") == "exact") lower = max(lower, stod(row.at("bound")));
            upper = min(upper, stod(row.at("best")));
        }
        if (integral_costs(Instance(I.path))) lower = ceil(lower - 1e-6);
        // every cost is that of a feasible solution, so a negative gap is only the
        // tolerance of the solver on the bound
        auto gap = [&](double cost) { return lower > 0 ? max(0.0, (cost - lower) / lower * 100.0) : 0.0; };
        csv << I.name << "," << I.group << "," << lower << "," << upper << "," << (upper - lower < 1e-6);
        for (const auto& method : methods) csv << "," << gap(value(*get<1>(method), get<2>(method)));
        csv << "\n";
    }
    cout << "  -> " << output("e10_true_gaps.csv") << "\n";
}
// -----------------------------------------------------------------------------
//  main / dispatch
// -----------------------------------------------------------------------------

int main(int argc, char** argv) {
    ensure_output_dir();
    string mode = (argc > 1) ? argv[1] : "";
    int threads = (argc > 2) ? atoi(argv[2]) : 8;

    if      (mode == "e7")    { exp_e7(threads); }
    else if (mode == "e8")    { exp_e8(threads); }
    else if (mode == "e9")    { exp_e9(threads); }
    else if (mode == "e11")   { exp_e11(threads); }
    else if (mode == "e12")   { exp_e12(threads); }
    else if (mode == "e13")   { exp_e13(threads); }
    else if (mode == "e14")   { exp_e14(threads); }
    else if (mode == "e15")   { exp_e15(threads); }
    else if (mode == "e16")   { exp_e16(threads); }
    else if (mode == "e16-smoke") { exp_e16(threads, true); }
    else if (mode == "e17")   { exp_e17(threads); }
    else if (mode == "gaps")  { exp_gaps(); }
    else {
        cerr << "unknown mode: " << mode << "\n"
             << "usage: ./build/gap_exact_experiments [e7|e8|e9|e11|e12|e13|e14|e15|e16|e17|gaps] [threads]\n";
        return 1;
    }

    if (g_fail > 0) {
        cerr << "\n*** " << g_fail << " check(s) failed ***\n";
        return 1;
    }
    return 0;
}
