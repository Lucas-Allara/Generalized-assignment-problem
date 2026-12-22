#include "gap/mip_model.h"
#include "gap/column_generation.h"
#include "gap/constructive_heuristics.h"
#include "gap/knapsack.h"
#include "gap/location_cuts.h"
#include "gap/branch_and_price.h"
#include "gap/matheuristic.h"
#include "gap/metaheuristics.h"
#include "gap/scip_utils.h"
#include <objscip/objscip.h>
#include <scip/heur_trysol.h>
#include <Highs.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <functional>
#include <string>
#include <thread>

using namespace std;

namespace mip {

namespace {

// Variables of a model over a subset of sellers: x[k][i] for the k-th seller of
// the subset (nullptr if its demand does not fit in warehouse i) and u[k].
struct Model {
    vector<int> sellers;
    vector<vector<SCIP_VAR*>> x;
    vector<SCIP_VAR*> u;
    vector<SCIP_VAR*> y;   // y[i]: warehouse i open (only with fixed costs)
};

// Separator of the cover inequalities of facility location (location_cuts::separate)
// over each warehouse and, when none gives a cut, over each pair of warehouses: a
// pair sees the sellers split between two warehouses, which no single capacity row
// does. The covers hold for every integer point, also when x is relaxed (the dense
// problem of cut_and_solve). It runs at the root only, after the other separators
// found nothing.
class LocationCoverSeparator : public scip::ObjSepa {
public:
    LocationCoverSeparator(SCIP* scip, const Instance* inst, const Model* model, vector<int> capacity)
        : ObjSepa(scip, "location_covers", "cover inequalities of one or two warehouses",
                  -100000, 0, 1.0, FALSE, TRUE),
          inst_(inst), model_(model), capacity_(std::move(capacity)) {}

    int cuts = 0;
    int lifted_cuts = 0;   // of them, lifted covers of one warehouse

    SCIP_DECL_SEPAEXECLP(scip_execlp) override {
        const Model& model = *model_;
        int m = inst_->warehouses.size();
        int k_sellers = model.sellers.size();
        *result = SCIP_DIDNOTFIND;
        vector<double> y(m, 0.0);
        vector<vector<double>> x(m, vector<double>(k_sellers, 0.0));
        for (int i = 0; i < m; i++) {
            if (model.y[i] == nullptr) continue;
            y[i] = SCIPgetSolVal(scip, nullptr, model.y[i]);
            for (int k = 0; k < k_sellers; k++)
                if (model.x[k][i] != nullptr) x[i][k] = SCIPgetSolVal(scip, nullptr, model.x[k][i]);
        }
        auto used = [&](int i) { return model.y[i] != nullptr && y[i] > 1e-6; };
        for (int a = 0; a < m; a++) {
            if (!used(a)) continue;
            SCIP_CALL(add(scip, sepa, {a}, x, y, result));
            if (*result == SCIP_CUTOFF) return SCIP_OKAY;
        }
        if (*result != SCIP_DIDNOTFIND) return SCIP_OKAY;
        for (int a = 0; a < m; a++) {
            if (!used(a)) continue;
            for (int b = a + 1; b < m; b++) {
                if (!used(b)) continue;
                SCIP_CALL(add(scip, sepa, {a, b}, x, y, result));
                if (*result == SCIP_CUTOFF) return SCIP_OKAY;
            }
        }
        return SCIP_OKAY;
    }

private:
    const Instance* inst_;
    const Model* model_;
    vector<int> capacity_;

    SCIP_RETCODE add(SCIP* scip, SCIP_SEPA* sepa, const vector<int>& group, const vector<vector<double>>& x,
                     const vector<double>& y, SCIP_RESULT* result) {
        const Model& model = *model_;
        location_cuts::Cover cover;
        if (!location_cuts::separate(*inst_, model.sellers, capacity_, group, x, y, cover)) return SCIP_OKAY;
        // a cover of one warehouse is lifted, if that gives a more violated cut
        location_cuts::LiftedCover lifted;
        bool use_lifted = location_cuts::lift(*inst_, model.sellers, capacity_, cover, x, y, lifted)
                          && lifted.violation >= cover.violation - 1e-9;
        SCIP_ROW* row;
        string name = "location_cover_" + to_string(group[0]) + "_" + to_string(group.back()) + "_" + to_string(cuts);
        SCIP_CALL(SCIPcreateEmptyRowSepa(scip, &row, sepa, name.c_str(), -SCIPinfinity(scip),
                                         use_lifted ? 0.0 : cover.rhs, FALSE, FALSE, TRUE));
        SCIP_CALL(SCIPcacheRowExtensions(scip, row));
        if (use_lifted) {
            int i = lifted.warehouse;
            for (auto [k, a] : lifted.coefficients)
                if (model.x[k][i] != nullptr) SCIP_CALL(SCIPaddVarToRow(scip, row, model.x[k][i], a));
            SCIP_CALL(SCIPaddVarToRow(scip, row, model.y[i], -lifted.rhs));
            lifted_cuts++;
        } else {
            for (int k : cover.sellers)
                for (int i : group)
                    if (model.x[k][i] != nullptr) SCIP_CALL(SCIPaddVarToRow(scip, row, model.x[k][i], 1.0));
            for (int i : cover.complemented) SCIP_CALL(SCIPaddVarToRow(scip, row, model.y[i], -1.0));
        }
        SCIP_CALL(SCIPflushRowExtensions(scip, row));
        if (SCIPisCutEfficacious(scip, nullptr, row)) {
            SCIP_Bool infeasible;
            SCIP_CALL(SCIPaddRow(scip, row, FALSE, &infeasible));
            cuts++;
            *result = infeasible ? SCIP_CUTOFF : SCIP_SEPARATED;
        }
        SCIP_CALL(SCIPreleaseRow(scip, &row));
        return SCIP_OKAY;
    }
};

// Builds the model for 'sellers' with the given capacities in 'scip'. With fixed
// costs (facility location, only for the whole instance) each warehouse gets a
// variable y_i of cost f_i, the capacity becomes sum_j d_j x_ij <= b_i y_i, and
// x_ij <= y_i holds for every pair (the strong formulation). The integer model of
// facility location also gets the total capacity row, branches on y first and
// separates the covers of LocationCoverSeparator. With 'split' (the dense problem
// of cut_and_solve) only y is integer: x and u are relaxed, so a seller may be
// split among warehouses, as in the capacitated facility location problem. With
// 'fixed' the fixed cost of warehouse i is (*fixed)[i] instead of f_i: in the
// subproblem of reoptimize a warehouse that keeps some seller is already paid for.
void build(SCIP* scip, const Instance& inst, const vector<int>& sellers,
           const vector<int>& capacity, bool integer, Model& model, bool split = false,
           const vector<double>* fixed = nullptr) {
    int m = inst.warehouses.size();
    SCIP_VARTYPE type = integer && !split ? SCIP_VARTYPE_BINARY : SCIP_VARTYPE_CONTINUOUS;
    SCIP_VARTYPE y_type = integer ? SCIP_VARTYPE_BINARY : SCIP_VARTYPE_CONTINUOUS;
    bool location = inst.has_fixed_costs();
    if (location && integer)
        SCIP_CHECK(SCIPincludeObjSepa(scip, new LocationCoverSeparator(scip, &inst, &model, capacity), TRUE));
    SCIP_CHECK(SCIPcreateProbBasic(scip, "gap"));
    model.sellers = sellers;
    model.x.assign(sellers.size(), vector<SCIP_VAR*>(m, nullptr));
    model.u.assign(sellers.size(), nullptr);

    vector<vector<SCIP_VAR*>> in_warehouse(m);
    vector<vector<double>> weights(m);
    for (int k = 0; k < (int)sellers.size(); k++) {
        int j = sellers[k];
        vector<SCIP_VAR*> row;
        for (int i = 0; i < m; i++) {
            if (inst.demand(j, i) > capacity[i]) continue;
            string name = "x_" + to_string(i) + "_" + to_string(j);
            SCIP_CHECK(SCIPcreateVarBasic(scip, &model.x[k][i], name.c_str(), 0.0, 1.0,
                                          inst.cost[j][i], type));
            SCIP_CHECK(SCIPaddVar(scip, model.x[k][i]));
            row.push_back(model.x[k][i]);
            in_warehouse[i].push_back(model.x[k][i]);
            weights[i].push_back(inst.demand(j, i));
        }
        string name = "u_" + to_string(j);
        SCIP_CHECK(SCIPcreateVarBasic(scip, &model.u[k], name.c_str(), 0.0, 1.0, inst.penalty, type));
        SCIP_CHECK(SCIPaddVar(scip, model.u[k]));
        row.push_back(model.u[k]);

        SCIP_CONS* cons;
        vector<double> ones(row.size(), 1.0);
        string cname = "assign_" + to_string(j);
        SCIP_CHECK(SCIPcreateConsBasicLinear(scip, &cons, cname.c_str(), row.size(), row.data(),
                                             ones.data(), 1.0, 1.0));
        SCIP_CHECK(SCIPaddCons(scip, cons));
        SCIP_CHECK(SCIPreleaseCons(scip, &cons));
    }
    model.y.assign(m, nullptr);
    for (int i = 0; i < m; i++) {
        if (in_warehouse[i].empty()) continue;
        double rhs = capacity[i];
        if (location) {
            string name = "y_" + to_string(i);
            double f = fixed != nullptr ? (*fixed)[i] : inst.warehouses[i].fixed_cost;
            SCIP_CHECK(SCIPcreateVarBasic(scip, &model.y[i], name.c_str(), 0.0, 1.0, f, y_type));
            SCIP_CHECK(SCIPaddVar(scip, model.y[i]));
            in_warehouse[i].push_back(model.y[i]);
            weights[i].push_back(-capacity[i]);
            rhs = 0;
            for (int k = 0; k < (int)sellers.size(); k++) {
                if (model.x[k][i] == nullptr) continue;
                SCIP_CONS* link;
                string lname = "link_" + to_string(i) + "_" + to_string(sellers[k]);
                SCIP_CHECK(SCIPcreateConsBasicVarbound(scip, &link, lname.c_str(), model.x[k][i], model.y[i], -1.0,
                                                       -SCIPinfinity(scip), 0.0));
                SCIP_CHECK(SCIPaddCons(scip, link));
                SCIP_CHECK(SCIPreleaseCons(scip, &link));
            }
        }
        SCIP_CONS* cons;
        string cname = "capacity_" + to_string(i);
        SCIP_CHECK(SCIPcreateConsBasicLinear(scip, &cons, cname.c_str(), in_warehouse[i].size(),
                                             in_warehouse[i].data(), weights[i].data(),
                                             -SCIPinfinity(scip), rhs));
        SCIP_CHECK(SCIPaddCons(scip, cons));
        SCIP_CHECK(SCIPreleaseCons(scip, &cons));
    }
    if (!location) return;

    // Total capacity: the open warehouses hold the demand of the assigned sellers,
    // sum_i b_i y_i + sum_j d_j u_j >= sum_j d_j, with d_j the smallest demand of
    // seller j. It is redundant for integer points, but SCIP separates covers on it
    // over the y variables, which no single capacity row gives.
    vector<SCIP_VAR*> vars;
    vector<double> coefs;
    double total = 0;
    for (int i = 0; i < m; i++) {
        if (model.y[i] == nullptr) continue;
        vars.push_back(model.y[i]);
        coefs.push_back(capacity[i]);
    }
    for (int k = 0; k < (int)sellers.size(); k++) {
        int d = inst.demand(sellers[k], 0);
        for (int i = 1; i < m; i++) d = min(d, inst.demand(sellers[k], i));
        vars.push_back(model.u[k]);
        coefs.push_back(d);
        total += d;
    }
    SCIP_CONS* cons;
    SCIP_CHECK(SCIPcreateConsBasicLinear(scip, &cons, "total_capacity", vars.size(), vars.data(), coefs.data(),
                                         total, SCIPinfinity(scip)));
    SCIP_CHECK(SCIPaddCons(scip, cons));
    SCIP_CHECK(SCIPreleaseCons(scip, &cons));

    // Branch on the opening decisions before the assignments.
    if (integer)
        for (int i = 0; i < m; i++)
            if (model.y[i] != nullptr) SCIP_CHECK(SCIPchgVarBranchPriority(scip, model.y[i], 1));
}

// Hands the current warehouses of the model's sellers in 'sol' to SCIP.
void add_start(SCIP* scip, const Model& model, const Solution& sol) {
    SCIP_SOL* start;
    SCIP_CHECK(SCIPcreateSol(scip, &start, nullptr));
    for (int k = 0; k < (int)model.sellers.size(); k++) {
        int i = sol.assigned_warehouse[model.sellers[k]];
        if (i >= 0 && model.x[k][i] != nullptr) {
            SCIP_CHECK(SCIPsetSolVal(scip, start, model.x[k][i], 1.0));
            if (model.y[i] != nullptr) SCIP_CHECK(SCIPsetSolVal(scip, start, model.y[i], 1.0));
        } else {
            SCIP_CHECK(SCIPsetSolVal(scip, start, model.u[k], 1.0));
        }
    }
    SCIP_Bool stored;
    SCIP_CHECK(SCIPaddSolFree(scip, &start, &stored));
}

// Warehouse of the k-th seller of the model in SCIP's best solution (-1 if unassigned).
int chosen_warehouse(SCIP* scip, SCIP_SOL* best, const Model& model, int k) {
    for (int i = 0; i < (int)model.x[k].size(); i++) {
        if (model.x[k][i] != nullptr && SCIPgetSolVal(scip, best, model.x[k][i]) > 0.5) return i;
    }
    return -1;
}

void release(SCIP* scip, Model& model) {
    for (auto& row : model.x)
        for (SCIP_VAR*& var : row)
            if (var != nullptr) SCIP_CHECK(SCIPreleaseVar(scip, &var));
    for (SCIP_VAR*& var : model.u) SCIP_CHECK(SCIPreleaseVar(scip, &var));
    for (SCIP_VAR*& var : model.y)
        if (var != nullptr) SCIP_CHECK(SCIPreleaseVar(scip, &var));
}

vector<int> capacities(const Instance& inst) {
    vector<int> capacity;
    for (const Warehouse& w : inst.warehouses) capacity.push_back(w.capacity);
    return capacity;
}

vector<int> all_sellers(const Instance& inst) {
    vector<int> sellers(inst.sellers.size());
    for (int j = 0; j < (int)sellers.size(); j++) sellers[j] = j;
    return sellers;
}

double seconds_since(chrono::high_resolution_clock::time_point t0) {
    return chrono::duration_cast<chrono::milliseconds>(
        chrono::high_resolution_clock::now() - t0).count() / 1000.0;
}

// For the bounds of the root node: the branching rule that runs at the end of the
// root must not raise its bound, so the most infeasible branching (no strong
// branching, which would also count in the dual bound) gets the highest priority.
void root_bound_only(SCIP* scip) {
    SCIP_CHECK(SCIPsetLongintParam(scip, "limits/nodes", 1));
    SCIP_CHECK(SCIPsetIntParam(scip, "branching/mostinf/priority", 10000000));
}

// Separator of cover inequalities (see cover_cuts in MipModel.h).
class CoverSeparator : public scip::ObjSepa {
public:
    CoverSeparator(SCIP* scip, const Instance* inst, const Model* model)
        : ObjSepa(scip, "gap_covers", "cover inequalities of the capacity constraints",
                  1000000, 0, 1.0, FALSE, FALSE),
          inst_(inst), model_(model) {}

    int cuts = 0;

    SCIP_DECL_SEPAEXECLP(scip_execlp) override {
        const Instance& inst = *inst_;
        const Model& model = *model_;
        int m = inst.warehouses.size();
        int k_sellers = model.sellers.size();
        *result = SCIP_DIDNOTFIND;
        for (int i = 0; i < m; i++) {
            // sellers with x*_ij > 0, the only ones that can be in a violated cover
            vector<int> support;
            vector<double> value;
            long long total = 0;
            for (int k = 0; k < k_sellers; k++) {
                SCIP_VAR* var = model.x[k][i];
                if (var == nullptr) continue;
                double v = SCIPgetSolVal(scip, nullptr, var);
                if (v <= 1e-6) continue;
                support.push_back(k);
                value.push_back(min(1.0, v));
                total += inst.demand(model.sellers[k], i);
            }
            int capacity = inst.warehouses[i].capacity;
            if (total <= capacity) continue;
            // The sellers left out of the cover form a knapsack of capacity
            // total - b_i - 1 that maximizes sum (1 - x*_ij).
            vector<double> profit;
            vector<int> weight;
            for (int t = 0; t < (int)support.size(); t++) {
                profit.push_back(1.0 - value[t]);
                weight.push_back(inst.demand(model.sellers[support[t]], i));
            }
            vector<int> left_out;
            knapsack::solve(profit, weight, (int)(total - capacity - 1), left_out);
            vector<bool> out(support.size(), false);
            for (int t : left_out) out[t] = true;
            vector<int> cover;
            long long weight_cover = 0;
            double slack = 0;   // sum over the cover of (1 - x*_ij)
            for (int t = 0; t < (int)support.size(); t++) {
                if (out[t]) continue;
                cover.push_back(t);
                weight_cover += weight[t];
                slack += 1.0 - value[t];
            }
            if (slack >= 1.0 - 1e-6) continue;   // not violated
            // Minimal cover: the sellers with x*_ij = 1 that are not needed are removed
            // (this keeps the violation and shortens the inequality).
            sort(cover.begin(), cover.end(), [&](int a, int b) { return weight[a] > weight[b]; });
            vector<int> minimal;
            for (int t : cover) {
                if (value[t] >= 1.0 - 1e-9 && weight_cover - weight[t] > capacity) {
                    weight_cover -= weight[t];
                    continue;
                }
                minimal.push_back(t);
            }
            int largest = 0;
            vector<bool> in_cover(k_sellers, false);
            for (int t : minimal) {
                in_cover[support[t]] = true;
                largest = max(largest, weight[t]);
            }
            SCIP_ROW* row;
            string name = "cover_" + to_string(i) + "_" + to_string(cuts);
            SCIP_CALL(SCIPcreateEmptyRowSepa(scip, &row, sepa, name.c_str(), -SCIPinfinity(scip),
                                             (double)minimal.size() - 1.0, FALSE, FALSE, TRUE));
            SCIP_CALL(SCIPcacheRowExtensions(scip, row));
            for (int k = 0; k < k_sellers; k++) {
                SCIP_VAR* var = model.x[k][i];
                if (var == nullptr) continue;
                // extension: sellers outside the cover at least as heavy as its heaviest
                if (in_cover[k] || inst.demand(model.sellers[k], i) >= largest)
                    SCIP_CALL(SCIPaddVarToRow(scip, row, var, 1.0));
            }
            SCIP_CALL(SCIPflushRowExtensions(scip, row));
            if (SCIPisCutEfficacious(scip, nullptr, row)) {
                SCIP_Bool infeasible;
                SCIP_CALL(SCIPaddRow(scip, row, FALSE, &infeasible));
                cuts++;
                *result = infeasible ? SCIP_CUTOFF : SCIP_SEPARATED;
            }
            SCIP_CALL(SCIPreleaseRow(scip, &row));
            if (*result == SCIP_CUTOFF) return SCIP_OKAY;
        }
        return SCIP_OKAY;
    }

private:
    const Instance* inst_;
    const Model* model_;
};

// Separator of the most violated inequality of each knapsack polytope (see
// exact_knapsack_cuts in MipModel.h).
class ExactKnapsackSeparator : public scip::ObjSepa {
public:
    ExactKnapsackSeparator(SCIP* scip, const Instance* inst, const Model* model)
        : ObjSepa(scip, "gap_exact_knapsack", "exact separation of the knapsack polytopes",
                  1000000, 0, 1.0, FALSE, FALSE),
          inst_(inst), model_(model) {}

    int cuts = 0;

    SCIP_DECL_SEPAEXECLP(scip_execlp) override {
        const Instance& inst = *inst_;
        const Model& model = *model_;
        int m = inst.warehouses.size();
        int k_sellers = model.sellers.size();
        *result = SCIP_DIDNOTFIND;
        for (int i = 0; i < m; i++) {
            vector<int> support;
            vector<double> value;
            bool fractional = false;
            for (int k = 0; k < k_sellers; k++) {
                SCIP_VAR* var = model.x[k][i];
                if (var == nullptr) continue;
                double v = SCIPgetSolVal(scip, nullptr, var);
                if (v <= 1e-6) continue;
                support.push_back(k);
                value.push_back(min(1.0, v));
                if (v < 1.0 - 1e-6) fractional = true;
            }
            if (!fractional) continue;   // an integral point of the knapsack is in its hull
            vector<double> pi;
            double pi0;
            if (!separate(inst, model, i, support, value, pi, pi0)) continue;
            SCIP_ROW* row;
            string name = "knapsack_" + to_string(i) + "_" + to_string(cuts);
            SCIP_CALL(SCIPcreateEmptyRowSepa(scip, &row, sepa, name.c_str(), -SCIPinfinity(scip), pi0,
                                             FALSE, FALSE, TRUE));
            SCIP_CALL(SCIPcacheRowExtensions(scip, row));
            for (int t = 0; t < (int)support.size(); t++) {
                if (pi[t] > 1e-9) SCIP_CALL(SCIPaddVarToRow(scip, row, model.x[support[t]][i], pi[t]));
            }
            SCIP_CALL(SCIPflushRowExtensions(scip, row));
            if (SCIPisCutEfficacious(scip, nullptr, row)) {
                SCIP_Bool infeasible;
                SCIP_CALL(SCIPaddRow(scip, row, FALSE, &infeasible));
                cuts++;
                *result = infeasible ? SCIP_CUTOFF : SCIP_SEPARATED;
            }
            SCIP_CALL(SCIPreleaseRow(scip, &row));
            if (*result == SCIP_CUTOFF) return SCIP_OKAY;
        }
        return SCIP_OKAY;
    }

private:
    const Instance* inst_;
    const Model* model_;

    // Separation LP of warehouse i over the support (see MipModel.h); returns
    // whether it found an inequality violated by more than 1e-6.
    static bool separate(const Instance& inst, const Model& model, int i, const vector<int>& support,
                         const vector<double>& value, vector<double>& pi, double& pi0) {
        int s = support.size();
        Highs highs;
        highs.setOptionValue("output_flag", false);
        highs.setOptionValue("threads", 1);
        highs.changeObjectiveSense(ObjSense::kMaximize);
        // columns pi_0 .. pi_{s-1} in [0, 1], then pi_0' (the right-hand side) >= 0
        for (int t = 0; t < s; t++) highs.addCol(value[t], 0.0, 1.0, 0, nullptr, nullptr);
        highs.addCol(-1.0, 0.0, kHighsInf, 0, nullptr, nullptr);
        auto add_set = [&](const vector<int>& positions) {
            vector<HighsInt> index;
            vector<double> coef;
            for (int t : positions) {
                index.push_back(t);
                coef.push_back(1.0);
            }
            index.push_back(s);
            coef.push_back(-1.0);
            highs.addRow(-kHighsInf, 0.0, index.size(), index.data(), coef.data());
        };
        for (int t = 0; t < s; t++) add_set({t});   // every single seller fits
        vector<double> profit(s);
        vector<int> weight(s), chosen;
        for (int t = 0; t < s; t++) weight[t] = inst.demand(model.sellers[support[t]], i);
        for (int iteration = 0; iteration < 1000; iteration++) {
            highs.run();
            if (highs.getModelStatus() != HighsModelStatus::kOptimal) return false;
            const vector<double>& x = highs.getSolution().col_value;
            for (int t = 0; t < s; t++) profit[t] = x[t];
            double best = knapsack::solve(profit, weight, inst.warehouses[i].capacity, chosen);
            if (best <= x[s] + 1e-9) {
                pi.assign(x.begin(), x.begin() + s);
                pi0 = best;   // the exact right-hand side for these coefficients
                double violation = -pi0;
                for (int t = 0; t < s; t++) violation += pi[t] * value[t];
                return violation > 1e-6;
            }
            add_set(chosen);
        }
        return false;
    }
};

// Propagator of the re-fixing (see solve_with_refixing in MipModel.h). It runs
// before the LP of every node, but only does something when the incumbent has
// improved since its last call: it tests the stored Lagrangian penalties against
// the new upper bound, runs the subgradient method again when the upper bound has
// closed at least a tenth of the gap left at its last run (and the time budget
// allows it), and fixes the new pairs globally in SCIP. The solutions of the
// Lagrangian heuristic that improve the incumbent are handed to SCIP through the
// trysol heuristic (a propagator cannot add solutions itself). Once the fixings
// prove that nothing is cheaper than the incumbent, every node is cut off.
class RefixingProp : public scip::ObjProp {
public:
    RefixingProp(SCIP* scip, const Instance& inst, const Model& model, double budget, Refixing& stats, bool bundle)
        : ObjProp(scip, "lagrangian_refixing", "Lagrangian variable fixing after each new incumbent",
                  2000000, 1, FALSE, SCIP_PROPTIMING_BEFORELP | SCIP_PROPTIMING_AFTERLPNODE, 0, 0,
                  SCIP_PRESOLTIMING_NONE),
          inst_(inst), model_(model), refixer_(inst, budget, bundle), stats_(stats) {
        int n = inst.sellers.size();
        int m = inst.warehouses.size();
        zero_.assign(n, vector<char>(m, 0));
        one_.assign(n, 0);
    }

    SCIP_DECL_PROPEXEC(scip_exec) override {
        *result = SCIP_DIDNOTRUN;
        if (done_) { *result = SCIP_CUTOFF; return SCIP_OKAY; }
        double ub = SCIPgetPrimalbound(scip);
        if (SCIPisInfinity(scip, ub)) return SCIP_OKAY;
        Solution best;
        if (!refixer_.update(ub, best) && best.total_cost >= ub) return SCIP_OKAY;
        *result = SCIP_DIDNOTFIND;
        const fixing::Reduction& r = refixer_.reduction();
        stats_.seconds = r.seconds;
        stats_.subgradient_runs = r.passes;
        stats_.bound = r.bound;
        stats_.pairs = r.pairs;
        stats_.fixed_to_zero = r.fixed_to_zero;
        stats_.fixed_to_one = r.fixed_to_one;
        stats_.first_fixed_pct = refixer_.first_fixed_pct;
        stats_.incumbents = refixer_.incumbents;
        if (best.total_cost < ub - 1e-9) {
            SCIP_CALL(pass_solution(scip, best));
            if (best.total_cost < stats_.lagrangian_best.total_cost) stats_.lagrangian_best = best;
        }
        if (refixer_.no_improving_solution()) {
            done_ = true;
            *result = SCIP_CUTOFF;
            return SCIP_OKAY;
        }
        return apply(scip, result);
    }

private:
    const Instance& inst_;
    const Model& model_;
    fixing::Refixer refixer_;
    Refixing& stats_;
    bool done_ = false;
    vector<vector<char>> zero_;   // x_ij already fixed to 0 in SCIP
    vector<char> one_;            // seller j already fixed to its forced warehouse

    SCIP_RETCODE pass_solution(SCIP* scip, const Solution& sol) {
        SCIP_HEUR* trysol = SCIPfindHeur(scip, "trysol");
        if (trysol == nullptr) return SCIP_OKAY;
        SCIP_SOL* candidate;
        SCIP_CALL(SCIPcreateOrigSol(scip, &candidate, nullptr));
        for (int j = 0; j < (int)inst_.sellers.size(); j++) {
            int i = sol.assigned_warehouse[j];
            if (i >= 0 && model_.x[j][i] != nullptr) SCIP_CALL(SCIPsetSolVal(scip, candidate, model_.x[j][i], 1.0));
            else SCIP_CALL(SCIPsetSolVal(scip, candidate, model_.u[j], 1.0));
        }
        SCIP_CALL(SCIPheurPassSolTrySol(scip, trysol, candidate));
        SCIP_CALL(SCIPfreeSol(scip, &candidate));
        stats_.lagrangian_solutions++;
        return SCIP_OKAY;
    }

    // Global bound of the transformed variable of 'var' to 'value' (0: upper bound,
    // 1: lower bound). Sets 'cutoff' if the current node contradicts it and 'done_'
    // if the whole problem does.
    SCIP_RETCODE fix(SCIP* scip, SCIP_VAR* var, double value, bool& reduced, bool& cutoff) {
        SCIP_VAR* transformed = nullptr;
        SCIP_CALL(SCIPgetTransformedVar(scip, var, &transformed));
        if (transformed == nullptr || SCIPvarGetStatus(transformed) == SCIP_VARSTATUS_MULTAGGR) return SCIP_OKAY;
        if (SCIPvarGetStatus(transformed) == SCIP_VARSTATUS_FIXED) {
            if (fabs(SCIPvarGetLbGlobal(transformed) - value) > 0.5) done_ = true;
            return SCIP_OKAY;
        }
        SCIP_Bool infeasible = FALSE, tightened = FALSE;
        if (value < 0.5) {
            SCIP_CALL(SCIPtightenVarUbGlobal(scip, transformed, 0.0, FALSE, &infeasible, &tightened));
            if (!infeasible && SCIPvarGetLbLocal(transformed) > 0.5) cutoff = true;
        } else {
            SCIP_CALL(SCIPtightenVarLbGlobal(scip, transformed, 1.0, FALSE, &infeasible, &tightened));
            if (!infeasible && SCIPvarGetUbLocal(transformed) < 0.5) cutoff = true;
        }
        if (infeasible) done_ = true;
        if (tightened) reduced = true;
        return SCIP_OKAY;
    }

    SCIP_RETCODE apply(SCIP* scip, SCIP_RESULT* result) {
        int n = inst_.sellers.size();
        int m = inst_.warehouses.size();
        bool reduced = false, cutoff = false;
        for (int j = 0; j < n && !done_; j++) {
            int forced = refixer_.forced(j);
            if (forced >= 0 && !one_[j] && model_.x[j][forced] != nullptr) {
                one_[j] = 1;
                SCIP_CALL(fix(scip, model_.x[j][forced], 1.0, reduced, cutoff));
                SCIP_CALL(fix(scip, model_.u[j], 0.0, reduced, cutoff));
            }
            for (int i = 0; i < m && !done_; i++) {
                if (zero_[j][i] || model_.x[j][i] == nullptr || !refixer_.ruled_out(j, i)) continue;
                zero_[j][i] = 1;
                SCIP_CALL(fix(scip, model_.x[j][i], 0.0, reduced, cutoff));
            }
        }
        if (done_ || cutoff) *result = SCIP_CUTOFF;
        else if (reduced) *result = SCIP_REDUCEDDOM;
        return SCIP_OKAY;
    }
};

Result run(const Instance& inst, double time_limit, bool integer, const Solution* start,
           double objective_limit = 1e300,
           const function<void(SCIP*, const Model&)>& setup = nullptr) {
    auto t0 = chrono::high_resolution_clock::now();
    SCIP* scip = create_scip(time_limit);
    Model model;
    build(scip, inst, all_sellers(inst), capacities(inst), integer, model);
    if (setup) setup(scip, model);
    if (objective_limit < 1e299) SCIP_CHECK(SCIPsetObjlimit(scip, objective_limit));
    if (start != nullptr) add_start(scip, model, *start);
    SCIP_CHECK(SCIPsolve(scip));

    Result result;
    result.dual = SCIPgetDualbound(scip);
    // with an objective limit, an infeasible status means that nothing is cheaper
    result.no_better_solution = SCIPgetStatus(scip) == SCIP_STATUS_INFEASIBLE;
    result.optimal = SCIPgetStatus(scip) == SCIP_STATUS_OPTIMAL || result.no_better_solution;
    result.nodes = SCIPgetNNodes(scip);
    SCIP_SOL* best = SCIPgetBestSol(scip);
    if (best != nullptr) {
        result.primal = SCIPgetSolOrigObj(scip, best);
        if (integer) {
            int n = inst.sellers.size();
            result.solution.sellers_per_warehouse.assign(inst.warehouses.size(), {});
            result.solution.assigned_warehouse.assign(n, -1);
            for (int j = 0; j < n; j++) {
                int i = chosen_warehouse(scip, best, model, j);
                if (i >= 0) {
                    result.solution.assign(i, j);
                    result.solution.total_cost += inst.cost[j][i];
                } else {
                    result.solution.total_cost += inst.penalty;
                }
            }
            result.solution.total_cost += inst.opening_cost(result.solution);
            result.has_solution = true;
        }
    }
    release(scip, model);
    SCIP_CHECK(SCIPfree(&scip));
    result.seconds = chrono::duration_cast<chrono::milliseconds>(
        chrono::high_resolution_clock::now() - t0).count() / 1000.0;
    return result;
}

}

Result solve(const Instance& inst, double time_limit, const Solution* start, double objective_limit) {
    return run(inst, time_limit, true, start, objective_limit);
}

Result corridor(const Instance& inst, double time_limit, const Solution& start, int width, Corridor* stats) {
    auto t0 = chrono::high_resolution_clock::now();
    int m = inst.warehouses.size();
    Corridor st;
    Solution incumbent = start;
    incumbent.total_cost = metaheuristics::evaluate(start, inst);
    bool proved = false;
    long long nodes = 0;
    while (inst.has_fixed_costs() && seconds_since(t0) < time_limit) {
        bool whole = width >= m;   // the corridor holds every warehouse
        auto restrict = [&](SCIP* scip, const Model& model) {
            if (whole) return;
            vector<SCIP_VAR*> vars;
            vector<double> coefficients;
            double rhs = width;
            for (int i = 0; i < m; i++) {
                if (model.y[i] == nullptr) continue;
                bool open = !incumbent.sellers_per_warehouse[i].empty();
                vars.push_back(model.y[i]);
                coefficients.push_back(open ? -1.0 : 1.0);
                if (open) rhs -= 1;
            }
            SCIP_CONS* cons;
            SCIP_CHECK(SCIPcreateConsBasicLinear(scip, &cons, "corridor", vars.size(), vars.data(),
                                                 coefficients.data(), -SCIPinfinity(scip), rhs));
            SCIP_CHECK(SCIPaddCons(scip, cons));
            SCIP_CHECK(SCIPreleaseCons(scip, &cons));
        };
        double limit = max(1.0, 0.5 * (time_limit - seconds_since(t0)));
        Result r = run(inst, limit, true, &incumbent, 1e300, restrict);
        st.models++;
        st.width = width;
        nodes += r.nodes;
        bool improved = false;
        if (r.has_solution) {
            Solution candidate = r.solution;
            candidate.total_cost = metaheuristics::evaluate(candidate, inst);
            if (candidate.total_cost < incumbent.total_cost - 1e-9) {
                incumbent = candidate;
                improved = true;
                st.improvements++;
            }
        }
        if (!r.optimal) {
            if (!improved) break;   // out of time without improving
            continue;               // a better incumbent: a new corridor around it
        }
        if (whole) {
            proved = true;          // the whole problem, solved
            break;
        }
        if (!improved) width += 2;
    }
    Result result;
    result.solution = incumbent;
    result.has_solution = true;
    result.primal = incumbent.total_cost;
    result.optimal = proved;
    result.dual = proved ? result.primal : -1e300;
    result.nodes = nodes;
    result.seconds = seconds_since(t0);
    if (stats != nullptr) *stats = st;
    return result;
}

Result solve_with_fixing(const Instance& inst, double time_limit, const Solution& start,
                         fixing::Reduction* reduction_out) {
    auto t0 = chrono::high_resolution_clock::now();
    Solution incumbent = start;
    incumbent.total_cost = metaheuristics::evaluate(start, inst);
    fixing::Reduction reduction = fixing::reduce(inst, incumbent.total_cost, 0.25 * time_limit, 3, &incumbent);

    Result result;
    bool solved = reduction.no_improving_solution || reduction.instance.sellers.empty();
    if (!reduction.no_improving_solution && reduction.instance.sellers.empty()) {
        // every seller is fixed: the forced assignment is the only cheaper candidate
        Solution forced = fixing::expand(inst, reduction, Solution());
        if (forced.total_cost < incumbent.total_cost) incumbent = forced;
    }
    if (!solved) {
        double left = time_limit > 0 ? max(1.0, time_limit - seconds_since(t0)) : 0;
        Result r = run(reduction.instance, left, true, nullptr, incumbent.total_cost - reduction.offset);
        if (r.has_solution) {
            Solution candidate = fixing::expand(inst, reduction, r.solution);
            if (candidate.total_cost < incumbent.total_cost) incumbent = candidate;
        }
        solved = r.optimal;
        result.dual = min(incumbent.total_cost, max(r.dual + reduction.offset, reduction.bound));
        result.nodes = r.nodes;
    }
    result.solution = incumbent;
    result.has_solution = true;
    result.primal = incumbent.total_cost;
    if (solved) result.dual = result.primal;
    result.optimal = solved;
    result.seconds = seconds_since(t0);
    if (reduction_out != nullptr) *reduction_out = reduction;
    return result;
}

Result solve_with_refixing(const Instance& inst, double time_limit, const Solution& start, Refixing* stats_out,
                           bool bundle) {
    Refixing stats;
    Solution incumbent = start;
    incumbent.total_cost = metaheuristics::evaluate(start, inst);
    Result result = run(inst, time_limit, true, &incumbent, 1e300, [&](SCIP* scip, const Model& model) {
        // the propagator fixes the transformed variables, which presolving must
        // not replace by sums of other variables
        SCIP_CHECK(SCIPsetBoolParam(scip, "presolving/donotmultaggr", TRUE));
        SCIP_CHECK(SCIPincludeObjProp(scip, new RefixingProp(scip, inst, model, 0.25 * time_limit, stats, bundle), TRUE));
    });
    for (const Solution* candidate : {&incumbent, &stats.lagrangian_best}) {
        if (!result.has_solution || candidate->total_cost < result.primal - 1e-9) {
            result.solution = *candidate;
            result.primal = candidate->total_cost;
            result.has_solution = true;
        }
    }
    if (!result.optimal) result.dual = max(result.dual, min(result.primal, stats.bound));
    if (fixing::integral_costs(inst)) result.dual = min(result.primal, ceil(result.dual - 1e-6));
    if (result.dual >= result.primal - 1e-9) {
        result.dual = result.primal;
        result.optimal = true;
    }
    if (stats_out != nullptr) *stats_out = stats;
    return result;
}

namespace {

// Decision problem of target_search on a reduced instance: is there a solution of
// cost at most 'limit' (in the costs of the reduced instance)?
struct Decision {
    bool found = false;    // 'solution' costs at most the limit
    bool none = false;     // proved: no solution costs at most the limit
    Solution solution;
    long long nodes = 0;
    char decided_by = '-';
};

Decision decide(const Instance& inst, double seconds, double limit, DecisionSolver solver) {
    atomic<bool> stop{false};
    atomic<char> first{'-'};
    bool both = solver == DecisionSolver::BOTH;
    Decision compact, bnp;
    auto settle = [&](Decision& d, char name) {
        d.decided_by = name;
        char none = '-';
        first.compare_exchange_strong(none, name);
        stop = true;
    };
    auto run_compact = [&]() {
        // with integral costs, a limit of T + 0.5 accepts exactly the solutions of cost at most T
        Result r = run(inst, seconds, true, nullptr, limit + 0.5, [&](SCIP* scip, const Model&) {
            SCIP_CHECK(SCIPsetIntParam(scip, "limits/solutions", 1));
            if (both) SCIP_CHECK(SCIPincludeObjEventhdlr(scip, new Interrupter(scip, &stop), TRUE));
        });
        compact.nodes = r.nodes;
        compact.found = r.has_solution && r.solution.total_cost <= limit + 1e-9;
        if (compact.found) compact.solution = r.solution;
        compact.none = !compact.found && r.no_better_solution;
        if (compact.found || compact.none) settle(compact, 'C');
    };
    auto run_bnp = [&]() {
        // node fixing against limit + 1, like the reduction; SCIP may still find a
        // solution of cost limit + 1, so it stops only at one of cost at most the
        // limit, and an optimal one above the limit also shows that none is cheaper
        branch_and_price::Options o;
        o.objective_limit = limit + 1;
        o.primal_limit = limit;
        o.node_fixing = true;
        if (both) o.stop = &stop;
        branch_and_price::Result r = branch_and_price::solve(inst, seconds, nullptr, o);
        bnp.nodes = r.nodes;
        bnp.found = r.has_solution && r.primal <= limit + 1e-9;
        if (bnp.found) bnp.solution = r.solution;
        bnp.none = !bnp.found && (r.no_better_solution || (r.optimal && (!r.has_solution || r.primal > limit + 0.5)));
        if (bnp.found || bnp.none) settle(bnp, 'B');
    };
    if (solver == DecisionSolver::SCIP) {
        run_compact();
    } else if (solver == DecisionSolver::BRANCH_AND_PRICE) {
        run_bnp();
    } else {
        exception_ptr failure;
        thread other([&]() {
            try {
                run_compact();
            } catch (...) {
                failure = current_exception();
                stop = true;
            }
        });
        run_bnp();
        other.join();
        if (failure) rethrow_exception(failure);
    }
    // a solution of either is optimal; otherwise either proof will do
    Decision d = compact.found ? compact : bnp.found ? bnp : compact.none ? compact : bnp;
    if (first != '-') d.decided_by = first;
    d.nodes = compact.nodes + bnp.nodes;
    return d;
}

}

Result target_search(const Instance& inst, double time_limit, const Solution& start, TargetSearch* stats_out,
                     const TargetOptions& options) {
    if (!fixing::integral_costs(inst)) return solve_with_fixing(inst, time_limit, start);
    auto t0 = chrono::high_resolution_clock::now();
    TargetSearch stats;
    Solution incumbent = start;
    incumbent.total_cost = metaheuristics::evaluate(start, inst);
    auto fixed_pct = [](const fixing::Reduction& r) {
        return r.pairs > 0 ? 100.0 * r.fixed_to_zero / r.pairs : 0.0;
    };
    // reduction of the start: its fixings hold for every target below its cost
    fixing::Reduction base = fixing::reduce(inst, incumbent.total_cost, 0.25 * time_limit, 3, &incumbent, true,
                                            nullptr, true);
    stats.start_bound = base.bound;
    stats.start_fixed_pct = fixed_pct(base);
    // invariant: no solution is cheaper than 'lower'
    double lower = base.no_improving_solution ? incumbent.total_cost
                                              : ceil(min(incumbent.total_cost, base.bound) - 1e-6);
    long long nodes = 0;
    bool heuristics_done = options.heuristic_share <= 0;
    for (double target = lower; target < incumbent.total_cost - 0.5; target += 1) {
        double left = time_limit - seconds_since(t0);
        if (left <= 0) break;
        auto t_step = chrono::high_resolution_clock::now();
        TargetStep step;
        step.target = target;
        Solution found;
        found.total_cost = 1e300;
        fixing::Reduction r = fixing::reduce(inst, target + 1, 0.25 * left, 2, &found, true, &base, true);
        step.fixed_pct = fixed_pct(r);
        step.free_sellers = r.instance.sellers.size();
        if (found.total_cost <= target + 1e-9) {
            incumbent = found;   // the Lagrangian heuristic reached the target
            step.outcome = 'S';
            step.decided_by = 'F';
        } else if (r.no_improving_solution) {
            step.outcome = 'L';
            step.decided_by = 'F';
        } else if (r.instance.sellers.empty()) {
            // every seller is fixed: the forced assignment is the only candidate
            Solution forced = fixing::expand(inst, r, Solution());
            step.outcome = forced.total_cost <= target + 1e-9 ? 'S' : 'L';
            step.decided_by = 'F';
            if (step.outcome == 'S') incumbent = forced;
        } else {
            if (!heuristics_done) {
                // heuristics on the free pairs, once: the reduced instance of the first
                // target the fixing leaves open is the smallest that may hold the optimum
                heuristics_done = true;
                auto t_heuristics = chrono::high_resolution_clock::now();
                double seconds = min(options.heuristic_share * time_limit, max(0.0, time_limit - seconds_since(t0)));
                // it stops at the target, which then is the optimum
                Solution h = fixing::expand(inst, r, matheuristic::portfolio(r.instance, seconds, 1, target - r.offset));
                stats.heuristic_target = target;
                stats.heuristic_cost = h.total_cost;
                stats.heuristic_seconds = seconds_since(t_heuristics);
                if (h.total_cost < incumbent.total_cost) incumbent = h;
                if (h.total_cost <= target + 1e-9) {
                    step.outcome = 'S';
                    step.decided_by = 'H';
                }
            }
            if (step.outcome != 'S') {
                // the optimum is at least the target: the first solution below the
                // limit is optimal, so the solvers stop there
                double rest = max(1.0, time_limit - seconds_since(t0));
                Decision d = decide(r.instance, rest, target - r.offset, options.solver);
                step.nodes = d.nodes;
                nodes += d.nodes;
                Solution candidate;
                if (d.found) candidate = fixing::expand(inst, r, d.solution);
                if (d.found && candidate.total_cost <= target + 1e-9) {
                    incumbent = candidate;
                    step.outcome = 'S';
                } else {
                    step.outcome = d.none ? 'M' : 'T';
                }
                if (step.outcome != 'T') step.decided_by = d.decided_by;
            }
        }
        step.seconds = seconds_since(t_step);
        stats.steps.push_back(step);
        if (step.outcome == 'L' || step.outcome == 'M') lower = target + 1;
        if (step.outcome == 'S' || step.outcome == 'T') break;
    }
    Result result;
    result.solution = incumbent;
    result.has_solution = true;
    result.primal = incumbent.total_cost;
    result.dual = min(lower, result.primal);
    result.optimal = result.dual >= result.primal - 1e-9;
    if (result.optimal) result.dual = result.primal;
    result.nodes = nodes;
    result.seconds = seconds_since(t0);
    if (stats_out != nullptr) *stats_out = stats;
    return result;
}

namespace {

// Dense problem of cut_and_solve: the model with only y integer (see build) and
// the piercing cuts sum_{i in omega} y_i >= 1, solved with SCIP below 'limit'.
struct Dense {
    char status = 'T';        // 'O' solved, 'N' nothing below the limit, 'T' undecided in time
    double value = -1e300;    // optimum ('O') or dual bound ('T')
    vector<int> open;         // warehouses open in its optimum
    long long nodes = 0;
};

Dense solve_dense(const Instance& inst, double seconds, double limit, const vector<vector<int>>& piercing) {
    SCIP* scip = create_scip(seconds);
    Model model;
    build(scip, inst, all_sellers(inst), capacities(inst), true, model, true);
    for (int c = 0; c < (int)piercing.size(); c++) {
        vector<SCIP_VAR*> vars;
        for (int i : piercing[c])
            if (model.y[i] != nullptr) vars.push_back(model.y[i]);
        vector<double> ones(vars.size(), 1.0);
        SCIP_CONS* cons;
        string name = "piercing_" + to_string(c);
        SCIP_CHECK(SCIPcreateConsBasicLinear(scip, &cons, name.c_str(), vars.size(), vars.data(), ones.data(), 1.0,
                                             SCIPinfinity(scip)));
        SCIP_CHECK(SCIPaddCons(scip, cons));
        SCIP_CHECK(SCIPreleaseCons(scip, &cons));
    }
    if (limit < 1e299) SCIP_CHECK(SCIPsetObjlimit(scip, limit));
    SCIP_CHECK(SCIPsolve(scip));
    Dense dense;
    dense.nodes = SCIPgetNNodes(scip);
    SCIP_SOL* best = SCIPgetBestSol(scip);
    if (SCIPgetStatus(scip) == SCIP_STATUS_INFEASIBLE) {
        dense.status = 'N';
    } else if (SCIPgetStatus(scip) == SCIP_STATUS_OPTIMAL && best != nullptr) {
        dense.status = 'O';
        dense.value = SCIPgetSolOrigObj(scip, best);
        for (int i = 0; i < (int)inst.warehouses.size(); i++)
            if (model.y[i] != nullptr && SCIPgetSolVal(scip, best, model.y[i]) > 0.5) dense.open.push_back(i);
    } else {
        dense.value = SCIPgetDualbound(scip);
    }
    release(scip, model);
    SCIP_CHECK(SCIPfree(&scip));
    return dense;
}

}

Result cut_and_solve(const Instance& inst, double time_limit, const Solution& start, CutAndSolve* stats_out) {
    auto t0 = chrono::high_resolution_clock::now();
    int m = inst.warehouses.size();
    CutAndSolve stats;
    Solution incumbent = start;
    incumbent.total_cost = metaheuristics::evaluate(start, inst);
    // Only solutions that assign every seller are searched: each costs less than the
    // penalty, so the upper bound is the incumbent or the penalty, whichever is lower.
    // Only cheaper solutions matter; with integral costs, those that cost at least
    // one unit less.
    bool integral = fixing::integral_costs(inst);
    auto upper = [&]() { return min(incumbent.total_cost, inst.penalty); };
    auto limit = [&]() { return integral ? upper() - 1 + 1e-6 : upper() - 1e-9; };
    double demand = 0;   // total demand, with the smallest demand of each seller
    for (int j = 0; j < (int)inst.sellers.size(); j++) {
        int d = inst.demand(j, 0);
        for (int i = 1; i < m; i++) d = min(d, inst.demand(j, i));
        demand += d;
    }
    vector<vector<int>> piercing;
    double lower = -1e300;   // no solution left outside the sparse problems costs less
    bool optimal = false;
    long long nodes = 0;
    while (time_limit - seconds_since(t0) > 0) {
        auto t_step = chrono::high_resolution_clock::now();
        CutAndSolveStep step;
        Dense dense = solve_dense(inst, time_limit - seconds_since(t0), limit(), piercing);
        nodes += dense.nodes;
        step.nodes = dense.nodes;
        if (dense.status == 'N') {
            optimal = true;   // nothing cheaper than the incumbent is left
            break;
        }
        lower = max(lower, dense.value);
        if (dense.status == 'T') break;
        step.dense_bound = dense.value;
        step.open = dense.open.size();

        // Sparse problem: the warehouses closed in the dense optimum stay closed
        // (capacity 0), and an open warehouse without which the others cannot hold
        // the demand is forced open: its fixed cost goes to the offset. When all are
        // forced, the sparse problem is a generalized assignment problem.
        vector<bool> is_open(m, false);
        double open_capacity = 0;
        for (int i : dense.open) {
            is_open[i] = true;
            open_capacity += inst.warehouses[i].capacity;
        }
        Instance sparse = inst;
        double offset = 0;
        for (int i = 0; i < m; i++) {
            Warehouse& w = sparse.warehouses[i];
            if (!is_open[i]) {
                w.capacity = 0;
                w.fixed_cost = 0;
            } else if (open_capacity - w.capacity < demand) {
                offset += w.fixed_cost;
                w.fixed_cost = 0;
                step.forced++;
            }
        }
        // Lagrangian fixing against the incumbent, then SCIP on what is left
        double cutoff = upper() - offset;
        Solution found;
        found.total_cost = 1e300;
        fixing::Reduction r = fixing::reduce(sparse, cutoff, 0.25 * max(0.0, time_limit - seconds_since(t0)), 3,
                                             &found, true, nullptr, true);
        step.fixed_pct = r.pairs > 0 ? 100.0 * r.fixed_to_zero / r.pairs : 0.0;
        Solution candidate;
        bool has_candidate = found.total_cost < cutoff;
        if (has_candidate) candidate = found;
        double upper = min(cutoff, found.total_cost);
        bool decided = true;
        if (!r.no_improving_solution) {
            if (r.instance.sellers.empty()) {
                Solution forced = fixing::expand(sparse, r, Solution());
                if (forced.total_cost < upper) {
                    candidate = forced;
                    has_candidate = true;
                }
            } else {
                Result sub = run(r.instance, max(1.0, time_limit - seconds_since(t0)), true, nullptr,
                                 upper - r.offset);
                nodes += sub.nodes;
                step.nodes += sub.nodes;
                if (sub.has_solution) {
                    Solution expanded = fixing::expand(sparse, r, sub.solution);
                    if (expanded.total_cost < upper) {
                        candidate = expanded;
                        has_candidate = true;
                    }
                }
                decided = sub.optimal;
            }
        }
        step.outcome = 'N';
        if (has_candidate) {
            double cost = metaheuristics::evaluate(candidate, inst);
            if (cost < incumbent.total_cost) {
                incumbent = candidate;
                incumbent.total_cost = cost;
                step.outcome = 'S';
            }
        }
        if (!decided) step.outcome = 'T';
        step.seconds = seconds_since(t_step);
        stats.steps.push_back(step);
        if (!decided) break;
        // piercing cut: the next dense problem opens some warehouse closed in this one
        vector<int> omega;
        for (int i = 0; i < m; i++)
            if (!is_open[i]) omega.push_back(i);
        piercing.push_back(omega);
    }
    optimal = optimal || lower >= limit();
    if (optimal && incumbent.total_cost >= inst.penalty) {
        // no solution assigns every seller: the optimum leaves some unassigned, and
        // the compact model on the whole instance finds it
        Result whole = run(inst, max(1.0, time_limit - seconds_since(t0)), true, &incumbent);
        whole.nodes += nodes;
        whole.seconds = seconds_since(t0);
        if (stats_out != nullptr) *stats_out = stats;
        return whole;
    }
    Result result;
    result.solution = incumbent;
    result.has_solution = true;
    result.primal = incumbent.total_cost;
    result.optimal = optimal;
    // 'lower' only bounds the solutions that assign every seller; the others cost at
    // least the penalty
    result.dual = optimal ? result.primal : min({result.primal, lower, inst.penalty});
    result.nodes = nodes;
    result.seconds = seconds_since(t0);
    if (stats_out != nullptr) *stats_out = stats;
    return result;
}

Result semi_lagrangian(const Instance& inst, double time_limit, const Solution& start, SemiLagrangian* stats_out) {
    auto t0 = chrono::high_resolution_clock::now();
    int n = inst.sellers.size();
    int m = inst.warehouses.size();
    SemiLagrangian stats;
    Solution incumbent = start;
    incumbent.total_cost = metaheuristics::evaluate(start, inst);
    // Below mu_min some seller is cheaper unassigned than in any warehouse; at the
    // penalty of the instance the subproblem is the problem itself.
    double mu_min = 0, largest = 0;
    for (int j = 0; j < n; j++) {
        double cheapest = 1e300;
        for (int i = 0; i < m; i++) {
            cheapest = min(cheapest, inst.cost[j][i]);
            largest = max(largest, inst.cost[j][i]);
        }
        mu_min = max(mu_min, cheapest);
    }
    // Start: the largest dual of the assignment constraints in the Dantzig-Wolfe
    // master (bundle method), from where the subproblem keeps the bound of the
    // master, since its duals stay feasible; but at most the cost that drops a
    // quarter of the pairs, the start that worked best in Gadegaard (2016).
    column_generation::Result b = column_generation::bundle(inst, max(1.0, 0.1 * time_limit), {});
    double mu = 0;
    for (double p : b.pi) mu = max(mu, ceil(p - 1e-9));
    vector<double> costs;
    for (int j = 0; j < n; j++)
        for (int i = 0; i < m; i++)
            if (inst.demand(j, i) <= inst.warehouses[i].capacity) costs.push_back(inst.cost[j][i]);
    if (!costs.empty()) {
        size_t quarter = (3 * costs.size()) / 4;
        nth_element(costs.begin(), costs.begin() + quarter, costs.end());
        mu = min(mu, costs[quarter]);
    }
    mu = min(max(mu, mu_min), inst.penalty);
    stats.start_mu = mu;
    double smallest_step = max(1.0, 0.05 * largest);   // our choice of the constant K
    double lower = -1e300;
    bool optimal = false;
    long long nodes = 0;
    while (time_limit - seconds_since(t0) > 0) {
        auto t_step = chrono::high_resolution_clock::now();
        SemiLagrangianStep step;
        step.mu = mu;
        // subproblem: penalty mu, and the pairs with c_ij >= mu dropped (leaving the
        // seller unassigned is never worse); a dropped pair gets a demand above the
        // capacity
        Instance sub = inst;
        sub.penalty = mu;
        long long pairs = 0, kept = 0;
        bool whole = mu >= inst.penalty;
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < m; i++) {
                int capacity = inst.warehouses[i].capacity;
                if (inst.demand(j, i) > capacity) continue;
                pairs++;
                if (!whole && inst.cost[j][i] >= mu) sub.sellers[j].demand[i] = capacity + 1;
                else kept++;
            }
        }
        step.kept_pct = pairs > 0 ? 100.0 * kept / pairs : 0.0;
        Result r = run(sub, max(1.0, time_limit - seconds_since(t0)), true, nullptr, incumbent.total_cost);
        nodes += r.nodes;
        step.nodes = r.nodes;
        Solution optimum = r.solution;
        vector<int> unassigned;
        if (r.no_better_solution) {
            step.outcome = 'B';   // L(mu) is not below the incumbent, which is optimal
        } else if (!r.optimal || !r.has_solution) {
            step.outcome = 'T';
            lower = max(lower, r.dual);
        } else {
            step.value = metaheuristics::evaluate(optimum, sub);
            lower = max(lower, step.value);
            for (int j = 0; j < n; j++)
                if (optimum.assigned_warehouse[j] < 0) unassigned.push_back(j);
            step.unassigned = unassigned.size();
            step.outcome = unassigned.empty() || whole ? 'O' : 'U';
            // the optimum, completed and improved, is a solution of the problem
            Solution repaired = optimum;
            if (step.outcome == 'U') {
                constructive::complete(inst, repaired);
                metaheuristics::vnd(repaired, inst, max(0.1, min(5.0, 0.05 * (time_limit - seconds_since(t0)))));
            }
            double cost = metaheuristics::evaluate(repaired, inst);
            if (cost < incumbent.total_cost - 1e-9) {
                incumbent = repaired;
                incumbent.total_cost = cost;
            }
        }
        step.seconds = seconds_since(t_step);
        stats.steps.push_back(step);
        if (step.outcome == 'B' || step.outcome == 'O') {
            optimal = true;
            break;
        }
        if (step.outcome == 'T') break;
        // Update (Gadegaard 2016): the cheapest cost above mu of an unassigned
        // seller, or else of any seller, or else the penalty; at least mu + K.
        double next = 1e300;
        for (int j : unassigned)
            for (int i = 0; i < m; i++)
                if (inst.cost[j][i] > mu) next = min(next, inst.cost[j][i]);
        if (next >= 1e299)
            for (int j = 0; j < n; j++)
                for (int i = 0; i < m; i++)
                    if (inst.cost[j][i] > mu) next = min(next, inst.cost[j][i]);
        if (next >= 1e299) next = inst.penalty;
        mu = min(inst.penalty, max(next, mu + smallest_step));
    }
    Result result;
    result.solution = incumbent;
    result.has_solution = true;
    result.primal = incumbent.total_cost;
    result.optimal = optimal;
    result.dual = optimal ? result.primal : min(result.primal, lower);
    result.nodes = nodes;
    result.seconds = seconds_since(t0);
    if (stats_out != nullptr) *stats_out = stats;
    return result;
}

Result lp_relaxation(const Instance& inst, double time_limit) {
    return run(inst, time_limit, false, nullptr);
}

// Basic optimal solution of the LP relaxation (simplex method, without presolving
// or heuristics): x[j] lists the pairs (i, x*_ij) with x*_ij > 0 and u[j] is u*_j.
// Returns false if the LP was not solved within the time limit.
bool basic_lp_solution(const Instance& inst, double time_limit, vector<vector<pair<int, double>>>& x,
                       vector<double>& u, double& bound) {
    int n = inst.sellers.size();
    SCIP* scip = create_scip(time_limit);
    SCIP_CHECK(SCIPsetPresolving(scip, SCIP_PARAMSETTING_OFF, TRUE));
    SCIP_CHECK(SCIPsetHeuristics(scip, SCIP_PARAMSETTING_OFF, TRUE));
    Model model;
    build(scip, inst, all_sellers(inst), capacities(inst), false, model);
    SCIP_CHECK(SCIPsolve(scip));
    x.assign(n, {});
    u.assign(n, 0.0);
    SCIP_SOL* best = SCIPgetBestSol(scip);
    if (best != nullptr) {
        bound = SCIPgetSolOrigObj(scip, best);
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < (int)model.x[j].size(); i++) {
                if (model.x[j][i] == nullptr) continue;
                double v = SCIPgetSolVal(scip, best, model.x[j][i]);
                if (v > 1e-9) x[j].push_back({i, min(1.0, v)});
            }
            u[j] = max(0.0, SCIPgetSolVal(scip, best, model.u[j]));
        }
    }
    release(scip, model);
    SCIP_CHECK(SCIPfree(&scip));
    return best != nullptr;
}

CutResult exact_knapsack_cuts(const Instance& inst, double time_limit) {
    auto t0 = chrono::high_resolution_clock::now();
    SCIP* scip = create_scip(time_limit);
    SCIP_CHECK(SCIPsetPresolving(scip, SCIP_PARAMSETTING_OFF, TRUE));
    SCIP_CHECK(SCIPsetHeuristics(scip, SCIP_PARAMSETTING_OFF, TRUE));
    root_bound_only(scip);
    SCIP_CHECK(SCIPsetIntParam(scip, "propagating/maxroundsroot", 0));
    SCIP_CHECK(SCIPsetIntParam(scip, "separating/maxroundsroot", -1));
    SCIP_CHECK(SCIPsetIntParam(scip, "separating/maxstallroundsroot", -1));
    for (int k = 0; k < SCIPgetNSepas(scip); k++) {
        string param = string("separating/") + SCIPsepaGetName(SCIPgetSepas(scip)[k]) + "/freq";
        SCIP_CHECK(SCIPsetIntParam(scip, param.c_str(), -1));
    }
    Model model;
    ExactKnapsackSeparator* separator = new ExactKnapsackSeparator(scip, &inst, &model);
    SCIP_CHECK(SCIPincludeObjSepa(scip, separator, TRUE));
    build(scip, inst, all_sellers(inst), capacities(inst), true, model);
    SCIP_CHECK(SCIPsolve(scip));
    CutResult result;
    result.bound = SCIPgetDualbound(scip);
    result.cuts = separator->cuts;
    result.rounds = SCIPgetNSepaRounds(scip);
    release(scip, model);
    SCIP_CHECK(SCIPfree(&scip));
    result.seconds = seconds_since(t0);
    return result;
}

Result branch_and_cut(const Instance& inst, double time_limit, const Solution* start, double objective_limit) {
    auto t0 = chrono::high_resolution_clock::now();
    SCIP* scip = create_scip(time_limit);
    Model model;
    ExactKnapsackSeparator* separator = new ExactKnapsackSeparator(scip, &inst, &model);
    SCIP_CHECK(SCIPincludeObjSepa(scip, separator, TRUE));
    build(scip, inst, all_sellers(inst), capacities(inst), true, model);
    if (objective_limit < 1e299) SCIP_CHECK(SCIPsetObjlimit(scip, objective_limit));
    if (start != nullptr) add_start(scip, model, *start);
    SCIP_CHECK(SCIPsolve(scip));
    Result result;
    result.dual = SCIPgetDualbound(scip);
    result.no_better_solution = SCIPgetStatus(scip) == SCIP_STATUS_INFEASIBLE;
    result.optimal = SCIPgetStatus(scip) == SCIP_STATUS_OPTIMAL || result.no_better_solution;
    result.nodes = SCIPgetNNodes(scip);
    SCIP_SOL* best = SCIPgetBestSol(scip);
    if (best != nullptr) {
        result.primal = SCIPgetSolOrigObj(scip, best);
        int n = inst.sellers.size();
        result.solution.sellers_per_warehouse.assign(inst.warehouses.size(), {});
        result.solution.assigned_warehouse.assign(n, -1);
        for (int j = 0; j < n; j++) {
            int i = chosen_warehouse(scip, best, model, j);
            if (i >= 0) {
                result.solution.assign(i, j);
                result.solution.total_cost += inst.cost[j][i];
            } else {
                result.solution.total_cost += inst.penalty;
            }
        }
        result.solution.total_cost += inst.opening_cost(result.solution);
        result.has_solution = true;
    }
    release(scip, model);
    SCIP_CHECK(SCIPfree(&scip));
    result.seconds = seconds_since(t0);
    return result;
}

CapacityDuals capacity_duals(const Instance& inst, double time_limit) {
    int n = inst.sellers.size();
    int m = inst.warehouses.size();
    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs.setOptionValue("threads", 1);
    highs.setOptionValue("solver", "simplex");
    if (time_limit > 0) highs.setOptionValue("time_limit", time_limit);
    // rows: assignment of each seller (= 1), then capacity of each warehouse (<= b_i)
    for (int j = 0; j < n; j++) highs.addRow(1.0, 1.0, 0, nullptr, nullptr);
    for (int i = 0; i < m; i++) highs.addRow(-kHighsInf, inst.warehouses[i].capacity, 0, nullptr, nullptr);
    for (int j = 0; j < n; j++) {
        HighsInt row = j;
        double one = 1.0;
        highs.addCol(inst.penalty, 0.0, 1.0, 1, &row, &one);   // u_j
        for (int i = 0; i < m; i++) {
            if (inst.demand(j, i) > inst.warehouses[i].capacity) continue;
            HighsInt rows[2] = {(HighsInt)j, (HighsInt)(n + i)};
            double values[2] = {1.0, (double)inst.demand(j, i)};
            highs.addCol(inst.cost[j][i], 0.0, 1.0, 2, rows, values);
        }
    }
    highs.run();
    CapacityDuals result;
    result.shadow_price.assign(m, 0.0);
    if (highs.getModelStatus() == HighsModelStatus::kOptimal) {
        result.solved = true;
        result.lp_bound = highs.getInfo().objective_function_value;
        const HighsSolution& solution = highs.getSolution();
        for (int i = 0; i < m; i++) result.shadow_price[i] = max(0.0, -solution.row_dual[n + i]);
    }
    return result;
}

Rounding lp_rounding(const Instance& inst, double time_limit) {
    auto t0 = chrono::high_resolution_clock::now();
    int n = inst.sellers.size();
    vector<vector<pair<int, double>>> x;
    vector<double> u;
    Rounding result;
    result.solution.sellers_per_warehouse.assign(inst.warehouses.size(), {});
    result.solution.assigned_warehouse.assign(n, -1);
    if (basic_lp_solution(inst, time_limit, x, u, result.lp_bound)) {
        for (int j = 0; j < n; j++) {
            int integral = -1;
            for (const auto& [i, v] : x[j]) {
                if (v > 1.0 - 1e-6) integral = i;
            }
            if (integral >= 0) result.solution.assign(integral, j);
            else if (u[j] < 1.0 - 1e-6) result.split++;
        }
    } else {
        result.split = n;
    }
    constructive::complete(inst, result.solution);
    result.seconds = seconds_since(t0);
    return result;
}

ShmoysTardos shmoys_tardos(const Instance& inst, double time_limit) {
    auto t0 = chrono::high_resolution_clock::now();
    int n = inst.sellers.size();
    int m = inst.warehouses.size();
    ShmoysTardos result;
    vector<vector<pair<int, double>>> x;
    vector<double> u;
    result.assignment.sellers_per_warehouse.assign(m, {});
    result.assignment.assigned_warehouse.assign(n, -1);
    if (!basic_lp_solution(inst, time_limit, x, u, result.lp_bound)) {
        result.repaired = result.assignment;
        constructive::complete(inst, result.repaired);
        result.cost = result.repaired.total_cost;
        result.seconds = seconds_since(t0);
        return result;
    }

    // Slots: warehouse m is the dummy one (unassigned sellers, demand 0).
    struct Edge { int seller; int slot; double cost; };
    vector<Edge> edges;
    vector<int> slot_warehouse;
    vector<vector<pair<int, double>>> by_warehouse(m + 1);
    for (int j = 0; j < n; j++) {
        for (const auto& [i, v] : x[j]) by_warehouse[i].push_back({j, v});
        if (u[j] > 1e-9) by_warehouse[m].push_back({j, u[j]});
    }
    for (int i = 0; i <= m; i++) {
        auto& list = by_warehouse[i];
        if (list.empty()) continue;
        if (i < m) {
            sort(list.begin(), list.end(), [&](const pair<int, double>& a, const pair<int, double>& b) {
                int da = inst.demand(a.first, i), db = inst.demand(b.first, i);
                return da != db ? da > db : a.first < b.first;
            });
        }
        int slot = slot_warehouse.size();
        slot_warehouse.push_back(i);
        double room = 1.0;   // room left in the current slot
        for (const auto& [j, v] : list) {
            double cost = i < m ? inst.cost[j][i] : inst.penalty;
            double amount = v;
            while (amount > 1e-9) {
                if (room <= 1e-9) {
                    slot = slot_warehouse.size();
                    slot_warehouse.push_back(i);
                    room = 1.0;
                }
                if (edges.empty() || edges.back().seller != j || edges.back().slot != slot)
                    edges.push_back({j, slot, cost});
                double poured = min(amount, room);
                amount -= poured;
                room -= poured;
            }
        }
    }

    // Minimum cost matching covering every seller, as a linear program.
    SCIP* scip = create_scip(time_limit > 0 ? max(1.0, time_limit - seconds_since(t0)) : 0);
    SCIP_CHECK(SCIPsetPresolving(scip, SCIP_PARAMSETTING_OFF, TRUE));
    SCIP_CHECK(SCIPsetHeuristics(scip, SCIP_PARAMSETTING_OFF, TRUE));
    SCIP_CHECK(SCIPcreateProbBasic(scip, "matching"));
    vector<SCIP_VAR*> y(edges.size());
    vector<vector<SCIP_VAR*>> of_seller(n), of_slot(slot_warehouse.size());
    for (int e = 0; e < (int)edges.size(); e++) {
        SCIP_CHECK(SCIPcreateVarBasic(scip, &y[e], nullptr, 0.0, 1.0, edges[e].cost, SCIP_VARTYPE_CONTINUOUS));
        SCIP_CHECK(SCIPaddVar(scip, y[e]));
        of_seller[edges[e].seller].push_back(y[e]);
        of_slot[edges[e].slot].push_back(y[e]);
    }
    auto add_row = [&](vector<SCIP_VAR*>& vars, double lhs) {
        if (vars.empty()) return;
        vector<double> ones(vars.size(), 1.0);
        SCIP_CONS* cons;
        SCIP_CHECK(SCIPcreateConsBasicLinear(scip, &cons, "row", vars.size(), vars.data(), ones.data(), lhs, 1.0));
        SCIP_CHECK(SCIPaddCons(scip, cons));
        SCIP_CHECK(SCIPreleaseCons(scip, &cons));
    };
    for (auto& vars : of_seller) add_row(vars, 1.0);
    for (auto& vars : of_slot) add_row(vars, -SCIPinfinity(scip));
    SCIP_CHECK(SCIPsolve(scip));
    SCIP_SOL* best = SCIPgetBestSol(scip);
    if (best != nullptr) {
        for (int e = 0; e < (int)edges.size(); e++) {
            int i = slot_warehouse[edges[e].slot];
            if (i < m && SCIPgetSolVal(scip, best, y[e]) > 0.5) result.assignment.assign(i, edges[e].seller);
        }
    }
    for (SCIP_VAR*& var : y) SCIP_CHECK(SCIPreleaseVar(scip, &var));
    SCIP_CHECK(SCIPfree(&scip));

    // cost, overloads and the bound of the theorem
    Solution& a = result.assignment;
    for (int j = 0; j < n; j++) {
        int i = a.assigned_warehouse[j];
        a.total_cost += i >= 0 ? inst.cost[j][i] : inst.penalty;
    }
    result.cost = a.total_cost;
    result.repaired = a;
    for (int i = 0; i < m; i++) {
        long long load = 0;
        int heaviest = 0;
        for (int j : a.sellers_per_warehouse[i]) load += inst.demand(j, i);
        for (const auto& [j, v] : by_warehouse[i]) heaviest = max(heaviest, inst.demand(j, i));
        int b = inst.warehouses[i].capacity;
        if (load > b + heaviest) result.within_bound = false;
        if (load <= b) continue;
        result.overloaded++;
        result.largest_overload = max(result.largest_overload, (double)(load - b) / b);
        // repair: the heaviest sellers leave until the warehouse fits
        vector<int> members = a.sellers_per_warehouse[i];
        sort(members.begin(), members.end(), [&](int p, int q) {
            return inst.demand(p, i) != inst.demand(q, i) ? inst.demand(p, i) > inst.demand(q, i) : p < q;
        });
        for (int j : members) {
            if (load <= b) break;
            result.repaired.remove(i, j);
            load -= inst.demand(j, i);
        }
    }
    constructive::complete(inst, result.repaired);
    result.seconds = seconds_since(t0);
    return result;
}

Result root_node(const Instance& inst, double time_limit) {
    auto t0 = chrono::high_resolution_clock::now();
    SCIP* scip = create_scip(time_limit);
    root_bound_only(scip);
    Model model;
    build(scip, inst, all_sellers(inst), capacities(inst), true, model);
    SCIP_CHECK(SCIPsolve(scip));
    Result result;
    result.dual = SCIPgetDualbound(scip);
    result.optimal = SCIPgetStatus(scip) == SCIP_STATUS_OPTIMAL;
    result.nodes = SCIPgetNNodes(scip);
    if (SCIPgetBestSol(scip) != nullptr) result.primal = SCIPgetPrimalbound(scip);
    release(scip, model);
    SCIP_CHECK(SCIPfree(&scip));
    result.seconds = seconds_since(t0);
    return result;
}

CutResult cover_cuts(const Instance& inst, double time_limit) {
    auto t0 = chrono::high_resolution_clock::now();
    SCIP* scip = create_scip(time_limit);
    SCIP_CHECK(SCIPsetPresolving(scip, SCIP_PARAMSETTING_OFF, TRUE));
    SCIP_CHECK(SCIPsetHeuristics(scip, SCIP_PARAMSETTING_OFF, TRUE));
    root_bound_only(scip);
    SCIP_CHECK(SCIPsetIntParam(scip, "propagating/maxroundsroot", 0));
    SCIP_CHECK(SCIPsetIntParam(scip, "separating/maxroundsroot", -1));
    SCIP_CHECK(SCIPsetIntParam(scip, "separating/maxstallroundsroot", -1));
    // only the cover separator: every separator of SCIP is switched off (the
    // constraint handlers do not separate covers without presolving, which is
    // where the linear constraints become knapsack constraints)
    for (int k = 0; k < SCIPgetNSepas(scip); k++) {
        string param = string("separating/") + SCIPsepaGetName(SCIPgetSepas(scip)[k]) + "/freq";
        SCIP_CHECK(SCIPsetIntParam(scip, param.c_str(), -1));
    }
    Model model;
    CoverSeparator* separator = new CoverSeparator(scip, &inst, &model);
    SCIP_CHECK(SCIPincludeObjSepa(scip, separator, TRUE));
    build(scip, inst, all_sellers(inst), capacities(inst), true, model);
    SCIP_CHECK(SCIPsolve(scip));
    CutResult result;
    result.bound = SCIPgetDualbound(scip);
    result.cuts = separator->cuts;
    result.rounds = SCIPgetNSepaRounds(scip);
    release(scip, model);
    SCIP_CHECK(SCIPfree(&scip));
    result.seconds = seconds_since(t0);
    return result;
}

double reoptimize(const Instance& inst, Solution& sol, const vector<int>& free_sellers,
                  double time_limit) {
    // Capacity left by the sellers that stay fixed.
    vector<int> capacity = capacities(inst);
    vector<bool> is_free(inst.sellers.size(), false);
    for (int j : free_sellers) is_free[j] = true;
    for (int j = 0; j < (int)inst.sellers.size(); j++) {
        int i = sol.assigned_warehouse[j];
        if (i >= 0 && !is_free[j]) capacity[i] -= inst.demand(j, i);
    }

    // Facility location: a warehouse that keeps some seller is already open, so
    // only those left empty pay their fixed cost in the subproblem.
    vector<double> fixed;
    bool location = inst.has_fixed_costs();
    if (location) {
        fixed.resize(inst.warehouses.size());
        for (int i = 0; i < (int)inst.warehouses.size(); i++) fixed[i] = inst.warehouses[i].fixed_cost;
        for (int j = 0; j < (int)inst.sellers.size(); j++) {
            int i = sol.assigned_warehouse[j];
            if (i >= 0 && !is_free[j]) fixed[i] = 0;
        }
    }

    SCIP* scip = create_scip(time_limit);
    Model model;
    build(scip, inst, free_sellers, capacity, true, model, false, location ? &fixed : nullptr);
    add_start(scip, model, sol);
    SCIP_CHECK(SCIPsolve(scip));

    double delta = 0;
    SCIP_SOL* best = SCIPgetBestSol(scip);
    if (best != nullptr) {
        vector<int> target(free_sellers.size());
        for (int k = 0; k < (int)free_sellers.size(); k++) {
            int j = free_sellers[k];
            int old_w = sol.assigned_warehouse[j];
            int new_w = chosen_warehouse(scip, best, model, k);
            target[k] = new_w;
            delta += (new_w >= 0 ? inst.cost[j][new_w] : inst.penalty)
                   - (old_w >= 0 ? inst.cost[j][old_w] : inst.penalty);
        }
        Solution changed = sol;
        for (int k = 0; k < (int)free_sellers.size(); k++) {
            int j = free_sellers[k];
            if (changed.assigned_warehouse[j] >= 0) changed.remove(changed.assigned_warehouse[j], j);
        }
        for (int k = 0; k < (int)free_sellers.size(); k++) {
            if (target[k] >= 0) changed.assign(target[k], free_sellers[k]);
        }
        if (location) delta += inst.opening_cost(changed) - inst.opening_cost(sol);
        if (delta < -1e-9) {
            changed.total_cost = sol.total_cost + delta;
            sol = changed;
        } else {
            delta = 0;
        }
    }
    release(scip, model);
    SCIP_CHECK(SCIPfree(&scip));
    return delta;
}

}
