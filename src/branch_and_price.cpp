#include "gap/branch_and_price.h"
#include "gap/column_generation.h"
#include "gap/knapsack.h"
#include "gap/lagrangian_bound.h"
#include "gap/location_cuts.h"
#include "gap/metaheuristics.h"
#include "gap/variable_fixing.h"
#include "gap/scip_utils.h"
#include <objscip/objscip.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std;

// A decision on x_ij: seller j forced into warehouse i (force) or forbidden from it.
struct AssignmentDecision {
    int warehouse;
    int seller;
    bool force;
};

// Data of a constraint of decisions, valid in the subtree of 'node': the decision
// of a branching, or the Lagrangian fixings of a node (Options::node_fixing).
// 'propagated_columns' counts the columns already checked against the decisions.
struct SCIP_ConsData {
    std::vector<AssignmentDecision> decisions;
    SCIP_NODE* node = nullptr;
    int propagated_columns = 0;
    bool propagated = false;
    // lookups of the decisions, built on first use: forbidden pairs (key j * m + i),
    // the warehouse of each forced seller and the forced sellers of each warehouse
    bool indexed = false;
    std::unordered_set<long long> forbidden;
    std::unordered_map<int, int> forced_into;
    std::unordered_map<int, std::vector<int>> forced_of;
};

namespace branch_and_price {

namespace {

const char* CONSHDLR_NAME = "assignment_branch";

// A column of the master problem: a set of sellers served by one warehouse.
struct Column {
    int warehouse;
    vector<int> sellers;
    SCIP_VAR* var;   // variable of the transformed problem
};

// Cover inequality of facility location in the master (location_cuts), over the
// columns: a column of warehouse i in the group has the coefficient
// |sellers of the column in the cover| - [i complemented]. The row is modifiable:
// the pricer adds every new column to it.
struct MasterCut {
    vector<int> group;
    vector<char> seller_in;      // [j]: x_ij of the group has coefficient 1
    vector<char> complemented;   // [i]: y_i has coefficient -1
    double rhs = 0;
    SCIP_ROW* row = nullptr;
};

int cut_coefficient(const MasterCut& cut, int i, const vector<int>& sellers) {
    if (find(cut.group.begin(), cut.group.end(), i) == cut.group.end()) return 0;
    int coefficient = -cut.complemented[i];
    for (int j : sellers) coefficient += cut.seller_in[j];
    return coefficient;
}

// Master problem shared by the pricer, the branching rule, the constraint handler
// of the branching decisions and the restricted master heuristic.
struct Master {
    const Instance* inst = nullptr;
    const Options* options = nullptr;
    bool integral = false;           // integral costs: bounds can be rounded up
    vector<SCIP_CONS*> assignment;   // transformed constraint of each seller
    vector<SCIP_CONS*> convexity;    // transformed constraint of each warehouse
    vector<SCIP_VAR*> unassigned;    // transformed u_j
    // Facility location: sum_k lambda_ik >= o_i for each warehouse (transformed), with
    // o_i in [0, 1] of cost 0. o_i = 0 leaves it inert; the branching on y_i raises
    // the lower bound of o_i to 1 in the child where warehouse i opens.
    bool location = false;
    vector<SCIP_CONS*> opening;
    vector<SCIP_VAR*> open_var;
    vector<MasterCut> cuts;          // facility location: cover inequalities added at the root
    bool separates = false;          // facility location: the root separates them (Options::master_cuts)
    vector<Column> columns;
    map<pair<int, vector<int>>, int> known;   // index of each column in 'columns'
    int duplicates = 0;              // columns found again by the pricer (not added)
    int fallback_branchings = 0;     // LP solutions with fractional columns but integral x_ij
    int opening_branchings = 0;      // facility location: branchings on y_i
    int early_stops = 0;             // nodes whose column generation stopped early
    int mispricings = 0;             // smoothed pricing rounds that gave no column
    double root_bound = -1e300;      // best lower bound computed by the pricer at the root
    double node_bound = -1e300;      // best lower bound of the pricer at the node it last ran on
    // Re-fixing (Options::refixing): the pairs ruled out for every solution cheaper
    // than the incumbent hold at every node, like branching decisions.
    fixing::Refixer* refixer = nullptr;
    // Solutions of the Lagrangian heuristic found by the re-fixing, as the columns
    // (already in the master) and the unassigned sellers, waiting to be handed to
    // SCIP by the heuristic PendingSolutions.
    struct Pending {
        vector<SCIP_VAR*> columns;
        vector<int> unassigned;
    };
    vector<Pending> pending;
    Solution lagrangian_best;           // best of them (total_cost +infinity if none): the
    Master() { lagrangian_best.total_cost = 1e300; }   // nodes may all be pruned first
    // Node fixing (Options::node_fixing): the duals of the best Lagrangian bound of
    // the node being solved, kept by the pricer for the branching rule.
    long long center_node = -1;
    vector<double> center_pi;
    long long node_fixing_runs = 0;
    long long node_fixed_pairs = 0;
    long long node_reductions = 0;
    long long node_prunings = 0;
};

// Whether column 'col' (sorted sellers) contradicts a decision of 'd': x_ij = 1
// means that the columns of i must contain j and those of the other warehouses
// cannot; x_ij = 0, that the columns of i cannot contain j.
bool violates(const Column& col, SCIP_ConsData& d, int m) {
    if (!d.indexed) {
        for (const AssignmentDecision& a : d.decisions) {
            if (a.force) {
                d.forced_into[a.seller] = a.warehouse;
                d.forced_of[a.warehouse].push_back(a.seller);
            } else {
                d.forbidden.insert((long long)a.seller * m + a.warehouse);
            }
        }
        d.indexed = true;
    }
    for (int j : col.sellers) {
        if (d.forbidden.count((long long)j * m + col.warehouse)) return true;
        auto it = d.forced_into.find(j);
        if (it != d.forced_into.end() && it->second != col.warehouse) return true;
    }
    auto f = d.forced_of.find(col.warehouse);
    if (f != d.forced_of.end()) {
        for (int j : f->second)
            if (!binary_search(col.sellers.begin(), col.sellers.end(), j)) return true;
    }
    return false;
}

SCIP_ConsData* new_consdata(const vector<AssignmentDecision>& decisions, SCIP_NODE* node) {
    SCIP_ConsData* data = new SCIP_ConsData();
    data->decisions = decisions;
    data->node = node;
    return data;
}

// Constraint handler of the branching decisions. Each branching creates one
// constraint per child node; while a constraint is active, its propagation fixes
// to zero the columns that contradict the decision (and u_j if the seller is
// forced), including the columns generated later in other parts of the tree.
class BranchingConshdlr : public scip::ObjConshdlr {
public:
    BranchingConshdlr(SCIP* scip, Master* master)
        : ObjConshdlr(scip, CONSHDLR_NAME, "branching decisions on x_ij", 0, 0, 9999999, -1, 1, 1,
                      0, FALSE, FALSE, TRUE, SCIP_PROPTIMING_BEFORELP, SCIP_PRESOLTIMING_FAST),
          master_(master) {}

    SCIP_DECL_CONSDELETE(scip_delete) override {
        delete *consdata;
        *consdata = nullptr;
        return SCIP_OKAY;
    }

    SCIP_DECL_CONSTRANS(scip_trans) override {
        SCIP_ConsData* data = new SCIP_ConsData(*SCIPconsGetData(sourcecons));
        SCIP_CALL(SCIPcreateCons(scip, targetcons, SCIPconsGetName(sourcecons), conshdlr, data,
                                 SCIPconsIsInitial(sourcecons), SCIPconsIsSeparated(sourcecons),
                                 SCIPconsIsEnforced(sourcecons), SCIPconsIsChecked(sourcecons),
                                 SCIPconsIsPropagated(sourcecons), SCIPconsIsLocal(sourcecons),
                                 SCIPconsIsModifiable(sourcecons), SCIPconsIsDynamic(sourcecons),
                                 SCIPconsIsRemovable(sourcecons), SCIPconsIsStickingAtNode(sourcecons)));
        return SCIP_OKAY;
    }

    // The decisions hold in every solution of the subtree because propagation
    // fixes the contradicting columns, so enforcement and checking accept.
    SCIP_DECL_CONSENFOLP(scip_enfolp) override { *result = SCIP_FEASIBLE; return SCIP_OKAY; }
    SCIP_DECL_CONSENFOPS(scip_enfops) override { *result = SCIP_FEASIBLE; return SCIP_OKAY; }
    SCIP_DECL_CONSCHECK(scip_check) override { *result = SCIP_FEASIBLE; return SCIP_OKAY; }
    SCIP_DECL_CONSLOCK(scip_lock) override { return SCIP_OKAY; }

    SCIP_DECL_CONSACTIVE(scip_active) override {
        SCIP_ConsData* data = SCIPconsGetData(cons);
        if (data->propagated_columns < (int)master_->columns.size()) {
            data->propagated = false;
            SCIP_CALL(SCIPrepropagateNode(scip, data->node));
        }
        return SCIP_OKAY;
    }

    SCIP_DECL_CONSDEACTIVE(scip_deactive) override {
        SCIP_ConsData* data = SCIPconsGetData(cons);
        if (data->propagated) data->propagated_columns = master_->columns.size();
        return SCIP_OKAY;
    }

    SCIP_DECL_CONSPROP(scip_prop) override {
        *result = SCIP_DIDNOTFIND;
        int m = master_->inst->warehouses.size();
        for (int c = 0; c < nconss; c++) {
            SCIP_ConsData* data = SCIPconsGetData(conss[c]);
            if (data->propagated) continue;
            for (const AssignmentDecision& a : data->decisions) {
                if (!a.force) continue;
                SCIP_Bool infeasible, fixed;
                SCIP_CALL(SCIPfixVar(scip, master_->unassigned[a.seller], 0.0, &infeasible, &fixed));
                if (infeasible) { *result = SCIP_CUTOFF; return SCIP_OKAY; }
                if (fixed) *result = SCIP_REDUCEDDOM;
            }
            for (int k = data->propagated_columns; k < (int)master_->columns.size(); k++) {
                const Column& col = master_->columns[k];
                if (SCIPvarGetUbLocal(col.var) < 0.5 || !violates(col, *data, m)) continue;
                SCIP_Bool infeasible, fixed;
                SCIP_CALL(SCIPfixVar(scip, col.var, 0.0, &infeasible, &fixed));
                if (infeasible) { *result = SCIP_CUTOFF; return SCIP_OKAY; }
                if (fixed) *result = SCIP_REDUCEDDOM;
            }
            data->propagated_columns = master_->columns.size();
            data->propagated = true;
        }
        return SCIP_OKAY;
    }

private:
    Master* master_;
};

// Decisions active at the current node.
vector<AssignmentDecision> active_decisions(SCIP* scip) {
    vector<AssignmentDecision> decisions;
    SCIP_CONSHDLR* conshdlr = SCIPfindConshdlr(scip, CONSHDLR_NAME);
    SCIP_CONS** conss = SCIPconshdlrGetConss(conshdlr);
    int nactive = SCIPconshdlrGetNActiveConss(conshdlr);
    for (int c = 0; c < nactive; c++) {
        const SCIP_ConsData* data = SCIPconsGetData(conss[c]);
        decisions.insert(decisions.end(), data->decisions.begin(), data->decisions.end());
    }
    return decisions;
}

// Best column of a warehouse for some dual values, with its reduced cost.
struct Candidate {
    int warehouse;
    vector<int> sellers;
    double reduced_cost;
};

// Branching decisions of the current node: sellers forbidden in each warehouse,
// sellers forced into it, and sellers forced somewhere (whose u_j is 0).
struct Decisions {
    vector<vector<bool>> forbidden;
    vector<vector<int>> forced;
    vector<bool> assigned;
    vector<bool> open;   // facility location: warehouses that must serve some seller
    const fixing::Refixer* refixer = nullptr;   // fixings of the re-fixing, if any
    bool conflict = false;   // the branching decisions contradict the fixings
    // Facility location, the duals sigma_c <= 0 of the cuts of the master: they move
    // the profit of seller j in warehouse i by cut_seller[i][j] and the fixed cost
    // of i by cut_fixed[i]; cut_constant = sum_c sigma_c rhs_c (empty without cuts).
    vector<vector<double>> cut_seller;
    vector<double> cut_fixed;
    double cut_constant = 0;
    double seller_shift(int i, int j) const { return cut_seller.empty() ? 0.0 : cut_seller[i][j]; }
    double fixed_shift(int i) const { return cut_fixed.empty() ? 0.0 : cut_fixed[i]; }
};

// The decisions of the node, and the duals of the cuts of the master (LP duals, or
// Farkas multipliers in Farkas pricing).
Decisions read_decisions(SCIP* scip, const Master& master, bool farkas = false) {
    const Instance& inst = *master.inst;
    int n = inst.sellers.size();
    int m = inst.warehouses.size();
    Decisions d;
    d.forbidden.assign(m, vector<bool>(n, false));
    d.forced.assign(m, {});
    d.assigned.assign(n, false);
    d.open.assign(m, false);
    if (master.location)
        for (int i = 0; i < m; i++) d.open[i] = SCIPvarGetLbLocal(master.open_var[i]) > 0.5;
    vector<int> forced_into(n, -1);
    for (const AssignmentDecision& c : active_decisions(scip)) {
        if (c.force) {
            d.forced[c.warehouse].push_back(c.seller);
            d.assigned[c.seller] = true;
            forced_into[c.seller] = c.warehouse;
            for (int i = 0; i < m; i++) {
                if (i != c.warehouse) d.forbidden[i][c.seller] = true;
            }
        } else {
            d.forbidden[c.warehouse][c.seller] = true;
        }
    }
    const fixing::Refixer* refixer = master.refixer;
    if (refixer != nullptr) {
        d.refixer = refixer;
        for (int j = 0; j < n; j++) {
            int f = refixer->forced(j);
            if (forced_into[j] >= 0 && refixer->ruled_out(j, forced_into[j])) d.conflict = true;
            if (f >= 0 && forced_into[j] < 0 && d.forbidden[f][j]) d.conflict = true;   // branching x_fj = 0
            if (f >= 0 && forced_into[j] < 0) {
                d.forced[f].push_back(j);
                d.assigned[j] = true;
            }
            for (int i = 0; i < m; i++) {
                if (refixer->ruled_out(j, i)) d.forbidden[i][j] = true;
            }
        }
    }
    if (!master.cuts.empty()) {
        d.cut_seller.assign(m, vector<double>(n, 0.0));
        d.cut_fixed.assign(m, 0.0);
        for (const MasterCut& cut : master.cuts) {
            if (!SCIProwIsInLP(cut.row)) continue;
            double sigma = farkas ? SCIProwGetDualfarkas(cut.row) : min(0.0, SCIProwGetDualsol(cut.row));
            if (sigma == 0) continue;
            if (!farkas) d.cut_constant += sigma * cut.rhs;
            for (int i : cut.group) {
                for (int j = 0; j < n; j++)
                    if (cut.seller_in[j]) d.cut_seller[i][j] += sigma;
                if (cut.complemented[i]) d.cut_fixed[i] += sigma;
            }
        }
    }
    return d;
}

// Column of minimum reduced cost of warehouse i under the decisions of the node,
// with one more seller forbidden ('also_forbidden') or forced ('also_forced') if
// given; the column may be empty. With a fixed cost f_i (facility location) a
// column with sellers costs f_i more, so without forced sellers the empty column
// wins unless the knapsack pays for it. A warehouse that must open (branching on
// y_i) gets the best nonempty column. Returns false if the forced sellers do not
// fit, or if a warehouse that must open has no seller left. In Farkas pricing the
// costs are replaced by zero.
bool best_column(const Instance& inst, int i, const vector<double>& pi, const vector<double>& mu,
                 const Decisions& d, bool farkas, Candidate& out, int also_forbidden = -1,
                 int also_forced = -1) {
    int n = inst.sellers.size();
    int capacity = inst.warehouses[i].capacity;
    vector<int> forced = d.forced[i];
    if (also_forced >= 0) forced.push_back(also_forced);
    double forced_profit = 0;
    vector<bool> skip(n, false);
    for (int j : forced) {
        if (d.refixer != nullptr && d.refixer->ruled_out(j, i)) return false;
        capacity -= inst.demand(j, i);
        forced_profit += pi[j] + d.seller_shift(i, j) - (farkas ? 0.0 : inst.cost[j][i]);
        skip[j] = true;
    }
    if (capacity < 0) return false;
    vector<double> profit(n);
    vector<int> weight(n);
    for (int j = 0; j < n; j++) {
        bool excluded = skip[j] || d.forbidden[i][j] || j == also_forbidden;
        profit[j] = excluded ? 0.0 : pi[j] + d.seller_shift(i, j) - (farkas ? 0.0 : inst.cost[j][i]);
        weight[j] = inst.demand(j, i);
    }
    vector<int> chosen;
    double value = forced_profit + knapsack::solve(profit, weight, capacity, chosen);
    bool open = d.open[i];
    if (open && forced.empty() && chosen.empty()) {
        // no seller pays for itself: the best single seller that is allowed and fits
        int single = -1;
        for (int j = 0; j < n; j++) {
            if (skip[j] || d.forbidden[i][j] || j == also_forbidden || weight[j] > capacity) continue;
            double p = pi[j] + d.seller_shift(i, j) - (farkas ? 0.0 : inst.cost[j][i]);
            if (single < 0 || p > value) {
                single = j;
                value = p;
            }
        }
        if (single < 0) return false;
        chosen.push_back(single);
    }
    out.warehouse = i;
    out.sellers = forced;
    out.sellers.insert(out.sellers.end(), chosen.begin(), chosen.end());
    sort(out.sellers.begin(), out.sellers.end());
    double f = (farkas ? 0.0 : inst.warehouses[i].fixed_cost) + d.fixed_shift(i);
    if (f != 0) {
        if (!open && forced.empty() && value <= f) {
            out.sellers.clear();   // the warehouse stays closed
            value = 0;
        } else {
            value -= f;
        }
    }
    out.reduced_cost = -value - mu[i];
    return true;
}

double reduced_cost(const Instance& inst, const Candidate& c, const vector<double>& pi, const vector<double>& mu,
                    const Decisions& d) {
    int i = c.warehouse;
    double rc = -mu[i] + (c.sellers.empty() ? 0.0 : inst.warehouses[i].fixed_cost + d.fixed_shift(i));
    for (int j : c.sellers) rc += inst.cost[j][i] - pi[j] - d.seller_shift(i, j);
    return rc;
}

// Lagrangian bound of the node for duals (pi, mu), from the minimum reduced cost of
// each warehouse:
//   sum_j pi_j + sum_i (min(0, mu_i) + min(0, rc_i)) + sum_{j not forced} min(0, penalty - pi_j).
// For mu_i <= 0 the term of warehouse i is min(mu_i, value of its best column). In
// facility location the term is min(0, mu_i + rc_i), the value of the best column
// or of keeping i closed, which keeps the convexity and opening rows of i in the
// relaxation: with the opening dual mu_i can be positive, and when the best column
// is the empty set (rc_i = -mu_i) the first form would lose mu_i. A warehouse that
// must open takes its best column, mu_i + rc_i.
double lagrangian_bound(const Instance& inst, const vector<double>& pi, const vector<double>& mu,
                        const vector<Candidate>& candidates, const Decisions& d) {
    double bound = 0;
    for (int j = 0; j < (int)pi.size(); j++) bound += pi[j] + (d.assigned[j] ? 0.0 : min(0.0, inst.penalty - pi[j]));
    bool location = inst.has_fixed_costs();
    vector<bool> seen(mu.size(), false);
    for (const Candidate& c : candidates) {
        int i = c.warehouse;
        seen[i] = true;
        if (d.open[i]) bound += c.reduced_cost + mu[i];
        else if (location) bound += min(0.0, c.reduced_cost + mu[i]);
        else bound += min(0.0, mu[i]) + min(0.0, c.reduced_cost);
    }
    for (int i = 0; i < (int)mu.size(); i++)
        if (!seen[i]) bound += min(0.0, mu[i]);
    return bound + d.cut_constant;
}

// Pure Lagrangian bound of the node, for the node fixing: the assignment
// constraints relaxed with pi alone, each warehouse choosing its best feasible set
// with its forced sellers (the empty set allowed only without them):
//   sum_j pi_j + sum_{j not forced} min(0, penalty - pi_j) - sum_i value_i,
// where value_i = -(rc_i + mu_i) is the profit of the best column of i. For any
// mu <= 0, mu_i + min(0, rc_i) = min(mu_i, -value_i) <= -value_i, so this bound is
// never below lagrangian_bound, and both meet when the column generation converges.
// Returns -infinity if a warehouse has no column (its forced sellers do not fit).
double pure_bound(const Instance& inst, const vector<double>& pi, const vector<double>& mu,
                  const vector<Candidate>& candidates, const Decisions& d) {
    if (candidates.size() != inst.warehouses.size()) return -1e300;
    double bound = 0;
    for (int j = 0; j < (int)pi.size(); j++) bound += pi[j] + (d.assigned[j] ? 0.0 : min(0.0, inst.penalty - pi[j]));
    for (const Candidate& c : candidates) bound += c.reduced_cost + mu[c.warehouse];
    return bound + d.cut_constant;
}

// Lagrangian variable fixing at a node (Options::node_fixing). Relaxing the
// assignment constraints with multipliers pi under the decisions of the node, each
// warehouse chooses a feasible set that contains its forced sellers:
//   L = sum_j pi_j + sum_{j not forced} min(0, penalty - pi_j)
//       - sum_i (sum_{j forced into i} (pi_j - c_ij) + KP_i),
// with KP_i the knapsack of the free sellers of i in the capacity they leave
// (unlike lagrangian_bound, a warehouse with forced sellers cannot stay empty, and
// the convexity duals are not needed). When x_ij is fixed only the knapsacks change:
// with x_ij = 1, j is forced into the knapsack of i, leaves the other knapsacks and
// loses its term min(0, penalty - pi_j); with x_ij = 0, it leaves the knapsack of
// i. A forward and a backward dynamic program per warehouse (as in
// fixing::penalties) give the knapsack with each seller forced in or out in the
// time of a single knapsack. A pair whose bound with x_ij = 1 exceeds 'threshold'
// is forbidden in the subtree, one whose bound with x_ij = 0 does is forced.
// Returns false when the node itself can be pruned: its bound exceeds the
// threshold, both values of some x_ij do, a seller would be forced into two
// warehouses, or the forced sellers do not fit.
bool node_fixings(const Instance& inst, const vector<double>& pi, const Decisions& d, double threshold,
                  vector<AssignmentDecision>& out) {
    const double INF = numeric_limits<double>::infinity();
    int n = inst.sellers.size();
    int m = inst.warehouses.size();
    // base[i]: term of warehouse i in L; in[i][j] and out_of[i][j]: the same with j
    // forced in or out
    vector<double> base(m);
    vector<vector<double>> in(m), out_of(m);
    vector<vector<char>> free_at(m, vector<char>(n, 0));
    vector<double> F, G;
    vector<char> forced_here(n);
    for (int i = 0; i < m; i++) {
        int capacity = inst.warehouses[i].capacity;
        double forced_profit = 0;
        fill(forced_here.begin(), forced_here.end(), 0);
        for (int j : d.forced[i]) {
            capacity -= inst.demand(j, i);
            forced_profit += pi[j] - inst.cost[j][i];
            forced_here[j] = 1;
        }
        if (capacity < 0) return false;
        // term of warehouse i in L for a knapsack value; with a fixed cost the
        // warehouse opens only if the value pays for it, unless a seller is forced in
        double f = inst.warehouses[i].fixed_cost;
        bool must_open = !d.forced[i].empty() || d.open[i];
        auto term = [&](double knapsack_value, bool open = false) {
            double v = forced_profit + knapsack_value - f;
            return -(f == 0 || open || must_open ? v : max(0.0, v));
        };
        int width = capacity + 1;
        vector<int> items;   // free sellers that fit, with positive profit
        for (int j = 0; j < n; j++) {
            if (forced_here[j] || d.forbidden[i][j] || inst.demand(j, i) > capacity) continue;
            free_at[i][j] = 1;
            if (pi[j] - inst.cost[j][i] > 0) items.push_back(j);
        }
        int k = items.size();
        F.assign((size_t)(k + 1) * width, 0.0);
        G.assign((size_t)(k + 1) * width, 0.0);
        for (int t = 0; t < k; t++) {
            int w = inst.demand(items[t], i);
            double p = pi[items[t]] - inst.cost[items[t]][i];
            const double* prev = &F[(size_t)t * width];
            double* next = &F[(size_t)(t + 1) * width];
            for (int c = 0; c <= capacity; c++) next[c] = (c >= w) ? max(prev[c], prev[c - w] + p) : prev[c];
        }
        for (int t = k - 1; t >= 0; t--) {
            int w = inst.demand(items[t], i);
            double p = pi[items[t]] - inst.cost[items[t]][i];
            const double* prev = &G[(size_t)(t + 1) * width];
            double* next = &G[(size_t)t * width];
            for (int c = 0; c <= capacity; c++) next[c] = (c >= w) ? max(prev[c], prev[c - w] + p) : prev[c];
        }
        double best = F[(size_t)k * width + capacity];
        base[i] = term(best);
        in[i].assign(n, INF);
        out_of[i].assign(n, base[i]);
        vector<char> is_item(n, 0);
        for (int t = 0; t < k; t++) {
            int j = items[t];
            is_item[j] = 1;
            int w = inst.demand(j, i);
            const double* before = &F[(size_t)t * width];
            const double* after = &G[(size_t)(t + 1) * width];
            double without = -INF, with = -INF;
            for (int c = 0; c <= capacity; c++) without = max(without, before[c] + after[capacity - c]);
            for (int c = 0; c <= capacity - w; c++) with = max(with, before[c] + after[capacity - w - c]);
            out_of[i][j] = term(without);
            in[i][j] = term(pi[j] - inst.cost[j][i] + with, true);
        }
        for (int j = 0; j < n; j++) {
            if (!free_at[i][j] || is_item[j]) continue;   // not in any optimal solution: out = base
            in[i][j] = term(pi[j] - inst.cost[j][i] + F[(size_t)k * width + capacity - inst.demand(j, i)], true);
        }
    }
    double bound = 0;
    for (int j = 0; j < n; j++) bound += pi[j] + (d.assigned[j] ? 0.0 : min(0.0, inst.penalty - pi[j]));
    for (int i = 0; i < m; i++) bound += base[i];
    if (bound > threshold) return false;
    vector<double> leave(n, 0.0);   // gain of the bound when j leaves every knapsack
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
            if (free_at[i][j]) leave[j] += out_of[i][j] - base[i];
    vector<int> forced_to(n, -1);
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < m; i++) {
            if (!free_at[i][j]) continue;
            double loss_out = out_of[i][j] - base[i];
            double with = bound + (in[i][j] - base[i]) + (leave[j] - loss_out)
                        - (d.assigned[j] ? 0.0 : min(0.0, inst.penalty - pi[j]));
            double without = bound + loss_out;
            bool not_one = with > threshold;
            bool not_zero = without > threshold;
            if (not_one && not_zero) return false;
            if (not_one) {
                out.push_back({i, j, false});
            } else if (not_zero) {
                if (forced_to[j] >= 0) return false;   // forced into two warehouses
                forced_to[j] = i;
                out.push_back({i, j, true});
            }
        }
    }
    return true;
}

// Whether some x_ij = sum of the columns of warehouse i that contain j is
// fractional in the current LP solution (and the values x_ij in 'x').
bool fractional_assignment(SCIP* scip, const Master& master, unordered_map<long long, double>& x) {
    int m = master.inst->warehouses.size();
    x.clear();
    for (const Column& col : master.columns) {
        double value = SCIPgetSolVal(scip, nullptr, col.var);
        if (value < 1e-9) continue;
        for (int j : col.sellers) x[(long long)j * m + col.warehouse] += value;
    }
    for (const auto& [key, value] : x) {
        if (!SCIPisFeasIntegral(scip, value)) return true;
    }
    return false;
}

// Dual of each warehouse in the reduced cost of its columns: the convexity
// constraint (<= 0 up to rounding) plus, in facility location, the row
// sum_k lambda_ik >= o_i (>= 0), which binds where the branching opened i.
void convexity_duals(SCIP* scip, const Master& master, bool farkas, vector<double>& mu) {
    for (int i = 0; i < (int)mu.size(); i++) {
        if (farkas) {
            mu[i] = SCIPgetDualfarkasLinear(scip, master.convexity[i]);
            if (master.location) mu[i] += SCIPgetDualfarkasLinear(scip, master.opening[i]);
        } else {
            mu[i] = min(0.0, SCIPgetDualsolLinear(scip, master.convexity[i]));
            if (master.location) mu[i] += max(0.0, SCIPgetDualsolLinear(scip, master.opening[i]));
        }
    }
}

// Pricer: for each warehouse i, the column of minimum reduced cost
//   sum_{j in p} (c_ij - pi_j) - mu_i
// is a 0-1 knapsack with profits pi_j - c_ij (pi: duals of the assignment
// constraints, mu: dual of the convexity constraint). The branching decisions of
// the node remove sellers from the knapsack or force them into it. In Farkas
// pricing (infeasible master LP) the costs are replaced by zero and the duals by
// the Farkas multipliers.
//
// The pricing is stabilized by dual smoothing (Wentges): it prices with
// alpha * center + (1 - alpha) * (LP duals), where the center is the dual vector
// with the best Lagrangian bound found at the node, and adds the columns with
// negative reduced cost for the LP duals. When the smoothed duals give none
// (mispricing), the k-th consecutive try uses alpha_k = max(0, 1 - k (1 - alpha)),
// down to the LP duals, as in the scheme of Pessoa, Sadykov, Uchoa and Vanderbeck
// (2018), so the column generation ends only when no column has negative reduced
// cost for the LP duals. With automatic smoothing, alpha also adapts after every
// round: the subgradient g of the Lagrangian function at the smoothed point tells
// whether moving towards the LP duals improves the bound; if g points towards them
// (g . (LP duals - center) > 0), alpha decreases by 0.1, otherwise it moves 10% of
// the way towards 1 (these constants are ours). Every pricing round also gives
// the Lagrangian bound of the node (see lagrangian_bound).
class KnapsackPricer : public scip::ObjPricer {
public:
    KnapsackPricer(SCIP* scip, Master* master)
        : ObjPricer(scip, "knapsack", "one 0-1 knapsack per warehouse", 0, TRUE), master_(master) {}

    // Initial center of the root: the multipliers of the subgradient method, with
    // the convexity duals that make every reduced cost nonnegative,
    // mu_i = -KP_i(pi). Their Lagrangian bound is the bound of the subgradient, so
    // the root bound starts there instead of at the poor bound of the first LP
    // duals, and the smoothing starts from duals close to the optimal ones.
    void set_root_center(const vector<double>& pi, const vector<double>& mu, double bound) {
        root_pi_ = pi;
        root_mu_ = mu;
        root_center_bound_ = bound;
    }

    double alpha() const { return alpha_; }

    SCIP_DECL_PRICERREDCOST(scip_redcost) override {
        const Instance& inst = *master_->inst;
        const Options& options = *master_->options;
        if (options.stop != nullptr && options.stop->load()) {
            SCIP_CALL(SCIPinterruptSolve(scip));   // another thread asked to stop
            *result = SCIP_DIDNOTRUN;
            return SCIP_OKAY;
        }
        int n = inst.sellers.size();
        int m = inst.warehouses.size();
        vector<double> pi(n), mu(m);
        for (int j = 0; j < n; j++) pi[j] = SCIPgetDualsolLinear(scip, master_->assignment[j]);
        convexity_duals(scip, *master_, false, mu);
        if (master_->refixer != nullptr) SCIP_CALL(refix(scip));
        Decisions decisions = read_decisions(scip, *master_);
        if (decisions.conflict || (master_->refixer != nullptr && master_->refixer->no_improving_solution())) {
            // no solution of this node is cheaper than the incumbent: the node is pruned
            *lowerbound = SCIPgetPrimalbound(scip);
            *result = SCIP_SUCCESS;
            return SCIP_OKAY;
        }

        // new cuts in the master change its LP: the stall window starts again
        if (master_->cuts.size() != cuts_seen_) {
            cuts_seen_ = master_->cuts.size();
            history_.clear();
        }
        long long node = SCIPnodeGetNumber(SCIPgetCurrentNode(scip));
        if (node != center_node_) {
            center_node_ = node;
            has_center_ = false;
            best_bound_ = -1e300;
            best_pure_ = -1e300;
            history_.clear();
            if (SCIPgetDepth(scip) == 0 && !root_pi_.empty()) {
                center_pi_ = root_pi_;
                center_mu_ = root_mu_;
                best_bound_ = root_center_bound_;
                has_center_ = true;
                if (options.node_fixing) {
                    best_pure_ = root_center_bound_;   // the subgradient bound is a pure Lagrangian bound
                    master_->center_node = node;
                    master_->center_pi = root_pi_;
                }
            }
        }
        int added = 0;
        if (has_center_ && alpha_ > 0) {
            for (int k = 0;; k++) {
                double a = k == 0 ? alpha_ : max(0.0, 1.0 - k * (1.0 - alpha_));
                if (a <= 0) break;
                vector<double> pi_s(n), mu_s(m);
                for (int j = 0; j < n; j++) pi_s[j] = a * center_pi_[j] + (1 - a) * pi[j];
                for (int i = 0; i < m; i++) mu_s[i] = a * center_mu_[i] + (1 - a) * mu[i];
                vector<Candidate> candidates = all_columns(pi_s, mu_s, decisions);
                if (k == 0 && options.automatic_smoothing) adapt_alpha(pi, mu, pi_s, candidates, decisions);
                update_center(pi_s, mu_s, candidates, decisions);
                for (const Candidate& c : candidates) {
                    if (SCIPisDualfeasNegative(scip, reduced_cost(inst, c, pi, mu, decisions))) {
                        SCIP_CALL(add_if_new(scip, c));
                        added++;
                    }
                }
                if (added > 0) break;
                master_->mispricings++;
                if (!options.automatic_smoothing) break;   // fixed alpha: one try, then the LP duals
            }
        }
        if (added == 0 || options.extra_columns) {
            vector<Candidate> candidates = all_columns(pi, mu, decisions);
            update_center(pi, mu, candidates, decisions);
            for (const Candidate& c : candidates) {
                if (!SCIPisDualfeasNegative(scip, c.reduced_cost)) continue;
                SCIP_CALL(add_if_new(scip, c));
                added++;
                if (!options.extra_columns) continue;
                // second column: without the least profitable free seller of this one
                int weakest = -1;
                double weakest_profit = 1e300;
                for (int j : c.sellers) {
                    bool is_forced = find(decisions.forced[c.warehouse].begin(), decisions.forced[c.warehouse].end(), j)
                                   != decisions.forced[c.warehouse].end();
                    double profit = pi[j] - inst.cost[j][c.warehouse];
                    if (!is_forced && profit < weakest_profit) {
                        weakest_profit = profit;
                        weakest = j;
                    }
                }
                Candidate second;
                if (weakest >= 0 && best_column(inst, c.warehouse, pi, mu, decisions, false, second, weakest)
                    && SCIPisDualfeasNegative(scip, second.reduced_cost)) {
                    SCIP_CALL(add_if_new(scip, second));
                }
            }
        }
        *lowerbound = best_bound_;
        master_->node_bound = best_bound_;
        if (SCIPgetDepth(scip) == 0) master_->root_bound = max(master_->root_bound, best_bound_);
        history_.push_back(best_bound_);
        *stopearly = FALSE;
        if (options.early_termination && added > 0 && stop_early(scip)) {
            *stopearly = TRUE;
            master_->early_stops++;
        }
        *result = SCIP_SUCCESS;
        return SCIP_OKAY;
    }

    SCIP_DECL_PRICERFARKAS(scip_farkas) override {
        const Instance& inst = *master_->inst;
        int n = inst.sellers.size();
        int m = inst.warehouses.size();
        vector<double> pi(n), mu(m);
        for (int j = 0; j < n; j++) pi[j] = SCIPgetDualfarkasLinear(scip, master_->assignment[j]);
        convexity_duals(scip, *master_, true, mu);
        if (master_->refixer != nullptr) SCIP_CALL(refix(scip));
        Decisions decisions = read_decisions(scip, *master_, true);
        if (decisions.conflict || (master_->refixer != nullptr && master_->refixer->no_improving_solution())) {
            *result = SCIP_SUCCESS;   // no columns: the infeasible node is pruned
            return SCIP_OKAY;
        }
        for (int i = 0; i < m; i++) {
            Candidate c;
            if (best_column(inst, i, pi, mu, decisions, true, c) && SCIPisDualfeasNegative(scip, c.reduced_cost))
                SCIP_CALL(add_if_new(scip, c));
        }
        *result = SCIP_SUCCESS;
        return SCIP_OKAY;
    }

private:
    Master* master_;
    double alpha_ = 0.8;
    long long center_node_ = -1;
    bool has_center_ = false;
    double best_bound_ = -1e300;
    double best_pure_ = -1e300;       // best pure Lagrangian bound of the node (pure_bound)
    vector<double> center_pi_, center_mu_;
    vector<double> root_pi_, root_mu_;
    double root_center_bound_ = -1e300;
    vector<double> history_;          // bound of the node after each round
    size_t cuts_seen_ = 0;            // cuts of the master at the last round

    vector<Candidate> all_columns(const vector<double>& pi, const vector<double>& mu, const Decisions& d) const {
        vector<Candidate> candidates;
        for (int i = 0; i < (int)master_->inst->warehouses.size(); i++) {
            Candidate c;
            if (best_column(*master_->inst, i, pi, mu, d, false, c)) candidates.push_back(c);
        }
        return candidates;
    }

    // The duals become the new center if their Lagrangian bound improves. The pure
    // Lagrangian bound of the same duals (see pure_bound) is kept apart, with its
    // multipliers for the node fixing.
    void update_center(const vector<double>& pi, const vector<double>& mu, const vector<Candidate>& candidates,
                       const Decisions& d) {
        double bound = lagrangian_bound(*master_->inst, pi, mu, candidates, d);
        if (bound > best_bound_) {
            best_bound_ = bound;
            center_pi_ = pi;
            center_mu_ = mu;
            has_center_ = true;
        }
        if (master_->options->node_fixing) {
            double pure = pure_bound(*master_->inst, pi, mu, candidates, d);
            if (pure > best_pure_) {
                best_pure_ = pure;
                master_->center_node = center_node_;
                master_->center_pi = pi;
            }
        }
    }

    // Subgradient of the Lagrangian function at the smoothed point, against the
    // direction from the center to the LP duals.
    void adapt_alpha(const vector<double>& pi, const vector<double>& mu, const vector<double>& pi_s,
                     const vector<Candidate>& candidates, const Decisions& d) {
        const Instance& inst = *master_->inst;
        int n = inst.sellers.size();
        vector<double> g(n, 1.0);
        for (int j = 0; j < n; j++) {
            if (!d.assigned[j] && inst.penalty - pi_s[j] < 0) g[j] -= 1.0;
        }
        double product = 0;
        for (const Candidate& c : candidates) {
            bool chosen = c.reduced_cost < 0;
            if (chosen) for (int j : c.sellers) g[j] -= 1.0;
            double g_mu = 1.0 - (chosen ? 1.0 : 0.0);
            product += g_mu * (mu[c.warehouse] - center_mu_[c.warehouse]);
        }
        for (int j = 0; j < n; j++) product += g[j] * (pi[j] - center_pi_[j]);
        if (product > 0) alpha_ = max(0.0, alpha_ - 0.1);
        else alpha_ = min(0.99, alpha_ + 0.1 * (1.0 - alpha_));
    }

    // Early branching: more columns cannot raise the integer bound of the node, or
    // the bound has not improved for a number of rounds (100 at the root, 20 below);
    // only when some x_ij is fractional, so that the node can be branched on, and
    // never at the root of facility location with cuts in the master.
    bool stop_early(SCIP* scip) const {
        // facility location with cuts: the root converges in full, since the cuts of
        // the master are separated from its LP solution
        if (master_->separates && SCIPgetDepth(scip) == 0) return false;
        double lp = SCIPgetLPObjval(scip);
        double bound = best_bound_;
        bool stop = master_->integral && ceil(bound - 1e-6) >= ceil(lp - 1e-6);
        int window = SCIPgetDepth(scip) == 0 ? 100 : 20;
        int rounds = history_.size();
        if (rounds > window && bound - history_[rounds - 1 - window] <= 1e-6 * max(1.0, fabs(bound)))
            stop = true;
        if (!stop) return false;
        unordered_map<long long, double> x;
        return fractional_assignment(scip, *master_, x);
    }

    // Updates the re-fixing with the incumbent; an improving solution of the
    // Lagrangian heuristic gets its columns and waits for PendingSolutions.
    SCIP_RETCODE refix(SCIP* scip) {
        double ub = SCIPgetPrimalbound(scip);
        if (SCIPisInfinity(scip, ub)) return SCIP_OKAY;
        Solution best;
        master_->refixer->update(ub, best);
        if (best.total_cost >= ub - 1e-9) return SCIP_OKAY;
        const Instance& inst = *master_->inst;
        Master::Pending pending;
        for (int i = 0; i < (int)inst.warehouses.size(); i++) {
            vector<int> sellers = best.sellers_per_warehouse[i];
            if (sellers.empty()) continue;
            sort(sellers.begin(), sellers.end());
            auto it = master_->known.find({i, sellers});
            if (it == master_->known.end()) {
                master_->known.emplace(make_pair(i, sellers), (int)master_->columns.size());
                SCIP_CALL(add_column(scip, i, sellers));
                pending.columns.push_back(master_->columns.back().var);
            } else {
                pending.columns.push_back(master_->columns[it->second].var);
            }
        }
        for (int j = 0; j < (int)inst.sellers.size(); j++) {
            if (best.assigned_warehouse[j] < 0) pending.unassigned.push_back(j);
        }
        master_->pending.push_back(pending);
        if (best.total_cost < master_->lagrangian_best.total_cost) master_->lagrangian_best = best;
        return SCIP_OKAY;
    }

    SCIP_RETCODE add_if_new(SCIP* scip, const Candidate& c) {
        if (c.sellers.empty()) return SCIP_OKAY;
        if (!master_->known.emplace(make_pair(c.warehouse, c.sellers), (int)master_->columns.size()).second) {
            master_->duplicates++;   // already in the problem: SCIP prices it in if it left the LP
            return SCIP_OKAY;
        }
        return add_column(scip, c.warehouse, c.sellers);
    }

    SCIP_RETCODE add_column(SCIP* scip, int i, const vector<int>& sellers) {
        const Instance& inst = *master_->inst;
        double cost = sellers.empty() ? 0.0 : inst.warehouses[i].fixed_cost;
        for (int j : sellers) cost += inst.cost[j][i];
        string name = "col_" + to_string(master_->columns.size());
        SCIP_VAR* var;
        // Removable only with column aging: SCIP keeps the variable in the problem
        // and its own pricing of the problem variables brings it back to the LP.
        SCIP_CALL(SCIPcreateVar(scip, &var, name.c_str(), 0.0, 1.0, cost, SCIP_VARTYPE_BINARY,
                                TRUE, master_->options->column_aging, nullptr, nullptr, nullptr, nullptr, nullptr));
        // The bound lambda <= 1 is implied by the convexity constraint. Making it lazy
        // keeps it out of the LP: otherwise a column at its upper bound could have a
        // negative reduced cost, the pricer would find it again and the column
        // generation could stop before the LP is optimal.
        SCIP_CALL(SCIPchgVarUbLazy(scip, var, 1.0));
        SCIP_CALL(SCIPaddPricedVar(scip, var, 1.0));
        for (int j : sellers) SCIP_CALL(SCIPaddCoefLinear(scip, master_->assignment[j], var, 1.0));
        SCIP_CALL(SCIPaddCoefLinear(scip, master_->convexity[i], var, 1.0));
        if (master_->location) SCIP_CALL(SCIPaddCoefLinear(scip, master_->opening[i], var, 1.0));
        for (const MasterCut& cut : master_->cuts) {
            int coefficient = cut_coefficient(cut, i, sellers);
            if (coefficient != 0) SCIP_CALL(SCIPaddVarToRow(scip, cut.row, var, coefficient));
        }
        master_->columns.push_back({i, sellers, var});
        SCIP_CALL(SCIPreleaseVar(scip, &var));
        return SCIP_OKAY;
    }
};

// Branching on x_ij = sum of the columns of warehouse i that contain seller j,
// with the children x_ij = 0 and x_ij = 1 (in facility location, after the
// branching on the opening of the warehouses, y_i = sum of the columns of i). Without strong branching it picks the
// most fractional x_ij. With it, it evaluates the 10 most fractional ones by the
// Lagrangian bounds of their children for the current LP duals: the child
// x_ij = 0 changes the knapsack of warehouse i (j forbidden), the child x_ij = 1
// forces j into that knapsack, forbids it in the knapsacks that contained it and
// drops its u_j. It picks the largest product of the two bound improvements and
// hands the bounds to the children.
class AssignmentBranchrule : public scip::ObjBranchrule {
public:
    AssignmentBranchrule(SCIP* scip, Master* master)
        : ObjBranchrule(scip, "assignment", "branching on x_ij", 50000, -1, 1.0), master_(master) {}

    SCIP_DECL_BRANCHEXECLP(scip_execlp) override {
        const Instance& inst = *master_->inst;
        int n = inst.sellers.size();
        int m = inst.warehouses.size();
        // node fixing: prune the node, or re-solve it with the fixings that change its
        // LP solution in a single child, or add the fixings to both children
        vector<AssignmentDecision> fixings;
        if (master_->options->node_fixing) {
            SCIP_RESULT outcome = SCIP_DIDNOTRUN;
            SCIP_CALL(fix_node(scip, fixings, outcome));
            if (outcome != SCIP_DIDNOTRUN) {
                *result = outcome;
                return SCIP_OKAY;
            }
        }
        // facility location: branch first on the most fractional y_i = sum_k lambda_ik,
        // with the children "i serves no seller" (every x_ij = 0) and "i serves some
        // seller" (o_i >= 1)
        if (master_->location) {
            vector<double> y(m, 0.0);
            for (const Column& col : master_->columns) y[col.warehouse] += SCIPgetSolVal(scip, nullptr, col.var);
            int chosen = -1;
            for (int i = 0; i < m; i++)
                if (!SCIPisFeasIntegral(scip, y[i]) && (chosen < 0 || fabs(y[i] - 0.5) < fabs(y[chosen] - 0.5)))
                    chosen = i;
            if (chosen >= 0) {
                vector<AssignmentDecision> closed;
                for (int j = 0; j < n; j++) closed.push_back({chosen, j, false});
                SCIP_NODE* child;
                SCIP_CALL(SCIPcreateChild(scip, &child, 0.0, SCIPgetLocalTransEstimate(scip)));
                SCIP_CALL(add_decisions(scip, child, closed, "close_" + to_string(chosen)));
                if (!fixings.empty()) SCIP_CALL(add_decisions(scip, child, fixings, "node_fixing"));
                SCIP_CALL(SCIPcreateChild(scip, &child, 0.0, SCIPgetLocalTransEstimate(scip)));
                SCIP_CALL(SCIPchgVarLbNode(scip, child, master_->open_var[chosen], 1.0));
                if (!fixings.empty()) SCIP_CALL(add_decisions(scip, child, fixings, "node_fixing"));
                master_->opening_branchings++;
                *result = SCIP_BRANCHED;
                return SCIP_OKAY;
            }
        }
        unordered_map<long long, double> x;
        fractional_assignment(scip, *master_, x);
        vector<pair<double, long long>> fractional;
        for (const auto& [key, value] : x) {
            if (!SCIPisFeasIntegral(scip, value)) fractional.push_back({fabs(value - 0.5), key});
        }
        if (fractional.empty()) {
            master_->fallback_branchings++;
            *result = SCIP_DIDNOTRUN;
            return SCIP_OKAY;
        }
        sort(fractional.begin(), fractional.end());
        long long best_key = fractional[0].second;
        double bound0 = -1e300, bound1 = -1e300;
        if (master_->options->strong_branching && fractional.size() > 1) {
            vector<double> pi(n), mu(m);
            for (int j = 0; j < n; j++) pi[j] = SCIPgetDualsolLinear(scip, master_->assignment[j]);
            convexity_duals(scip, *master_, false, mu);
            Decisions d = read_decisions(scip, *master_);
            vector<Candidate> base(m);
            vector<bool> feasible(m, false);
            vector<Candidate> present;
            for (int i = 0; i < m; i++) {
                feasible[i] = best_column(inst, i, pi, mu, d, false, base[i]);
                if (feasible[i]) present.push_back(base[i]);
            }
            double parent = lagrangian_bound(inst, pi, mu, present, d);
            double best_score = -1;
            int evaluated = min<int>(10, fractional.size());
            for (int t = 0; t < evaluated; t++) {
                long long key = fractional[t].second;
                int j = key / m, i = key % m;
                Candidate c;
                // child x_ij = 0
                double b0 = parent;
                if (feasible[i] && best_column(inst, i, pi, mu, d, false, c, j))
                    b0 += min(0.0, c.reduced_cost) - min(0.0, base[i].reduced_cost);
                // child x_ij = 1
                double b1 = parent;
                if (!feasible[i] || !best_column(inst, i, pi, mu, d, false, c, -1, j)) {
                    b1 = 1e300;   // the forced sellers do not fit
                } else {
                    b1 += min(0.0, c.reduced_cost) - min(0.0, base[i].reduced_cost);
                    for (int k = 0; k < m; k++) {
                        if (k == i || !feasible[k]) continue;
                        if (!binary_search(base[k].sellers.begin(), base[k].sellers.end(), j)) continue;
                        Candidate other;
                        if (best_column(inst, k, pi, mu, d, false, other, j))
                            b1 += min(0.0, other.reduced_cost) - min(0.0, base[k].reduced_cost);
                    }
                    if (!d.assigned[j]) b1 -= min(0.0, inst.penalty - pi[j]);
                }
                double score = max(b0 - parent, 1e-6) * max(min(b1, 1e12) - parent, 1e-6);
                if (score > best_score) {
                    best_score = score;
                    best_key = key;
                    bound0 = b0;
                    bound1 = b1;
                }
            }
        }
        int seller = best_key / m;
        int warehouse = best_key % m;
        for (bool force : {false, true}) {
            SCIP_NODE* child;
            SCIP_CALL(SCIPcreateChild(scip, &child, 0.0, SCIPgetLocalTransEstimate(scip)));
            double bound = force ? bound1 : bound0;
            if (bound > -1e299 && bound < 1e299) SCIP_CALL(SCIPupdateNodeLowerbound(scip, child, bound));
            else if (bound >= 1e299) SCIP_CALL(SCIPupdateNodeLowerbound(scip, child, SCIPinfinity(scip)));
            string name = string(force ? "force_" : "forbid_") + to_string(warehouse) + "_" + to_string(seller);
            SCIP_CALL(add_decisions(scip, child, {{warehouse, seller, force}}, name));
            if (!fixings.empty()) SCIP_CALL(add_decisions(scip, child, fixings, "node_fixing"));
        }
        *result = SCIP_BRANCHED;
        return SCIP_OKAY;
    }

private:
    Master* master_;

    SCIP_RETCODE add_decisions(SCIP* scip, SCIP_NODE* child, const vector<AssignmentDecision>& decisions,
                               const string& name) {
        SCIP_ConsData* data = new_consdata(decisions, child);
        SCIP_CONS* cons;
        SCIP_CALL(SCIPcreateCons(scip, &cons, name.c_str(), SCIPfindConshdlr(scip, CONSHDLR_NAME), data,
                                 FALSE, FALSE, FALSE, FALSE, TRUE, TRUE, FALSE, FALSE, FALSE, TRUE));
        SCIP_CALL(SCIPaddConsNode(scip, child, cons, nullptr));
        SCIP_CALL(SCIPreleaseCons(scip, &cons));
        return SCIP_OKAY;
    }

    // Node fixing (see node_fixings) with the duals of the best Lagrangian bound of
    // the node (the LP duals if the pricer kept none) against the incumbent.
    // 'outcome': SCIP_CUTOFF if the node is pruned, SCIP_BRANCHED if a single child
    // with the fixings was created because the LP solution uses a fixed pair,
    // SCIP_DIDNOTRUN otherwise ('fixings' then go to both children).
    SCIP_RETCODE fix_node(SCIP* scip, vector<AssignmentDecision>& fixings, SCIP_RESULT& outcome) {
        const Instance& inst = *master_->inst;
        int n = inst.sellers.size();
        int m = inst.warehouses.size();
        double ub = min(SCIPgetPrimalbound(scip), master_->options->objective_limit);
        if (SCIPisInfinity(scip, ub) || ub >= 1e299) return SCIP_OKAY;
        double threshold = master_->integral ? ub - 1 + 1e-6 : ub + 1e-9 * max(1.0, fabs(ub));
        vector<double> pi(n);
        if (master_->center_node == SCIPnodeGetNumber(SCIPgetCurrentNode(scip))) {
            pi = master_->center_pi;
        } else {
            for (int j = 0; j < n; j++) pi[j] = SCIPgetDualsolLinear(scip, master_->assignment[j]);
        }
        Decisions d = read_decisions(scip, *master_);
        master_->node_fixing_runs++;
        if (!node_fixings(inst, pi, d, threshold, fixings)) {
            master_->node_prunings++;
            outcome = SCIP_CUTOFF;
            return SCIP_OKAY;
        }
        if (fixings.empty()) return SCIP_OKAY;
        master_->node_fixed_pairs += fixings.size();
        SCIP_ConsData probe;
        probe.decisions = fixings;
        bool changes_lp = false;
        for (const AssignmentDecision& a : fixings) {
            if (a.force && SCIPgetSolVal(scip, nullptr, master_->unassigned[a.seller]) > 1e-9) changes_lp = true;
        }
        for (int k = 0; k < (int)master_->columns.size() && !changes_lp; k++) {
            const Column& col = master_->columns[k];
            if (SCIPgetSolVal(scip, nullptr, col.var) > 1e-9 && violates(col, probe, m)) changes_lp = true;
        }
        if (!changes_lp) return SCIP_OKAY;
        SCIP_NODE* child;
        SCIP_CALL(SCIPcreateChild(scip, &child, 0.0, SCIPgetLocalTransEstimate(scip)));
        SCIP_CALL(add_decisions(scip, child, fixings, "node_fixing"));
        master_->node_reductions++;
        fixings.clear();
        outcome = SCIP_BRANCHED;
        return SCIP_OKAY;
    }
};

// Separator of the cover inequalities of facility location in the master
// (location_cuts::separate, as LocationCoverSeparator in the compact model) over
// x_ij = sum of the columns of i that contain j and y_i = sum of the columns of i:
// one warehouse, and pairs when no single warehouse gives a cut. It runs at the
// root, after the column generation; each cut is a modifiable row that the pricer
// extends with the new columns, and its dual enters the knapsacks (Decisions), so
// the pricing problem stays a knapsack per warehouse.
class MasterCoverSeparator : public scip::ObjSepa {
public:
    MasterCoverSeparator(SCIP* scip, Master* master)
        : ObjSepa(scip, "master_covers", "cover inequalities of one or two warehouses over the columns",
                  0, 0, 1.0, FALSE, FALSE),
          master_(master) {}

    SCIP_DECL_SEPAEXECLP(scip_execlp) override {
        *result = SCIP_DIDNOTFIND;
        const Instance& inst = *master_->inst;
        int n = inst.sellers.size();
        int m = inst.warehouses.size();
        // only from the optimum of the master LP, which the bound of the pricer proves
        double lp = SCIPgetLPObjval(scip);
        if (master_->node_bound < lp - 1e-4 * max(1.0, fabs(lp))) {
            *result = SCIP_DIDNOTRUN;
            return SCIP_OKAY;
        }
        vector<double> y(m, 0.0);
        vector<vector<double>> x(m, vector<double>(n, 0.0));
        for (const Column& col : master_->columns) {
            double v = SCIPgetSolVal(scip, nullptr, col.var);
            if (v <= 1e-9) continue;
            y[col.warehouse] += v;
            for (int j : col.sellers) x[col.warehouse][j] += v;
        }
        vector<int> sellers(n), capacity(m);
        for (int j = 0; j < n; j++) sellers[j] = j;
        for (int i = 0; i < m; i++) capacity[i] = inst.warehouses[i].capacity;
        vector<vector<int>> singles, pairs;
        for (int a = 0; a < m; a++) {
            if (y[a] <= 1e-6) continue;
            singles.push_back({a});
            for (int b = a + 1; b < m; b++)
                if (y[b] > 1e-6) pairs.push_back({a, b});
        }
        int added = 0;
        for (const auto& groups : {singles, pairs}) {
            if (added > 0) break;
            for (const vector<int>& group : groups) {
                location_cuts::Cover cover;
                if (!location_cuts::separate(inst, sellers, capacity, group, x, y, cover)) continue;
                SCIP_Bool infeasible;
                SCIP_CALL(add_cut(scip, sepa, cover, infeasible));
                added++;
                if (infeasible) {
                    *result = SCIP_CUTOFF;
                    return SCIP_OKAY;
                }
            }
        }
        if (added > 0) *result = SCIP_SEPARATED;
        return SCIP_OKAY;
    }

private:
    Master* master_;

    SCIP_RETCODE add_cut(SCIP* scip, SCIP_SEPA* sepa, const location_cuts::Cover& cover, SCIP_Bool& infeasible) {
        const Instance& inst = *master_->inst;
        MasterCut cut;
        cut.group = cover.group;
        cut.seller_in.assign(inst.sellers.size(), 0);
        for (int j : cover.sellers) cut.seller_in[j] = 1;
        cut.complemented.assign(inst.warehouses.size(), 0);
        for (int i : cover.complemented) cut.complemented[i] = 1;
        cut.rhs = cover.rhs;
        string name = "master_cover_" + to_string(master_->cuts.size());
        // global, modifiable (the pricer extends it) and never removed (its dual is read)
        SCIP_CALL(SCIPcreateEmptyRowSepa(scip, &cut.row, sepa, name.c_str(), -SCIPinfinity(scip), cut.rhs,
                                         FALSE, TRUE, FALSE));
        SCIP_CALL(SCIPcacheRowExtensions(scip, cut.row));
        for (const Column& col : master_->columns) {
            int coefficient = cut_coefficient(cut, col.warehouse, col.sellers);
            if (coefficient != 0) SCIP_CALL(SCIPaddVarToRow(scip, cut.row, col.var, coefficient));
        }
        SCIP_CALL(SCIPflushRowExtensions(scip, cut.row));
        SCIP_CALL(SCIPaddRow(scip, cut.row, TRUE, &infeasible));
        master_->cuts.push_back(cut);
        return SCIP_OKAY;
    }
};

// Restricted master heuristic (price-and-branch): a separate SCIP solves the
// integer master restricted to the columns generated so far, starting from the
// incumbent, and its solution is handed to the branch-and-price. It runs at the
// root: after the column generation of the root, and also during it at most once
// every 'interval' seconds, so that the large instances, whose root does not
// finish within the time limit, also get solutions built from the columns.
class RestrictedMasterHeuristic : public scip::ObjHeur {
public:
    RestrictedMasterHeuristic(SCIP* scip, Master* master, double sub_time_limit, double interval)
        : ObjHeur(scip, "restricted_master", "integer master over the generated columns", 'R',
                  1000, 0, 0, 0, SCIP_HEURTIMING_AFTERLPNODE | SCIP_HEURTIMING_DURINGPRICINGLOOP, TRUE),
          master_(master), sub_time_limit_(sub_time_limit), interval_(interval) {}

    int runs = 0;
    int improvements = 0;

    SCIP_DECL_HEUREXEC(scip_exec) override {
        *result = SCIP_DIDNOTRUN;
        int columns = master_->columns.size();
        double now = SCIPgetSolvingTime(scip);
        if (columns == columns_last_run_) return SCIP_OKAY;
        if (heurtiming == SCIP_HEURTIMING_DURINGPRICINGLOOP && now - time_last_run_ < interval_) return SCIP_OKAY;
        double limit;
        SCIP_CALL(SCIPgetRealParam(scip, "limits/time", &limit));
        double left = limit - now;
        if (left < 1.0) return SCIP_OKAY;
        columns_last_run_ = columns;
        time_last_run_ = now;
        runs++;
        *result = SCIP_DIDNOTFIND;

        const Instance& inst = *master_->inst;
        int n = inst.sellers.size();
        int m = inst.warehouses.size();
        SCIP* sub = nullptr;
        SCIP_CALL(SCIPcreate(&sub));
        SCIP_CALL(SCIPincludeDefaultPlugins(sub));
        SCIP_CALL(SCIPsetIntParam(sub, "display/verblevel", 0));
        SCIP_CALL(SCIPsetRealParam(sub, "limits/time", min(sub_time_limit_, left - 0.5)));
        SCIP_CALL(SCIPcreateProbBasic(sub, "restricted_master"));
        vector<SCIP_VAR*> lambda(columns), u(n);
        vector<vector<SCIP_VAR*>> in_seller(n);
        vector<vector<SCIP_VAR*>> in_warehouse(m);
        for (int k = 0; k < columns; k++) {
            const Column& col = master_->columns[k];
            double cost = col.sellers.empty() ? 0.0 : inst.warehouses[col.warehouse].fixed_cost;
            for (int j : col.sellers) cost += inst.cost[j][col.warehouse];
            SCIP_CALL(SCIPcreateVarBasic(sub, &lambda[k], nullptr, 0.0, 1.0, cost, SCIP_VARTYPE_BINARY));
            SCIP_CALL(SCIPaddVar(sub, lambda[k]));
            for (int j : col.sellers) in_seller[j].push_back(lambda[k]);
            in_warehouse[col.warehouse].push_back(lambda[k]);
        }
        for (int j = 0; j < n; j++) {
            SCIP_CALL(SCIPcreateVarBasic(sub, &u[j], nullptr, 0.0, 1.0, inst.penalty, SCIP_VARTYPE_BINARY));
            SCIP_CALL(SCIPaddVar(sub, u[j]));
            in_seller[j].push_back(u[j]);
            SCIP_CONS* cons;
            SCIP_CALL(SCIPcreateConsBasicSetpart(sub, &cons, "assign", in_seller[j].size(), in_seller[j].data()));
            SCIP_CALL(SCIPaddCons(sub, cons));
            SCIP_CALL(SCIPreleaseCons(sub, &cons));
        }
        for (int i = 0; i < m; i++) {
            if (in_warehouse[i].empty()) continue;
            SCIP_CONS* cons;
            SCIP_CALL(SCIPcreateConsBasicSetpack(sub, &cons, "convexity", in_warehouse[i].size(), in_warehouse[i].data()));
            SCIP_CALL(SCIPaddCons(sub, cons));
            SCIP_CALL(SCIPreleaseCons(sub, &cons));
        }
        // the incumbent of the branch-and-price as a starting solution
        SCIP_SOL* incumbent = SCIPgetBestSol(scip);
        if (incumbent != nullptr) {
            SCIP_SOL* start;
            SCIP_CALL(SCIPcreateSol(sub, &start, nullptr));
            for (int k = 0; k < columns; k++) {
                if (SCIPgetSolVal(scip, incumbent, master_->columns[k].var) > 0.5)
                    SCIP_CALL(SCIPsetSolVal(sub, start, lambda[k], 1.0));
            }
            for (int j = 0; j < n; j++) {
                if (SCIPgetSolVal(scip, incumbent, master_->unassigned[j]) > 0.5)
                    SCIP_CALL(SCIPsetSolVal(sub, start, u[j], 1.0));
            }
            SCIP_Bool stored;
            SCIP_CALL(SCIPaddSolFree(sub, &start, &stored));
        }
        SCIP_CALL(SCIPsolve(sub));

        SCIP_SOL* best = SCIPgetBestSol(sub);
        if (best != nullptr && SCIPisLT(scip, SCIPgetSolOrigObj(sub, best), SCIPgetPrimalbound(scip))) {
            SCIP_SOL* sol;
            SCIP_CALL(SCIPcreateSol(scip, &sol, heur));
            for (int k = 0; k < columns; k++) {
                if (SCIPgetSolVal(sub, best, lambda[k]) > 0.5)
                    SCIP_CALL(SCIPsetSolVal(scip, sol, master_->columns[k].var, 1.0));
            }
            for (int j = 0; j < n; j++) {
                if (SCIPgetSolVal(sub, best, u[j]) > 0.5)
                    SCIP_CALL(SCIPsetSolVal(scip, sol, master_->unassigned[j], 1.0));
            }
            SCIP_Bool stored;
            SCIP_CALL(SCIPtrySolFree(scip, &sol, FALSE, FALSE, TRUE, TRUE, TRUE, &stored));
            if (stored) {
                improvements++;
                *result = SCIP_FOUNDSOL;
            }
        }
        for (SCIP_VAR*& var : lambda) SCIP_CALL(SCIPreleaseVar(sub, &var));
        for (SCIP_VAR*& var : u) SCIP_CALL(SCIPreleaseVar(sub, &var));
        SCIP_CALL(SCIPfree(&sub));
        return SCIP_OKAY;
    }

private:
    Master* master_;
    double sub_time_limit_;
    double interval_;
    int columns_last_run_ = -1;
    double time_last_run_ = -1e300;
};

// Propagator of the re-fixing: fixes to zero, globally, the columns that contain a
// pair ruled out by the fixings or miss a seller fixed into their warehouse, and
// the u_j of the fixed sellers (the pricer already skips those pairs). It scans
// every column again when the fixings change and only the new ones otherwise.
class RefixingColumns : public scip::ObjProp {
public:
    RefixingColumns(SCIP* scip, Master* master)
        : ObjProp(scip, "refixing_columns", "columns ruled out by the re-fixing", 1000000, 1, FALSE,
                  SCIP_PROPTIMING_BEFORELP, 0, 0, SCIP_PRESOLTIMING_NONE),
          master_(master) {}

    SCIP_DECL_PROPEXEC(scip_exec) override {
        *result = SCIP_DIDNOTRUN;
        const fixing::Refixer* refixer = master_->refixer;
        if (refixer == nullptr || refixer->version() == 0) return SCIP_OKAY;
        if (refixer->no_improving_solution()) { *result = SCIP_CUTOFF; return SCIP_OKAY; }
        const Instance& inst = *master_->inst;
        int n = inst.sellers.size();
        int m = inst.warehouses.size();
        bool changed = refixer->version() != version_;
        int first = changed ? 0 : scanned_;
        if (!changed && first >= (int)master_->columns.size()) return SCIP_OKAY;
        *result = SCIP_DIDNOTFIND;
        bool reduced = false;
        if (changed) {
            version_ = refixer->version();
            forced_count_.assign(m, 0);
            if (u_fixed_.empty()) u_fixed_.assign(n, 0);
            for (int j = 0; j < n; j++) {
                int f = refixer->forced(j);
                if (f < 0) continue;
                forced_count_[f]++;
                if (u_fixed_[j]) continue;
                u_fixed_[j] = 1;
                SCIP_Bool infeasible, tightened;
                SCIP_CALL(SCIPtightenVarUbGlobal(scip, master_->unassigned[j], 0.0, FALSE, &infeasible, &tightened));
                if (tightened) reduced = true;
            }
        }
        for (int k = first; k < (int)master_->columns.size(); k++) {
            const Column& col = master_->columns[k];
            if (col.var == nullptr || SCIPvarGetUbGlobal(col.var) < 0.5) continue;
            int i = col.warehouse;
            int forced_here = 0;
            bool ruled = false;
            for (int j : col.sellers) {
                if (refixer->ruled_out(j, i)) { ruled = true; break; }
                if (refixer->forced(j) == i) forced_here++;
            }
            if (!ruled && forced_here < forced_count_[i]) ruled = true;   // misses a seller fixed into i
            if (!ruled) continue;
            SCIP_Bool infeasible, tightened;
            SCIP_CALL(SCIPtightenVarUbGlobal(scip, col.var, 0.0, FALSE, &infeasible, &tightened));
            if (tightened) reduced = true;
        }
        scanned_ = master_->columns.size();
        if (reduced) *result = SCIP_REDUCEDDOM;
        return SCIP_OKAY;
    }

private:
    Master* master_;
    long long version_ = 0;
    int scanned_ = 0;
    vector<int> forced_count_;    // sellers fixed into each warehouse
    vector<char> u_fixed_;
};

// Hands to SCIP the solutions of the Lagrangian heuristic found by the re-fixing
// in the pricer (whose columns are already in the master).
class PendingSolutions : public scip::ObjHeur {
public:
    PendingSolutions(SCIP* scip, Master* master)
        : ObjHeur(scip, "lagrangian_solutions", "solutions of the Lagrangian heuristic of the re-fixing", 'L',
                  2000, 1, 0, -1, SCIP_HEURTIMING_DURINGPRICINGLOOP | SCIP_HEURTIMING_AFTERNODE, FALSE),
          master_(master) {}

    int found = 0;

    SCIP_DECL_HEUREXEC(scip_exec) override {
        *result = SCIP_DIDNOTRUN;
        if (master_->pending.empty()) return SCIP_OKAY;
        *result = SCIP_DIDNOTFIND;
        for (const Master::Pending& p : master_->pending) {
            SCIP_SOL* sol;
            SCIP_CALL(SCIPcreateSol(scip, &sol, heur));
            for (SCIP_VAR* var : p.columns) SCIP_CALL(SCIPsetSolVal(scip, sol, var, 1.0));
            for (int j : p.unassigned) SCIP_CALL(SCIPsetSolVal(scip, sol, master_->unassigned[j], 1.0));
            SCIP_Bool stored;
            SCIP_CALL(SCIPtrySolFree(scip, &sol, FALSE, FALSE, TRUE, TRUE, TRUE, &stored));
            if (stored) {
                found++;
                *result = SCIP_FOUNDSOL;
            }
        }
        master_->pending.clear();
        return SCIP_OKAY;
    }

private:
    Master* master_;
};

bool integral_costs(const Instance& inst) {
    for (const auto& row : inst.cost)
        for (double c : row)
            if (c != floor(c)) return false;
    for (const Warehouse& w : inst.warehouses)
        if (w.fixed_cost != floor(w.fixed_cost)) return false;
    return inst.penalty == floor(inst.penalty);
}

}

Result solve(const Instance& inst, double time_limit, const Solution* start, const Options& options) {
    auto t0 = chrono::high_resolution_clock::now();
    Solution initial = start != nullptr ? *start : metaheuristics::initial_solution(inst);
    int n = inst.sellers.size();
    int m = inst.warehouses.size();

    Master master;
    master.inst = &inst;
    master.options = &options;
    master.integral = integral_costs(inst);
    SCIP* scip = create_scip(0);
    SCIP_CHECK(SCIPincludeObjConshdlr(scip, new BranchingConshdlr(scip, &master), TRUE));
    KnapsackPricer* pricer = new KnapsackPricer(scip, &master);
    SCIP_CHECK(SCIPincludeObjPricer(scip, pricer, TRUE));
    SCIP_CHECK(SCIPincludeObjBranchrule(scip, new AssignmentBranchrule(scip, &master), TRUE));
    // restricted master heuristic: up to 5% of the time limit per run, at most
    // once every 20% of it during the column generation of the root
    double budget = time_limit > 0 ? time_limit : 600;
    RestrictedMasterHeuristic* heuristic = nullptr;
    if (options.restricted_master_heuristic) {
        heuristic = new RestrictedMasterHeuristic(scip, &master, max(1.0, 0.05 * budget), 0.2 * budget);
        SCIP_CHECK(SCIPincludeObjHeur(scip, heuristic, TRUE));
    }
    // re-fixing: at most a quarter of the time limit in the subgradient method
    unique_ptr<fixing::Refixer> refixer;
    PendingSolutions* pending_solutions = nullptr;
    if (options.refixing) {
        refixer.reset(new fixing::Refixer(inst, 0.25 * budget, options.bundle_root));
        master.refixer = refixer.get();
        SCIP_CHECK(SCIPincludeObjProp(scip, new RefixingColumns(scip, &master), TRUE));
        pending_solutions = new PendingSolutions(scip, &master);
        SCIP_CHECK(SCIPincludeObjHeur(scip, pending_solutions, TRUE));
    }
    // The master must stay as it is: no presolving, no cutting planes of SCIP (their
    // duals would have to enter the pricing), no restarts and no dual reductions.
    SCIP_CHECK(SCIPsetPresolving(scip, SCIP_PARAMSETTING_OFF, TRUE));
    SCIP_CHECK(SCIPsetSeparating(scip, SCIP_PARAMSETTING_OFF, TRUE));
    SCIP_CHECK(SCIPsetIntParam(scip, "presolving/maxrestarts", 0));
    SCIP_CHECK(SCIPsetBoolParam(scip, "misc/allowstrongdualreds", FALSE));
    SCIP_CHECK(SCIPsetBoolParam(scip, "misc/allowweakdualreds", FALSE));
    SCIP_CHECK(SCIPsetBoolParam(scip, "conflict/enable", FALSE));
    SCIP_CHECK(SCIPsetIntParam(scip, "misc/usesymmetry", 0));
    // facility location with Options::master_cuts: the cover inequalities of the master, whose duals enter
    // the pricing, at the root only
    if (inst.has_fixed_costs() && options.master_cuts) {
        master.separates = true;
        SCIP_CHECK(SCIPincludeObjSepa(scip, new MasterCoverSeparator(scip, &master), TRUE));
        SCIP_CHECK(SCIPsetIntParam(scip, "separating/maxroundsroot", 20));
        SCIP_CHECK(SCIPsetIntParam(scip, "separating/maxrounds", 0));
    }

    SCIP_CHECK(SCIPcreateProbBasic(scip, "gap_master"));
    SCIP_CHECK(SCIPsetObjsense(scip, SCIP_OBJSENSE_MINIMIZE));
    if (master.integral) SCIP_CHECK(SCIPsetObjIntegral(scip));
    if (options.objective_limit < 1e299) SCIP_CHECK(SCIPsetObjlimit(scip, options.objective_limit));
    if (options.primal_limit > -1e299) SCIP_CHECK(SCIPsetRealParam(scip, "limits/primal", options.primal_limit));
    if (options.stop != nullptr) SCIP_CHECK(SCIPincludeObjEventhdlr(scip, new Interrupter(scip, options.stop), TRUE));

    // Constraints, modifiable so that the pricer can add columns, and not
    // propagated: only the branching decisions fix columns.
    vector<SCIP_CONS*> assignment(n), convexity(m);
    vector<SCIP_VAR*> unassigned(n);
    for (int j = 0; j < n; j++) {
        string name = "u_" + to_string(j);
        SCIP_CHECK(SCIPcreateVarBasic(scip, &unassigned[j], name.c_str(), 0.0, 1.0, inst.penalty,
                                      SCIP_VARTYPE_BINARY));
        SCIP_CHECK(SCIPchgVarUbLazy(scip, unassigned[j], 1.0));   // implied by the assignment constraint
        SCIP_CHECK(SCIPaddVar(scip, unassigned[j]));
        string cname = "assign_" + to_string(j);
        SCIP_CHECK(SCIPcreateConsBasicLinear(scip, &assignment[j], cname.c_str(), 0, nullptr, nullptr, 1.0, 1.0));
        SCIP_CHECK(SCIPaddCoefLinear(scip, assignment[j], unassigned[j], 1.0));
        SCIP_CHECK(SCIPsetConsModifiable(scip, assignment[j], TRUE));
        SCIP_CHECK(SCIPsetConsPropagated(scip, assignment[j], FALSE));
        SCIP_CHECK(SCIPaddCons(scip, assignment[j]));
    }
    for (int i = 0; i < m; i++) {
        string cname = "convexity_" + to_string(i);
        SCIP_CHECK(SCIPcreateConsBasicLinear(scip, &convexity[i], cname.c_str(), 0, nullptr, nullptr,
                                             -SCIPinfinity(scip), 1.0));
        SCIP_CHECK(SCIPsetConsModifiable(scip, convexity[i], TRUE));
        SCIP_CHECK(SCIPsetConsPropagated(scip, convexity[i], FALSE));
        SCIP_CHECK(SCIPaddCons(scip, convexity[i]));
    }
    // Facility location: the rows sum_k lambda_ik - o_i >= 0 of the branching on y_i.
    master.location = inst.has_fixed_costs();
    vector<SCIP_CONS*> opening(master.location ? m : 0);
    vector<SCIP_VAR*> open_var(master.location ? m : 0);
    for (int i = 0; i < (int)opening.size(); i++) {
        string name = "o_" + to_string(i);
        SCIP_CHECK(SCIPcreateVarBasic(scip, &open_var[i], name.c_str(), 0.0, 1.0, 0.0, SCIP_VARTYPE_CONTINUOUS));
        SCIP_CHECK(SCIPaddVar(scip, open_var[i]));
        string cname = "opening_" + to_string(i);
        SCIP_CHECK(SCIPcreateConsBasicLinear(scip, &opening[i], cname.c_str(), 0, nullptr, nullptr, 0.0,
                                             SCIPinfinity(scip)));
        SCIP_CHECK(SCIPaddCoefLinear(scip, opening[i], open_var[i], -1.0));
        SCIP_CHECK(SCIPsetConsModifiable(scip, opening[i], TRUE));
        SCIP_CHECK(SCIPsetConsPropagated(scip, opening[i], FALSE));
        SCIP_CHECK(SCIPaddCons(scip, opening[i]));
    }
    // Subgradient method: its multipliers are the initial center of the
    // stabilization of the root, the knapsack solutions of its last iterations are
    // initial columns close to those of the optimal master LP, and its Lagrangian
    // heuristic may improve the initial solution.
    vector<pair<int, vector<int>>> lagrangian_columns;
    lagrangian::Result lr = lagrangian::subgradient(inst, initial.total_cost, 5000, max(1.0, 0.1 * time_limit),
                                                    50, &lagrangian_columns, 100, 10);
    if (lr.has_solution && lr.solution.total_cost < initial.total_cost) initial = lr.solution;
    // With bundle_root, the bundle method continues from the multipliers of the
    // subgradient method to the optimal duals of the master: they become the
    // center, and the columns with positive weight in its last quadratic program
    // (an approximate optimal master) initial columns.
    vector<pair<int, vector<int>>> bundle_columns;
    if (options.bundle_root) {
        column_generation::Result b = column_generation::bundle(
            inst, max(1.0, 0.2 * budget), lagrangian_columns, lr.multipliers.empty() ? nullptr : &lr.multipliers);
        if (!b.pi.empty() && b.bound > lr.bound) {
            lr.multipliers = b.pi;
            lr.bound = b.bound;
        }
        bundle_columns = b.active;
        master.root_bound = max(master.root_bound, b.bound);
    }
    if (!lr.multipliers.empty()) {
        vector<double> mu(m);
        vector<double> profit(n);
        vector<int> weight(n), chosen;
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                profit[j] = lr.multipliers[j] - inst.cost[j][i];
                weight[j] = inst.demand(j, i);
            }
            double f = inst.warehouses[i].fixed_cost;
            double v = knapsack::solve(profit, weight, inst.warehouses[i].capacity, chosen) - f;
            mu[i] = -(f != 0 ? max(0.0, v) : v);
        }
        pricer->set_root_center(lr.multipliers, mu, lr.bound);
    }

    // Initial columns: the warehouses of the initial solution, which must come
    // first (they make up the initial solution), and the knapsack solutions of the
    // subgradient method.
    vector<pair<int, vector<int>>> seeds;
    for (int i = 0; i < m; i++) {
        vector<int> sellers = initial.sellers_per_warehouse[i];
        if (sellers.empty()) continue;
        sort(sellers.begin(), sellers.end());
        seeds.push_back({i, sellers});
    }
    int n_initial_solution_columns = seeds.size();
    seeds.insert(seeds.end(), lagrangian_columns.begin(), lagrangian_columns.end());
    seeds.insert(seeds.end(), bundle_columns.begin(), bundle_columns.end());
    if (options.initial_columns != nullptr)
        seeds.insert(seeds.end(), options.initial_columns->begin(), options.initial_columns->end());

    vector<pair<int, SCIP_VAR*>> initial_columns;
    for (const auto& [i, sellers] : seeds) {
        if (master.known.count({i, sellers})) continue;
        double cost = sellers.empty() ? 0.0 : inst.warehouses[i].fixed_cost;
        for (int j : sellers) cost += inst.cost[j][i];
        string name = "init_" + to_string(master.columns.size());
        SCIP_VAR* var;
        SCIP_CHECK(SCIPcreateVar(scip, &var, name.c_str(), 0.0, 1.0, cost, SCIP_VARTYPE_BINARY, TRUE,
                                 options.column_aging, nullptr, nullptr, nullptr, nullptr, nullptr));
        SCIP_CHECK(SCIPchgVarUbLazy(scip, var, 1.0));
        SCIP_CHECK(SCIPaddVar(scip, var));
        for (int j : sellers) SCIP_CHECK(SCIPaddCoefLinear(scip, assignment[j], var, 1.0));
        SCIP_CHECK(SCIPaddCoefLinear(scip, convexity[i], var, 1.0));
        if (master.location) SCIP_CHECK(SCIPaddCoefLinear(scip, opening[i], var, 1.0));
        master.known.emplace(make_pair(i, sellers), (int)master.columns.size());
        master.columns.push_back({i, sellers, nullptr});
        initial_columns.push_back({i, var});
    }
    SCIP_CHECK(SCIPactivatePricer(scip, SCIPfindPricer(scip, "knapsack")));

    // From here on everything works on the transformed problem.
    SCIP_CHECK(SCIPtransformProb(scip));
    master.assignment.resize(n);
    master.convexity.resize(m);
    master.unassigned.resize(n);
    for (int j = 0; j < n; j++) {
        SCIP_CHECK(SCIPgetTransformedCons(scip, assignment[j], &master.assignment[j]));
        SCIP_CHECK(SCIPgetTransformedVar(scip, unassigned[j], &master.unassigned[j]));
    }
    for (int i = 0; i < m; i++) SCIP_CHECK(SCIPgetTransformedCons(scip, convexity[i], &master.convexity[i]));
    master.opening.resize(opening.size());
    master.open_var.resize(open_var.size());
    for (int i = 0; i < (int)opening.size(); i++) {
        SCIP_CHECK(SCIPgetTransformedCons(scip, opening[i], &master.opening[i]));
        SCIP_CHECK(SCIPgetTransformedVar(scip, open_var[i], &master.open_var[i]));
    }
    for (int k = 0; k < (int)initial_columns.size(); k++) {
        SCIP_CHECK(SCIPgetTransformedVar(scip, initial_columns[k].second, &master.columns[k].var));
    }

    // Initial solution. One that is not cheaper than the objective limit only gives
    // the initial columns: SCIP would store it anyway (the limit is not in force
    // before the solving starts), and it is no solution of the problem.
    if (metaheuristics::evaluate(initial, inst) < options.objective_limit - 1e-9) {
        SCIP_SOL* sol;
        SCIP_CHECK(SCIPcreateSol(scip, &sol, nullptr));
        for (int k = 0; k < n_initial_solution_columns; k++) {
            SCIP_CHECK(SCIPsetSolVal(scip, sol, master.columns[k].var, 1.0));
        }
        for (int j = 0; j < n; j++) {
            if (initial.assigned_warehouse[j] < 0) SCIP_CHECK(SCIPsetSolVal(scip, sol, master.unassigned[j], 1.0));
        }
        SCIP_Bool stored;
        SCIP_CHECK(SCIPaddSolFree(scip, &sol, &stored));
    }

    // The time limit counts the time already spent building the master.
    double spent = chrono::duration_cast<chrono::milliseconds>(
        chrono::high_resolution_clock::now() - t0).count() / 1000.0;
    if (time_limit > 0) SCIP_CHECK(SCIPsetRealParam(scip, "limits/time", max(1.0, time_limit - spent)));
    SCIP_CHECK(SCIPsolve(scip));

    Result result;
    result.dual = SCIPgetDualbound(scip);
    // SCIP reports an infinite root bound when the root is pruned, so the bound
    // computed by the pricer at the root is reported instead.
    result.root_bound = master.root_bound > -1e299 ? master.root_bound : SCIPgetDualboundRoot(scip);
    // with an objective limit, an infeasible status means that nothing is cheaper
    result.no_better_solution = SCIPgetStatus(scip) == SCIP_STATUS_INFEASIBLE;
    result.optimal = SCIPgetStatus(scip) == SCIP_STATUS_OPTIMAL || result.no_better_solution;
    result.nodes = SCIPgetNNodes(scip);
    result.columns = master.columns.size();
    if (heuristic != nullptr) {
        result.heuristic_runs = heuristic->runs;
        result.heuristic_improvements = heuristic->improvements;
    }
    result.early_stops = master.early_stops;
    result.mispricings = master.mispricings;
    result.lp_iterations = SCIPgetNLPIterations(scip);
    result.node_fixing_runs = master.node_fixing_runs;
    result.node_fixed_pairs = master.node_fixed_pairs;
    result.node_reductions = master.node_reductions;
    result.node_prunings = master.node_prunings;
    SCIP_SOL* best = SCIPgetBestSol(scip);
    if (best != nullptr) {
        result.primal = SCIPgetSolOrigObj(scip, best);
        Solution& s = result.solution;
        s.sellers_per_warehouse.assign(m, {});
        s.assigned_warehouse.assign(n, -1);
        for (const Column& col : master.columns) {
            if (SCIPgetSolVal(scip, best, col.var) > 0.5) {
                for (int j : col.sellers) s.assign(col.warehouse, j);
            }
        }
        s.total_cost = metaheuristics::evaluate(s, inst);
        result.has_solution = true;
    }
    if (refixer != nullptr) {
        if (master.lagrangian_best.total_cost < result.primal - 1e-9) {
            result.solution = master.lagrangian_best;
            result.primal = master.lagrangian_best.total_cost;
            result.has_solution = true;
        }
        result.pairs = refixer->reduction().pairs;
        result.fixed_to_zero = refixer->reduction().fixed_to_zero;
        result.fixed_to_one = refixer->reduction().fixed_to_one;
        result.first_fixed_pct = refixer->first_fixed_pct;
        result.refixing_incumbents = refixer->incumbents;
        result.lagrangian_solutions = pending_solutions->found;
        result.fixing_seconds = refixer->reduction().seconds;
        if (result.has_solution) {
            if (refixer->no_improving_solution()) result.optimal = true;
            if (!result.optimal) result.dual = max(result.dual, min(result.primal, refixer->reduction().bound));
            if (master.integral) result.dual = min(result.primal, ceil(result.dual - 1e-6));
            if (result.dual >= result.primal - 1e-9) result.optimal = true;
            if (result.optimal) result.dual = result.primal;
        }
        master.refixer = nullptr;
    }
    if (master.duplicates > 0 || master.fallback_branchings > 0 || master.location) {
        fprintf(stderr, "branch_and_price: %d duplicate columns, %d fallback branchings", master.duplicates,
                master.fallback_branchings);
        if (master.location)
            fprintf(stderr, ", %d branchings on the opening of a warehouse, %d cuts in the master",
                    master.opening_branchings, (int)master.cuts.size());
        fprintf(stderr, "\n");
    }

    for (auto& [i, var] : initial_columns) SCIP_CHECK(SCIPreleaseVar(scip, &var));
    for (int j = 0; j < n; j++) {
        SCIP_CHECK(SCIPreleaseVar(scip, &unassigned[j]));
        SCIP_CHECK(SCIPreleaseCons(scip, &assignment[j]));
    }
    for (int i = 0; i < m; i++) SCIP_CHECK(SCIPreleaseCons(scip, &convexity[i]));
    for (int i = 0; i < (int)opening.size(); i++) {
        SCIP_CHECK(SCIPreleaseCons(scip, &opening[i]));
        SCIP_CHECK(SCIPreleaseVar(scip, &open_var[i]));
    }
    for (MasterCut& cut : master.cuts) SCIP_CHECK(SCIPreleaseRow(scip, &cut.row));
    SCIP_CHECK(SCIPfree(&scip));
    result.seconds = chrono::duration_cast<chrono::milliseconds>(
        chrono::high_resolution_clock::now() - t0).count() / 1000.0;
    return result;
}

Result solve_with_fixing(const Instance& inst, double time_limit, const Solution& start, const Options& options,
                         fixing::Reduction* reduction_out) {
    auto t0 = chrono::high_resolution_clock::now();
    Solution incumbent = start;
    incumbent.total_cost = metaheuristics::evaluate(start, inst);
    fixing::Reduction reduction = fixing::reduce(inst, incumbent.total_cost, 0.25 * time_limit, 3, &incumbent, true,
                                                 nullptr, options.bundle_root);
    double spent = chrono::duration_cast<chrono::milliseconds>(
        chrono::high_resolution_clock::now() - t0).count() / 1000.0;

    Result result;
    bool solved = reduction.no_improving_solution || reduction.instance.sellers.empty();
    if (!reduction.no_improving_solution && reduction.instance.sellers.empty()) {
        // every seller is fixed: the forced assignment is the only cheaper candidate
        Solution forced = fixing::expand(inst, reduction, Solution());
        if (forced.total_cost < incumbent.total_cost) incumbent = forced;
    }
    if (!solved) {
        Options reduced_options = options;
        reduced_options.objective_limit = min(options.objective_limit, incumbent.total_cost - reduction.offset);
        Result r = solve(reduction.instance, time_limit > 0 ? max(1.0, time_limit - spent) : 0, nullptr,
                         reduced_options);
        if (r.has_solution) {
            Solution candidate = fixing::expand(inst, reduction, r.solution);
            if (candidate.total_cost < incumbent.total_cost) incumbent = candidate;
        }
        solved = r.optimal;
        result.dual = min(incumbent.total_cost, max(r.dual + reduction.offset, reduction.bound));
        result.root_bound = min(incumbent.total_cost, max(r.root_bound + reduction.offset, reduction.bound));
        result.nodes = r.nodes;
        result.columns = r.columns;
        result.heuristic_runs = r.heuristic_runs;
        result.heuristic_improvements = r.heuristic_improvements;
        result.early_stops = r.early_stops;
        result.mispricings = r.mispricings;
        result.lp_iterations = r.lp_iterations;
    }
    result.solution = incumbent;
    result.has_solution = true;
    result.primal = incumbent.total_cost;
    if (solved) {
        result.dual = result.primal;
        result.root_bound = max(result.root_bound, min(result.primal, reduction.bound));
    }
    result.optimal = solved;
    result.seconds = chrono::duration_cast<chrono::milliseconds>(
        chrono::high_resolution_clock::now() - t0).count() / 1000.0;
    if (reduction_out != nullptr) *reduction_out = reduction;
    return result;
}

}
