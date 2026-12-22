#ifndef INSTANCE_H
#define INSTANCE_H

#include <string>
#include <vector>
#include "gap/seller.h"
#include "gap/solution.h"
#include "gap/warehouse.h"

// data of an instance: warehouses, sellers, the cost of assigning each seller to
// each warehouse and the penalty of leaving a seller unassigned. It is loaded from
// a file in one of two formats, told apart by the number of values:
//   - generalized assignment (OR-Library): m n, the m x n cost matrix, the m x n
//     demand matrix d_ij and the m capacities; the penalty is 3 * largest cost;
//   - single-source capacitated facility location (Holmberg et al., Yang et al.,
//     Gadegaard et al.): m n, the capacity and fixed cost of each warehouse, the n
//     demands d_j (the same in every warehouse) and the m x n cost matrix. Every
//     seller must be assigned, so the penalty exceeds the cost of any complete
//     assignment: 1 + sum of the fixed costs + sum over j of the largest c_ij.
// Values after the last one the format needs are ignored (one of the files of
// Holmberg et al. ends with the text of an e-mail).
class Instance {
public:
    std::vector<Warehouse> warehouses;
    std::vector<Seller> sellers;
    std::vector<std::vector<double>> cost;    // cost[j][i]: seller j in warehouse i
    double penalty = 0;                       // cost of an unassigned seller: 3 * largest cost

    Instance() = default;                     // empty instance, filled by hand (reduced instances)
    explicit Instance(const std::string& file);

    int demand(int seller, int warehouse) const { return sellers[seller].demand[warehouse]; }

    // whether some warehouse has a fixed cost (facility location)
    bool has_fixed_costs() const;
    // fixed cost of the warehouses that serve at least one seller in 'sol'
    double opening_cost(const Solution& sol) const;
    // change of the fixed costs of 'sol' when one seller leaves warehouse 'from'
    // for warehouse 'to' (-1: unassigned): 'to' opens if it was empty and 'from'
    // closes if the seller was its only one (zero in the generalized assignment
    // problem)
    double opening_change(const Solution& sol, int from, int to) const {
        if (from == to) return 0;
        double change = 0;
        if (to >= 0 && sol.sellers_per_warehouse[to].empty()) change += warehouses[to].fixed_cost;
        if (from >= 0 && sol.sellers_per_warehouse[from].size() == 1) change -= warehouses[from].fixed_cost;
        return change;
    }
    // the solution that leaves every seller unassigned (n * penalty): the start of
    // the exact methods when no heuristic may build one (facility location)
    Solution unassigned() const;
};

#endif
