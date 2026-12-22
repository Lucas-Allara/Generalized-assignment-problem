#ifndef LOCAL_SEARCH_H
#define LOCAL_SEARCH_H

#include "gap/instance.h"
#include "gap/solution.h"

namespace local_search {

bool relocate_first_improvement(Solution& sol, const Instance& inst);
bool relocate_best_improvement(Solution& sol, const Instance& inst);
bool swap_first_improvement(Solution& sol, const Instance& inst);
bool swap_best_improvement(Solution& sol, const Instance& inst);

// assigns the unassigned sellers to a feasible warehouse (removing their
// penalty). Returns true if it assigned any.
bool assign_unassigned(Solution& sol, const Instance& inst);

// assigns an unassigned seller by moving another one out of its warehouse
// (ejection).
bool assign_with_ejection(Solution& sol, const Instance& inst);

// generalized relocate and swap: move or exchange up to 'count' sellers at once
// (count = 1 is the simple operator).
bool relocate_multiple(Solution& sol, const Instance& inst, int count);
bool swap_multiple(Solution& sol, const Instance& inst, int count);

// cyclic exchange among 3 warehouses: rotates j1->i2, j2->i3, j3->i1. 'neighbors'
// limits the candidate warehouses to the closest ones of each seller.
bool cyclic_exchange(Solution& sol, const Instance& inst, int neighbors);

// Facility location (fixed costs). Each move applies the candidate that saves the
// most, with the fixed cost of every warehouse that opens or closes:
// close_warehouse empties an open warehouse, its sellers going in decreasing order
// of regret to the cheapest other open warehouse with room; open_warehouse fills an
// empty one with the sellers whose savings are largest within its capacity (a 0-1
// knapsack); swap_warehouses closes an open warehouse and opens one of the
// 'neighbors' empty ones where its sellers cost least, which takes them (or they go
// to the other open warehouses) and then the other sellers that save by moving to
// it. Customer moves rarely open or close a warehouse, since that needs all its
// sellers to move at once (Tran, Scaparra and O'Hanley, 2017).
bool close_warehouse(Solution& sol, const Instance& inst);
bool open_warehouse(Solution& sol, const Instance& inst);
bool swap_warehouses(Solution& sol, const Instance& inst, int neighbors);

// Multi-exchange (Ahuja, Orlin, Pallottino, Scaparra and Scutella, 2004): cyclic and
// path exchanges in the improvement graph, whose arc (j, k) moves seller j to the
// warehouse of seller k, which leaves it, at cost c_j,w(k) - c_k,w(k), if the
// capacity of w(k) allows it. In a cycle every warehouse loses one seller and gains
// another; a path ends at a warehouse that only receives (paying f if it was empty),
// and the warehouse of its first seller only loses (saving f if that seller was its
// only one), so paths open and close warehouses. From every seller it grows paths
// of at most 'length' sellers through different warehouses, each step towards the
// 'neighbors' closest warehouses of the last seller and keeping only the cheapest
// path that reaches each seller, and it applies the cheapest cycle or path found.
bool multi_exchange(Solution& sol, const Instance& inst, int length, int neighbors);

}

#endif
