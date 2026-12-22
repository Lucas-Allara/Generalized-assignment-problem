#ifndef LOCATION_CUTS_H
#define LOCATION_CUTS_H

#include <vector>
#include "gap/instance.h"

namespace location_cuts {

// Cover inequality of a group of warehouses G in facility location (one warehouse,
// Gadegaard, Klose and Nielsen 2018; a pair, Gadegaard 2016):
//   sum_{k in sellers} sum_{i in G} x_ik - sum_{i in complemented} y_i <= rhs.
struct Cover {
    std::vector<int> group;
    std::vector<int> sellers;        // positions k in the list of sellers given to separate
    std::vector<int> minimal;        // those of the minimal cover, without the extension
    std::vector<int> complemented;   // warehouses of the group
    double rhs = 0;
    double violation = 0;            // left side minus rhs at the point separated
};

// The capacities of the group add up to sum_k d_k z_k <= sum_{i in G} b_i y_i with
// z_k = sum_{i in G} x_ik and d_k the smallest demand of seller k in the group, and
// complementing g_i = 1 - y_i gives the knapsack
// sum_k d_k z_k + sum_{i in G} b_i g_i <= sum_{i in G} b_i. Its most violated cover
// is found exactly with a knapsack over the items it leaves out, made minimal by
// dropping the items at 1 it does not need, extended with the sellers at least as
// heavy as its heaviest item, and translated back to x and y. With one warehouse it
// reads sum_{k in C} x_ik <= (|C| - 1) y_i. Covers hold for every integer point.
// 'sellers' lists the sellers of the model (x[i][k] and y[i] are the values of the
// point at seller sellers[k]); 'capacity' gives b_i. Returns whether the cover found
// is violated by more than 1e-6.
bool separate(const Instance& inst, const std::vector<int>& sellers, const std::vector<int>& capacity,
              const std::vector<int>& group, const std::vector<std::vector<double>>& x,
              const std::vector<double>& y, Cover& out);

// Lifted cover inequality of one warehouse i, translated by y_i:
//   sum_k a_k x_ik <= (|C| - 1) y_i,
// with a_k = 1 on the minimal cover C of a cover found by separate (one warehouse,
// no y complemented) and, for the other sellers, the coefficients of sequential
// up-lifting (Gu, Nemhauser and Savelsbergh, 1998), in decreasing order of x_ik:
// a_k = |C| - 1 minus the largest left side of the sellers handled before it within
// b_i - d_k, computed with a dynamic program over the capacity, since the demands are
// integer. The inequality holds for the knapsack of warehouse i, and x_ik <= y_i
// carries it over to y_i = 0. Returns whether it is violated by more than 1e-6.
struct LiftedCover {
    int warehouse = -1;
    std::vector<std::pair<int, int>> coefficients;   // (position k, a_k), all positive
    int rhs = 0;                                     // |C| - 1, the coefficient of y_i
    double violation = 0;
};

bool lift(const Instance& inst, const std::vector<int>& sellers, const std::vector<int>& capacity, const Cover& cover,
          const std::vector<std::vector<double>>& x, const std::vector<double>& y, LiftedCover& out);

}

#endif
