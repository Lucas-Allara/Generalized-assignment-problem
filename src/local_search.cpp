#include "gap/local_search.h"
#include "gap/knapsack.h"
#include <algorithm>

using namespace std;

namespace local_search {

// Free capacity of each warehouse in a solution: its total capacity minus the
// demand that its assigned sellers place on it.
static vector<int> free_capacity(const Solution& sol, const Instance& inst) {
    vector<int> capacity;
    for (int i = 0; i < (int)inst.warehouses.size(); i++) {
        capacity.push_back(inst.warehouses[i].capacity);
    }
    for (int seller = 0; seller < (int)inst.sellers.size(); seller++) {
        int warehouse = sol.assigned_warehouse[seller];
        if (warehouse >= 0) capacity[warehouse] -= inst.demand(seller, warehouse);
    }
    return capacity;
}

// Tries to assign the sellers left unassigned (assigned_warehouse == -1) to
// their closest feasible warehouse. Assigning one removes its penalty of
// 3 * largest cost, so entering any warehouse always improves. Returns true if
// it assigned any. This is what reconsiders the unassigned sellers when
// relocate and swap free capacity. With fixed costs the closest warehouse is the
// one of least cost plus the fixed cost of opening it, if it is empty.
bool assign_unassigned(Solution& sol, const Instance& inst) {
    const vector<Seller>& sellers = inst.sellers;
    int n_sellers = sellers.size();
    vector<int> capacity = free_capacity(sol, inst);
    bool location = inst.has_fixed_costs();

    bool changed = false;
    for (int seller = 0; seller < n_sellers; seller++) {
        if (sol.assigned_warehouse[seller] >= 0) continue;   // already assigned
        // The distances are sorted: without fixed costs the first feasible
        // warehouse is the closest one.
        int best = -1;
        double best_cost = 0;
        for (int t = 0; t < (int)sellers[seller].distances.size(); t++) {
            int warehouse = sellers[seller].distances[t].second;
            if (capacity[warehouse] < inst.demand(seller, warehouse)) continue;
            double cost = sellers[seller].distances[t].first + inst.opening_change(sol, -1, warehouse);
            if (best < 0 || cost < best_cost) {
                best = warehouse;
                best_cost = cost;
            }
            if (!location) break;
        }
        if (best >= 0) {
            sol.assign(best, seller);
            sol.total_cost += best_cost - inst.penalty;
            capacity[best] -= inst.demand(seller, best);
            changed = true;
        }
    }
    return changed;
}

// Ejection: an unassigned seller enters a warehouse k after a seller already in
// k moves to another warehouse with room. Since placing the unassigned seller
// removes its penalty of 3 * largest cost, this usually improves even if the
// displaced seller ends up somewhat worse. It places unassigned sellers in tight
// instances. Applies the first improvement found.
bool assign_with_ejection(Solution& sol, const Instance& inst) {
    const vector<Seller>& sellers = inst.sellers;
    const vector<vector<double>>& cost = inst.cost;
    int n_warehouses = inst.warehouses.size();
    vector<int> capacity = free_capacity(sol, inst);

    for (int seller = 0; seller < (int)sellers.size(); seller++) {
        if (sol.assigned_warehouse[seller] >= 0) continue;   // only unassigned sellers
        for (int t = 0; t < (int)sellers[seller].distances.size(); t++) {
            int k = sellers[seller].distances[t].second;
            int demand = inst.demand(seller, k);
            if (capacity[k] >= demand) continue;   // a direct entry is done by assign_unassigned
            int missing = demand - capacity[k];   // capacity to free in k
            for (int displaced : sol.sellers_per_warehouse[k]) {
                if (inst.demand(displaced, k) < missing) continue;   // removing it is not enough
                for (int other = 0; other < n_warehouses; other++) {
                    if (other == k || capacity[other] < inst.demand(displaced, other)) continue;
                    // k keeps a seller; 'other' opens if it was empty
                    double delta = (cost[seller][k] - inst.penalty)
                                 + (cost[displaced][other] - cost[displaced][k])
                                 + inst.opening_change(sol, -1, other);
                    if (delta < 0) {
                        sol.remove(k, displaced);
                        sol.assign(other, displaced);
                        sol.assign(k, seller);
                        sol.total_cost += delta;
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

// Relocate (first improvement): moves a seller to a cheaper warehouse with room.
// Keeps the first move that improves. With fixed costs the move pays for opening
// the target if it was empty and saves that of the origin if the seller was its
// only one.
bool relocate_first_improvement(Solution& sol, const Instance& inst) {
    const vector<vector<double>>& cost = inst.cost;
    int n_sellers = inst.sellers.size();
    int n_warehouses = inst.warehouses.size();
    vector<int> capacity = free_capacity(sol, inst);

    for (int seller = 0; seller < n_sellers; seller++) {
        int current = sol.assigned_warehouse[seller];
        if (current < 0) continue;
        for (int target = 0; target < n_warehouses; target++) {
            if (target == current) continue;
            double delta = cost[seller][target] - cost[seller][current] + inst.opening_change(sol, current, target);
            if (delta < 0 && inst.demand(seller, target) <= capacity[target]) {
                sol.remove(current, seller);
                sol.assign(target, seller);
                sol.total_cost += delta;
                return true;
            }
        }
    }
    return false;
}

// Relocate (best improvement): goes through every possible move and applies the
// one that reduces the cost the most.
bool relocate_best_improvement(Solution& sol, const Instance& inst) {
    const vector<vector<double>>& cost = inst.cost;
    int n_sellers = inst.sellers.size();
    int n_warehouses = inst.warehouses.size();
    vector<int> capacity = free_capacity(sol, inst);

    bool improved = false;
    double best_delta = 0;
    int best_seller = -1, best_origin = -1, best_target = -1;

    for (int seller = 0; seller < n_sellers; seller++) {
        int current = sol.assigned_warehouse[seller];
        if (current < 0) continue;
        for (int target = 0; target < n_warehouses; target++) {
            if (target == current) continue;
            double delta = cost[seller][target] - cost[seller][current] + inst.opening_change(sol, current, target);
            if (delta < 0 && inst.demand(seller, target) <= capacity[target]) {
                if (!improved || delta < best_delta) {
                    improved = true;
                    best_delta = delta;
                    best_seller = seller;
                    best_origin = current;
                    best_target = target;
                }
            }
        }
    }

    if (improved) {
        sol.remove(best_origin, best_seller);
        sol.assign(best_target, best_seller);
        sol.total_cost += best_delta;
    }
    return improved;
}

// Swap (first improvement): exchanges the warehouses of two sellers if the
// exchange reduces the cost and both still fit. Applies the first one that improves.
bool swap_first_improvement(Solution& sol, const Instance& inst) {
    const vector<vector<double>>& cost = inst.cost;
    int n_sellers = inst.sellers.size();
    vector<int> capacity = free_capacity(sol, inst);

    for (int seller1 = 0; seller1 < n_sellers; seller1++) {
        int warehouse1 = sol.assigned_warehouse[seller1];
        if (warehouse1 < 0) continue;
        for (int seller2 = seller1 + 1; seller2 < n_sellers; seller2++) {
            int warehouse2 = sol.assigned_warehouse[seller2];
            if (warehouse2 < 0 || warehouse1 == warehouse2) continue;

            double delta = (cost[seller1][warehouse2] + cost[seller2][warehouse1])
                         - (cost[seller1][warehouse1] + cost[seller2][warehouse2]);
            // In the exchange, each warehouse recovers the demand of the seller that leaves.
            bool fits1 = inst.demand(seller1, warehouse2) <= capacity[warehouse2] + inst.demand(seller2, warehouse2);
            bool fits2 = inst.demand(seller2, warehouse1) <= capacity[warehouse1] + inst.demand(seller1, warehouse1);

            if (delta < 0 && fits1 && fits2) {
                sol.remove(warehouse1, seller1);
                sol.remove(warehouse2, seller2);
                sol.assign(warehouse2, seller1);
                sol.assign(warehouse1, seller2);
                sol.total_cost += delta;
                return true;
            }
        }
    }
    return false;
}

// Swap (best improvement): evaluates every feasible exchange and applies the one
// with the largest cost reduction.
bool swap_best_improvement(Solution& sol, const Instance& inst) {
    const vector<vector<double>>& cost = inst.cost;
    int n_sellers = inst.sellers.size();
    vector<int> capacity = free_capacity(sol, inst);

    bool improved = false;
    double best_delta = 0;
    int best_s1 = -1, best_w1 = -1, best_s2 = -1, best_w2 = -1;

    for (int seller1 = 0; seller1 < n_sellers; seller1++) {
        int warehouse1 = sol.assigned_warehouse[seller1];
        if (warehouse1 < 0) continue;
        for (int seller2 = seller1 + 1; seller2 < n_sellers; seller2++) {
            int warehouse2 = sol.assigned_warehouse[seller2];
            if (warehouse2 < 0 || warehouse1 == warehouse2) continue;

            double delta = (cost[seller1][warehouse2] + cost[seller2][warehouse1])
                         - (cost[seller1][warehouse1] + cost[seller2][warehouse2]);
            bool fits1 = inst.demand(seller1, warehouse2) <= capacity[warehouse2] + inst.demand(seller2, warehouse2);
            bool fits2 = inst.demand(seller2, warehouse1) <= capacity[warehouse1] + inst.demand(seller1, warehouse1);

            if (delta < 0 && fits1 && fits2) {
                if (!improved || delta < best_delta) {
                    improved = true;
                    best_delta = delta;
                    best_s1 = seller1;
                    best_w1 = warehouse1;
                    best_s2 = seller2;
                    best_w2 = warehouse2;
                }
            }
        }
    }

    if (improved) {
        sol.remove(best_w1, best_s1);
        sol.remove(best_w2, best_s2);
        sol.assign(best_w2, best_s1);
        sol.assign(best_w1, best_s2);
        sol.total_cost += best_delta;
    }
    return improved;
}

// Generalized relocate: moves up to 'count' profitable sellers from an origin
// warehouse to a target one (the ones with the largest gain that fit). count = 1
// is a simple relocate. Applies the first (origin, target) pair that improves,
// with the fixed cost of the target if it was empty and without that of the origin
// if all its sellers leave.
bool relocate_multiple(Solution& sol, const Instance& inst, int count) {
    const vector<vector<double>>& cost = inst.cost;
    int n_warehouses = inst.warehouses.size();
    vector<int> capacity = free_capacity(sol, inst);

    for (int origin = 0; origin < n_warehouses; origin++) {
        if (sol.sellers_per_warehouse[origin].empty()) continue;
        for (int target = 0; target < n_warehouses; target++) {
            if (target == origin) continue;
            // Candidates: sellers of 'origin' that improve by moving to 'target',
            // stored with their gain (negative = profitable).
            vector<pair<double, int>> candidates;
            for (int seller : sol.sellers_per_warehouse[origin]) {
                double gain = cost[seller][target] - cost[seller][origin];
                if (gain < 0) candidates.push_back(make_pair(gain, seller));
            }
            if (candidates.empty()) continue;
            sort(candidates.begin(), candidates.end());   // most profitable first

            int room = capacity[target];
            double delta = 0;
            vector<int> to_move;
            for (int idx = 0; idx < (int)candidates.size() && (int)to_move.size() < count; idx++) {
                int seller = candidates[idx].second;
                int demand = inst.demand(seller, target);
                if (demand <= room) {
                    to_move.push_back(seller);
                    room -= demand;
                    delta += candidates[idx].first;
                }
            }
            if (!to_move.empty()) {
                if (sol.sellers_per_warehouse[target].empty()) delta += inst.warehouses[target].fixed_cost;
                if (to_move.size() == sol.sellers_per_warehouse[origin].size())
                    delta -= inst.warehouses[origin].fixed_cost;
                if (delta >= 0) continue;   // opening the target costs more than the move saves
                for (int seller : to_move) {
                    sol.remove(origin, seller);
                    sol.assign(target, seller);
                }
                sol.total_cost += delta;
                return true;
            }
        }
    }
    return false;
}

// Generalized swap: applies up to 'count' successive exchanges (the best one each
// time) between a pair of warehouses. count = 1 is a simple swap. Applies the
// first pair of warehouses that improves.
bool swap_multiple(Solution& sol, const Instance& inst, int count) {
    const vector<vector<double>>& cost = inst.cost;
    int n_warehouses = inst.warehouses.size();
    vector<int> capacity = free_capacity(sol, inst);

    for (int warehouse1 = 0; warehouse1 < n_warehouses; warehouse1++) {
        for (int warehouse2 = warehouse1 + 1; warehouse2 < n_warehouses; warehouse2++) {
            double total_delta = 0;
            int done = 0;
            while (done < count) {
                // Best feasible exchange between these two warehouses.
                double best_delta = 0;
                int best_s1 = -1, best_s2 = -1;
                for (int seller1 : sol.sellers_per_warehouse[warehouse1]) {
                    for (int seller2 : sol.sellers_per_warehouse[warehouse2]) {
                        double delta = (cost[seller1][warehouse2] + cost[seller2][warehouse1])
                                     - (cost[seller1][warehouse1] + cost[seller2][warehouse2]);
                        if (delta < best_delta
                            && inst.demand(seller1, warehouse2) <= capacity[warehouse2] + inst.demand(seller2, warehouse2)
                            && inst.demand(seller2, warehouse1) <= capacity[warehouse1] + inst.demand(seller1, warehouse1)) {
                            best_delta = delta;
                            best_s1 = seller1;
                            best_s2 = seller2;
                        }
                    }
                }
                if (best_s1 < 0) break;   // no further improving exchange
                sol.remove(warehouse1, best_s1);
                sol.remove(warehouse2, best_s2);
                sol.assign(warehouse2, best_s1);
                sol.assign(warehouse1, best_s2);
                capacity[warehouse1] += inst.demand(best_s1, warehouse1) - inst.demand(best_s2, warehouse1);
                capacity[warehouse2] += inst.demand(best_s2, warehouse2) - inst.demand(best_s1, warehouse2);
                total_delta += best_delta;
                done++;
            }
            if (done > 0) {
                sol.total_cost += total_delta;
                return true;
            }
        }
    }
    return false;
}

// Cyclic exchange among 3 warehouses: rotates three sellers among three warehouses
// (seller1 -> warehouse2, seller2 -> warehouse3, seller3 -> warehouse1). These are
// moves that relocate and swap (2 warehouses only) cannot reach. To keep it
// tractable, the target warehouses are limited to the 'neighbors' closest ones of
// each seller (the distances are already sorted). An epsilon prevents accepting
// improvements that are floating-point noise (which could cause infinite loops).
// Applies the first improvement.
bool cyclic_exchange(Solution& sol, const Instance& inst, int neighbors) {
    const double EPS = 1e-7;
    const vector<Seller>& sellers = inst.sellers;
    const vector<vector<double>>& cost = inst.cost;
    int n_sellers = sellers.size();
    vector<int> capacity = free_capacity(sol, inst);

    for (int seller1 = 0; seller1 < n_sellers; seller1++) {
        int warehouse1 = sol.assigned_warehouse[seller1];
        if (warehouse1 < 0) continue;

        // warehouse2 ranges over the closest neighbors of seller1.
        int seen2 = 0;
        for (int a = 0; a < (int)sellers[seller1].distances.size() && seen2 < neighbors; a++) {
            int warehouse2 = sellers[seller1].distances[a].second;
            if (warehouse2 == warehouse1) continue;
            seen2++;
            for (int idx2 = 0; idx2 < (int)sol.sellers_per_warehouse[warehouse2].size(); idx2++) {
                int seller2 = sol.sellers_per_warehouse[warehouse2][idx2];

                // And warehouse3 over the closest neighbors of seller2.
                int seen3 = 0;
                for (int b = 0; b < (int)sellers[seller2].distances.size() && seen3 < neighbors; b++) {
                    int warehouse3 = sellers[seller2].distances[b].second;
                    if (warehouse3 == warehouse1 || warehouse3 == warehouse2) continue;
                    seen3++;
                    for (int idx3 = 0; idx3 < (int)sol.sellers_per_warehouse[warehouse3].size(); idx3++) {
                        int seller3 = sol.sellers_per_warehouse[warehouse3][idx3];
                        // Feasibility of the rotation s1->w2, s2->w3, s3->w1.
                        if (inst.demand(seller1, warehouse2) <= capacity[warehouse2] + inst.demand(seller2, warehouse2)
                            && inst.demand(seller2, warehouse3) <= capacity[warehouse3] + inst.demand(seller3, warehouse3)
                            && inst.demand(seller3, warehouse1) <= capacity[warehouse1] + inst.demand(seller1, warehouse1)) {
                            double delta = (cost[seller1][warehouse2] + cost[seller2][warehouse3] + cost[seller3][warehouse1])
                                         - (cost[seller1][warehouse1] + cost[seller2][warehouse2] + cost[seller3][warehouse3]);
                            if (delta < -EPS) {
                                sol.remove(warehouse1, seller1);
                                sol.remove(warehouse2, seller2);
                                sol.remove(warehouse3, seller3);
                                sol.assign(warehouse2, seller1);
                                sol.assign(warehouse3, seller2);
                                sol.assign(warehouse1, seller3);
                                sol.total_cost += delta;
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }
    return false;
}


// Facility location moves. Each one evaluates every candidate and applies the one
// that saves the most, as a list of (seller, warehouse) reassignments; the cost
// change counts the fixed cost of every warehouse that opens or closes. An epsilon
// keeps floating-point noise from being taken for an improvement.
static const double FACILITY_EPS = 1e-7;

static void apply_moves(Solution& sol, const vector<pair<int, int>>& moves, double delta) {
    for (const auto& [seller, target] : moves) {
        if (sol.assigned_warehouse[seller] >= 0) sol.remove(sol.assigned_warehouse[seller], seller);
        sol.assign(target, seller);
    }
    sol.total_cost += delta;
}

// Places the sellers 'leaving' (all of them in warehouses that close) in the
// allowed warehouses: in decreasing order of regret (second cheapest minus cheapest
// allowed warehouse with room, computed at the start), each one goes to the
// cheapest allowed warehouse with room at its turn. Updates 'room' and appends the
// moves; returns the change of the assignment costs, or a huge value if some
// seller fits nowhere.
static double place_all(const Instance& inst, const vector<int>& leaving, const vector<char>& allowed,
                        vector<int>& room, vector<pair<int, int>>& moves) {
    vector<pair<double, int>> order;
    for (int j : leaving) {
        double best = -1, second = -1;
        for (const auto& [distance, i] : inst.sellers[j].distances) {
            if (!allowed[i] || room[i] < inst.demand(j, i)) continue;
            if (best < 0) best = distance;
            else { second = distance; break; }
        }
        if (best < 0) return 1e300;
        order.push_back({-(second < 0 ? 1e18 : second - best), j});
    }
    sort(order.begin(), order.end());
    double delta = 0;
    for (const auto& [minus_regret, j] : order) {
        int target = -1;
        for (const auto& [distance, i] : inst.sellers[j].distances) {
            if (allowed[i] && room[i] >= inst.demand(j, i)) { target = i; break; }
        }
        if (target < 0) return 1e300;
        room[target] -= inst.demand(j, target);
        moves.push_back({j, target});
        delta += inst.cost[j][target];
    }
    return delta;
}

bool close_warehouse(Solution& sol, const Instance& inst) {
    int m = inst.warehouses.size();
    vector<int> capacity = free_capacity(sol, inst);
    double best_delta = -FACILITY_EPS;
    vector<pair<int, int>> best_moves;
    for (int origin = 0; origin < m; origin++) {
        const vector<int>& members = sol.sellers_per_warehouse[origin];
        if (members.empty()) continue;
        vector<char> allowed(m, 0);
        for (int i = 0; i < m; i++) allowed[i] = i != origin && !sol.sellers_per_warehouse[i].empty();
        vector<int> room = capacity;
        vector<pair<int, int>> moves;
        double delta = place_all(inst, members, allowed, room, moves);
        if (delta >= 1e299) continue;
        for (int j : members) delta -= inst.cost[j][origin];
        delta -= inst.warehouses[origin].fixed_cost;
        if (delta < best_delta) {
            best_delta = delta;
            best_moves = moves;
        }
    }
    if (best_moves.empty()) return false;
    apply_moves(sol, best_moves, best_delta);
    return true;
}

bool open_warehouse(Solution& sol, const Instance& inst) {
    int n = inst.sellers.size();
    int m = inst.warehouses.size();
    double best_delta = -FACILITY_EPS;
    vector<pair<int, int>> best_moves;
    vector<double> profit;
    vector<int> weight, who, chosen;
    for (int k = 0; k < m; k++) {
        if (!sol.sellers_per_warehouse[k].empty()) continue;
        int b = inst.warehouses[k].capacity;
        profit.clear();
        weight.clear();
        who.clear();
        double total = 0;
        for (int j = 0; j < n; j++) {
            int current = sol.assigned_warehouse[j];
            double saving = (current >= 0 ? inst.cost[j][current] : inst.penalty) - inst.cost[j][k];
            if (saving <= FACILITY_EPS || inst.demand(j, k) > b) continue;
            profit.push_back(saving);
            weight.push_back(inst.demand(j, k));
            who.push_back(j);
            total += saving;
        }
        // the knapsack only runs when the savings of all the candidates pay the
        // fixed cost (closing the warehouses that are left empty is not counted here)
        if (total - inst.warehouses[k].fixed_cost >= -best_delta) {
            double gain = knapsack::solve(profit, weight, b, chosen);
            double delta = inst.warehouses[k].fixed_cost - gain;
            // the warehouses that lose all their sellers close
            vector<int> leaving(m, 0);
            for (int c : chosen) {
                int current = sol.assigned_warehouse[who[c]];
                if (current >= 0) leaving[current]++;
            }
            for (int i = 0; i < m; i++)
                if (leaving[i] > 0 && leaving[i] == (int)sol.sellers_per_warehouse[i].size())
                    delta -= inst.warehouses[i].fixed_cost;
            if (delta < best_delta) {
                best_delta = delta;
                best_moves.clear();
                for (int c : chosen) best_moves.push_back({who[c], k});
            }
        }
    }
    if (best_moves.empty()) return false;
    apply_moves(sol, best_moves, best_delta);
    return true;
}

bool swap_warehouses(Solution& sol, const Instance& inst, int neighbors) {
    int n = inst.sellers.size();
    int m = inst.warehouses.size();
    vector<int> capacity = free_capacity(sol, inst);
    double best_delta = -FACILITY_EPS;
    vector<pair<int, int>> best_moves;
    for (int origin = 0; origin < m; origin++) {
        const vector<int>& members = sol.sellers_per_warehouse[origin];
        if (members.empty()) continue;
        // the empty warehouses where the sellers of 'origin' cost least in total
        vector<pair<double, int>> closed;
        for (int k = 0; k < m; k++) {
            if (!sol.sellers_per_warehouse[k].empty()) continue;
            double total = 0;
            for (int j : members) total += inst.cost[j][k];
            closed.push_back({total, k});
        }
        int take = min((int)closed.size(), neighbors);
        partial_sort(closed.begin(), closed.begin() + take, closed.end());
        for (int c = 0; c < take; c++) {
            int k = closed[c].second;
            vector<char> allowed(m, 0);
            for (int i = 0; i < m; i++) allowed[i] = i == k || (i != origin && !sol.sellers_per_warehouse[i].empty());
            vector<int> room = capacity;
            vector<pair<int, int>> moves;
            double delta = place_all(inst, members, allowed, room, moves);
            if (delta >= 1e299) continue;
            for (int j : members) delta -= inst.cost[j][origin];
            delta += inst.warehouses[k].fixed_cost - inst.warehouses[origin].fixed_cost;
            // then the other sellers that save by moving to k, largest saving first,
            // while it has room; a warehouse they leave empty closes
            vector<int> count(m);
            for (int i = 0; i < m; i++) count[i] = i == origin ? 0 : sol.sellers_per_warehouse[i].size();
            for (const auto& [j, target] : moves) count[target]++;
            vector<pair<double, int>> savers;
            for (int j = 0; j < n; j++) {
                int current = sol.assigned_warehouse[j];
                if (current < 0 || current == origin || current == k) continue;
                double saving = inst.cost[j][current] - inst.cost[j][k];
                if (saving > FACILITY_EPS) savers.push_back({-saving, j});
            }
            sort(savers.begin(), savers.end());
            for (const auto& [minus_saving, j] : savers) {
                if (room[k] < inst.demand(j, k)) continue;
                int current = sol.assigned_warehouse[j];
                room[k] -= inst.demand(j, k);
                delta += minus_saving;
                if (--count[current] == 0) delta -= inst.warehouses[current].fixed_cost;
                count[k]++;
                moves.push_back({j, k});
            }
            if (delta < best_delta) {
                best_delta = delta;
                best_moves = moves;
            }
        }
    }
    if (best_moves.empty()) return false;
    apply_moves(sol, best_moves, best_delta);
    return true;
}

bool multi_exchange(Solution& sol, const Instance& inst, int length, int neighbors) {
    int n = inst.sellers.size();
    vector<int> room = free_capacity(sol, inst);
    auto at = [&](int j) { return sol.assigned_warehouse[j]; };
    struct Path {
        double cost;           // the first seller leaves, and each arc of the path
        vector<int> sellers;   // each one moves to the warehouse of the next
    };
    double best_delta = -FACILITY_EPS;
    vector<pair<int, int>> best_moves;
    auto record = [&](const vector<int>& path, int end, double delta) {
        best_delta = delta;
        best_moves.clear();
        for (int r = 0; r + 1 < (int)path.size(); r++) best_moves.push_back({path[r], at(path[r + 1])});
        best_moves.push_back({path.back(), end});
    };
    for (int first = 0; first < n; first++) {
        int home = at(first);
        if (home < 0) continue;
        bool closes = sol.sellers_per_warehouse[home].size() == 1;
        vector<Path> frontier = {{-inst.cost[first][home], {first}}};
        for (int depth = 1; depth <= length && !frontier.empty(); depth++) {
            vector<Path> next;
            vector<int> label(n, -1);   // position in 'next' of the path that reaches each seller
            for (const Path& p : frontier) {
                int last = p.sellers.back();
                // cycle: the last seller takes the place of the first one
                if (p.sellers.size() >= 2 && inst.demand(last, home) <= room[home] + inst.demand(first, home)) {
                    double delta = p.cost + inst.cost[last][home];
                    if (delta < best_delta) record(p.sellers, home, delta);
                }
                int seen = 0;
                for (const auto& [distance, w] : inst.sellers[last].distances) {
                    if (seen >= neighbors) break;
                    if (w == at(last)) continue;
                    seen++;
                    bool used = false;
                    for (int s : p.sellers) used = used || at(s) == w;
                    if (used) continue;
                    // path: the last seller goes to w, which only receives
                    if (inst.demand(last, w) <= room[w]) {
                        double delta = p.cost + inst.cost[last][w]
                                     + (sol.sellers_per_warehouse[w].empty() ? inst.warehouses[w].fixed_cost : 0.0)
                                     - (closes ? inst.warehouses[home].fixed_cost : 0.0);
                        if (delta < best_delta) record(p.sellers, w, delta);
                    }
                    if (depth == length) continue;
                    // arc (last, k): the last seller enters w and k leaves it
                    for (int k : sol.sellers_per_warehouse[w]) {
                        if (inst.demand(last, w) > room[w] + inst.demand(k, w)) continue;
                        double cost = p.cost + inst.cost[last][w] - inst.cost[k][w];
                        if (label[k] >= 0 && next[label[k]].cost <= cost) continue;
                        Path q{cost, p.sellers};
                        q.sellers.push_back(k);
                        if (label[k] >= 0) {
                            next[label[k]] = std::move(q);
                        } else {
                            label[k] = next.size();
                            next.push_back(std::move(q));
                        }
                    }
                }
            }
            frontier.swap(next);
        }
    }
    if (best_moves.empty()) return false;
    apply_moves(sol, best_moves, best_delta);
    return true;
}

}
