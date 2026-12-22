#include "gap/instance.h"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace std;

Instance::Instance(const string& file) {
    ifstream input(file);
    if (!input.is_open()) {
        cerr << "cannot open " << file << "\n";
        exit(1);
    }
    // every number up to the first word that is not one
    vector<double> values;
    string token;
    while (input >> token) {
        istringstream parse(token);
        double v;
        if (!(parse >> v)) break;
        values.push_back(v);
    }
    input.close();
    if (values.size() < 2) {
        cerr << "cannot read " << file << "\n";
        exit(1);
    }
    long long m = values[0], n = values[1];
    size_t assignment_size = 2 + 2 * m * n + m;
    size_t location_size = 2 + 2 * m + n + m * n;
    bool location = values.size() != assignment_size && values.size() >= location_size;
    if (!location && values.size() < assignment_size) {
        cerr << file << " has " << values.size() << " values, fewer than its format needs\n";
        exit(1);
    }
    size_t at = 2;
    auto next = [&]() { return values[at++]; };

    vector<vector<double>> file_cost(m, vector<double>(n));
    vector<vector<int>> file_demand(m, vector<int>(n));
    if (location) {
        for (int i = 0; i < m; i++) {
            int capacity = next();
            double fixed = next();
            warehouses.push_back(Warehouse(i, capacity, fixed));
        }
        for (int j = 0; j < n; j++) {
            int d = next();
            for (int i = 0; i < m; i++) file_demand[i][j] = d;
        }
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) file_cost[i][j] = next();
    } else {
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) file_cost[i][j] = next();
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) file_demand[i][j] = next();
        for (int i = 0; i < m; i++) warehouses.push_back(Warehouse(i, (int)next()));
    }

    double largest = 0, largest_per_seller = 0;
    for (int j = 0; j < n; j++) {
        vector<double> dist(m);
        vector<int> dem(m);
        double row_largest = 0;
        for (int i = 0; i < m; i++) {
            dist[i] = file_cost[i][j];
            dem[i] = file_demand[i][j];
            largest = max(largest, dist[i]);
            row_largest = max(row_largest, dist[i]);
        }
        largest_per_seller += row_largest;
        cost.push_back(dist);
        sellers.push_back(Seller(j, dem, dist));
    }
    if (location) {
        penalty = 1 + largest_per_seller;
        for (const Warehouse& w : warehouses) penalty += w.fixed_cost;
    } else {
        penalty = 3 * largest;
    }
}

bool Instance::has_fixed_costs() const {
    for (const Warehouse& w : warehouses)
        if (w.fixed_cost != 0) return true;
    return false;
}

double Instance::opening_cost(const Solution& sol) const {
    vector<char> open(warehouses.size(), 0);
    for (int w : sol.assigned_warehouse)
        if (w >= 0) open[w] = 1;
    double total = 0;
    for (int i = 0; i < (int)warehouses.size(); i++)
        if (open[i]) total += warehouses[i].fixed_cost;
    return total;
}

Solution Instance::unassigned() const {
    Solution sol;
    sol.sellers_per_warehouse.assign(warehouses.size(), {});
    sol.assigned_warehouse.assign(sellers.size(), -1);
    sol.total_cost = sellers.size() * penalty;
    return sol;
}
