#ifndef SOLUTION_IO_H
#define SOLUTION_IO_H

#include <fstream>
#include <sstream>
#include <string>
#include "gap/solution.h"

// writes the solution in the format of the assignment: one line per warehouse
// with the indices of its sellers separated by spaces.
inline void write_solution(const std::string& file, const Solution& sol) {
    std::ofstream output(file);
    for (const auto& sellers : sol.sellers_per_warehouse) {
        for (int t = 0; t < (int)sellers.size(); t++) {
            if (t > 0) output << " ";
            output << sellers[t];
        }
        output << "\n";
    }
}

// reads a solution written by write_solution for an instance with n sellers and m
// warehouses (the cost is left at zero: evaluate it with the instance). Returns
// false if the file cannot be read or does not match the sizes.
inline bool read_solution(const std::string& file, int n, int m, Solution& sol) {
    std::ifstream input(file);
    if (!input) return false;
    sol = Solution();
    sol.sellers_per_warehouse.assign(m, {});
    sol.assigned_warehouse.assign(n, -1);
    std::string line;
    for (int i = 0; i < m && std::getline(input, line); i++) {
        std::istringstream sellers(line);
        int j;
        while (sellers >> j) {
            if (j < 0 || j >= n || sol.assigned_warehouse[j] >= 0) return false;
            sol.assign(i, j);
        }
    }
    return true;
}

#endif
