#ifndef WAREHOUSE_H
#define WAREHOUSE_H

// warehouse to which sellers are assigned: an id, its maximum capacity and the
// fixed cost of opening it (zero in the generalized assignment problem).
class Warehouse {
public:
    int id;
    int capacity;
    double fixed_cost;

    Warehouse(int id, int capacity, double fixed_cost = 0)
        : id(id), capacity(capacity), fixed_cost(fixed_cost) {}
};

#endif
