#include "gap/location_cuts.h"
#include "gap/knapsack.h"
#include <algorithm>
#include <cmath>

using namespace std;

namespace location_cuts {

bool separate(const Instance& inst, const vector<int>& sellers, const vector<int>& capacity,
              const vector<int>& group, const vector<vector<double>>& x, const vector<double>& y, Cover& out) {
    int k_sellers = sellers.size();
    auto weight = [&](int k) {
        int d = inst.demand(sellers[k], group[0]);
        for (int i : group) d = min(d, inst.demand(sellers[k], i));
        return d;
    };
    // items: the sellers with z* > 0, then g_i for each warehouse of the group
    vector<int> seller;
    vector<double> value;
    vector<int> w;
    long long total = 0, room = 0;
    for (int k = 0; k < k_sellers; k++) {
        double z = 0;
        for (int i : group) z += x[i][k];
        if (z <= 1e-6) continue;
        seller.push_back(k);
        value.push_back(min(1.0, z));
        w.push_back(weight(k));
        total += w.back();
    }
    int s = seller.size();
    for (int i : group) {
        value.push_back(max(0.0, 1.0 - y[i]));
        w.push_back(capacity[i]);
        total += capacity[i];
        room += capacity[i];
    }
    if (total <= room) return false;
    // the items left out of the cover maximize sum (1 - v) within total - room - 1
    vector<double> profit;
    for (double v : value) profit.push_back(1.0 - v);
    vector<int> left_out;
    knapsack::solve(profit, w, (int)(total - room - 1), left_out);
    vector<bool> excluded(value.size(), false);
    for (int t : left_out) excluded[t] = true;
    vector<int> cover;
    long long weight_cover = 0;
    double slack = 0;
    for (int t = 0; t < (int)value.size(); t++) {
        if (excluded[t]) continue;
        cover.push_back(t);
        weight_cover += w[t];
        slack += 1.0 - value[t];
    }
    if (slack >= 1.0 - 1e-6) return false;   // not violated
    sort(cover.begin(), cover.end(), [&](int p, int q) { return w[p] > w[q]; });
    vector<int> minimal;
    for (int t : cover) {
        if (value[t] >= 1.0 - 1e-9 && weight_cover - w[t] > room) {
            weight_cover -= w[t];
            continue;
        }
        minimal.push_back(t);
    }
    // sum_{k in C} z_k + sum_{i in C} (1 - y_i) <= |C| - 1, extended with the
    // sellers outside the cover at least as heavy as its heaviest item
    int largest = 0;
    vector<bool> in_cover(k_sellers, false);
    out = Cover();
    out.group = group;
    for (int t : minimal) {
        largest = max(largest, w[t]);
        if (t < s) {
            in_cover[seller[t]] = true;
            out.minimal.push_back(seller[t]);
        } else {
            out.complemented.push_back(group[t - s]);
        }
    }
    out.rhs = (double)minimal.size() - 1.0 - out.complemented.size();
    double left = 0;
    for (int k = 0; k < k_sellers; k++) {
        if (!in_cover[k] && weight(k) < largest) continue;
        out.sellers.push_back(k);
        for (int i : group) left += x[i][k];
    }
    for (int i : out.complemented) left -= y[i];
    out.violation = left - out.rhs;
    return out.violation > 1e-6;
}

bool lift(const Instance& inst, const vector<int>& sellers, const vector<int>& capacity, const Cover& cover,
          const vector<vector<double>>& x, const vector<double>& y, LiftedCover& out) {
    if (cover.group.size() != 1 || !cover.complemented.empty() || cover.minimal.size() < 2) return false;
    int i = cover.group[0];
    int b = capacity[i];
    if (b <= 0) return false;
    int k_sellers = sellers.size();
    // best[c]: largest left side of the sellers handled so far that fit in c
    vector<int> best(b + 1, 0);
    auto handle = [&](int w, int a) {
        for (int c = b; c >= w; c--) best[c] = max(best[c], best[c - w] + a);
    };
    out = LiftedCover();
    out.warehouse = i;
    out.rhs = (int)cover.minimal.size() - 1;
    vector<bool> in_cover(k_sellers, false);
    for (int k : cover.minimal) {
        in_cover[k] = true;
        out.coefficients.push_back({k, 1});
        int w = inst.demand(sellers[k], i);
        if (w <= b) handle(w, 1);
    }
    vector<int> rest;
    for (int k = 0; k < k_sellers; k++)
        if (!in_cover[k] && inst.demand(sellers[k], i) <= b) rest.push_back(k);
    sort(rest.begin(), rest.end(), [&](int p, int q) {
        if (fabs(x[i][p] - x[i][q]) > 1e-9) return x[i][p] > x[i][q];
        return inst.demand(sellers[p], i) > inst.demand(sellers[q], i);
    });
    for (int k : rest) {
        int w = inst.demand(sellers[k], i);
        int a = out.rhs - best[b - w];
        if (a <= 0) continue;
        out.coefficients.push_back({k, a});
        handle(w, a);
    }
    double left = 0;
    for (auto [k, a] : out.coefficients) left += a * x[i][k];
    out.violation = left - out.rhs * y[i];
    return out.violation > 1e-6;
}

}
