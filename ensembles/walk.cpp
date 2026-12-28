// Traverse one numerical tree at a time. Supplied buffers contain C-order arrays.
#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" void trace_tree(
    int n, int d, int k,
    const double *x, const double *v, const double *w, const double *max_shift,
    const std::int64_t *left, const std::int64_t *right, const std::int64_t *feature,
    const double *threshold, const double *spacing, const double *value,
    double divisor, double *scaled, double *raw, std::uint8_t *near,
    double *sum, float *rounded, std::int32_t *changes) {
    for (int i = 0; i < n; ++i) {
        std::int64_t node = 0;
        std::uint64_t routes = 0;
        while (left[node] != -1) {
            auto j = i*d + feature[node];
            const double s = threshold[node], u = spacing[node];
            const double gap = std::abs(x[j] - s);
            raw[i] = std::min(raw[i], gap);
            scaled[i] = std::min(scaled[i], gap / u);
            const bool go_left = v[j] <= s;
            const double dist = std::abs(v[j] - s);
            // A wire can take a new branch only if it passes this upper envelope.
            if (dist <= max_shift[j] + u) {
                for (int b = 0; b < k; ++b) {
                    const double z = w[j*k + b];
                    if (dist <= std::abs(z-v[j]) + u) near[i*k+b] = 1;
                    if ((z <= s) != go_left) routes |= std::uint64_t(1) << b;
                }
            }
            node = go_left ? left[node] : right[node];
        }
        sum[i*(k+1)] += value[node];
        for (int b = 0; b < k; ++b) {
            auto leaf = node;
            if (routes & (std::uint64_t(1) << b)) {
                leaf = 0;
                while (left[leaf] != -1) {
                    const auto j = i*d + feature[leaf];
                    leaf = w[j*k+b] <= threshold[leaf] ? left[leaf] : right[leaf];
                }
                changes[i*k+b] += (leaf != node);
            }
            sum[i*(k+1)+1+b] += value[leaf];
            rounded[i*k+b] += static_cast<float>(value[leaf]/divisor);
        }
    }
}
