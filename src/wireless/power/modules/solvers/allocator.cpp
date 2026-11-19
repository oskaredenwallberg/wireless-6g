#include <ATen/ATen.h>
#include <torch/library.h>
#include <algorithm>
#include <cstdint>
#include <utility>

constexpr int PL = 10;
constexpr int RB = 100;
constexpr int CAPACITY = 300;  // 400 W - 100 * 1 W = 300 W
constexpr int NC = CAPACITY + 1;

// RB r
// PL p
// Capacity c

// value   table V (score)        [301] / memory optimized
// choice  table Q (choice)  [100, 301]
// rewards table R (rate)    [100, 10]

// Bellman update
// V(r, c) =    max_p [ V(r-1, c-p) + R(r, p) ]  Accumulated rate
// Q(r, c) = argmax_p [ V(r-1, c-p) + R(r, p) ]  Choices, for backtracking

// multiple choice knapsack problem
// for each RB choose a power level subject to a total budget
// so that the total system throughput is maximized.
at::Tensor allocate_mckp(const at::Tensor& rate) {
    TORCH_CHECK(rate.scalar_type() == at::kFloat);
    TORCH_CHECK(rate.is_contiguous());
    TORCH_CHECK(rate.device().is_cpu());
    TORCH_CHECK(rate.dim()   == 2 );
    TORCH_CHECK(rate.size(0) == RB);
    TORCH_CHECK(rate.size(1) == PL);
    
    float values0[NC];
    float values1[NC];

    uint8_t q_tab[RB * NC];                 // Q(r, c) [100, 301]
    float *r_tab = rate.data_ptr<float>();  // R(r, p) [100, 10 ]
    float *v_vec = values0;                 // V(c)         [301]
    float *v_buf = values1;                 // V(c)         [301]

    // forward pass, filling the tables

    // RB0
    for (int c = 0; c < PL; c++) {
        v_vec[c] = r_tab[c];  // r_tab is already on first row, no hoisting needed
        q_tab[c] = c;
    }

    // RB1 ... RB99
    for (int r = 1; r < RB; r++) {

        // hoisting, position pointers at current table rows
        float   *r_row = r_tab + r * PL;
        uint8_t *q_row = q_tab + r * NC;

        // loop - first part
        for (int c = 0; c < PL-1; c++) {  // c in {0, ..., 8} W
            int   p_best = 0;
            float v_best = v_vec[c] + r_row[0];

            for (int p = 1; p <= c; p++) {
                float v = v_vec[c - p] + r_row[p];

                if (v > v_best) {
                    v_best = v;
                    p_best = p;
                }
            }            
            v_buf[c] = v_best;
            q_row[c] = p_best;
        }
                

        // loop - middle part
        int cmax0 = std::min(CAPACITY, r * (PL - 1));

        for (int c = PL-1; c <= cmax0; c++) {  // c in {9, ..., cmax0}
            int   p_best = 0;
            float v_best = v_vec[c] + r_row[0];

            for (int p = 1; p < PL; p++) {
                float v = v_vec[c - p] + r_row[p];

                if (v > v_best) {
                    v_best = v;
                    p_best = p;
                }
            }            
            v_buf[c] = v_best;
            q_row[c] = p_best;
        }


        // loop - final part
        int cmax1 = std::min(CAPACITY, (r + 1) * (PL - 1));

        for (int c = cmax0+1; c <= cmax1; c++) {  // c in {cmax0+1, ..., cmax1}
            int pmin = c - cmax0;

            int   p_best = pmin;
            float v_best = v_vec[c - pmin] + r_row[pmin];

            for (int p = pmin+1; p < PL; p++) {
                float v = v_vec[c - p] + r_row[p];

                if (v > v_best) {
                    v_best = v;
                    p_best = p;
                }
            }            
            v_buf[c] = v_best;
            q_row[c] = p_best;
        }


        std::swap(v_vec, v_buf);
    }

    int c_best = 0;
    for (int c = 1; c < NC; c++) {
        if (v_vec[c] > v_vec[c_best]) {
            c_best = c;
        }
    }

    at::Tensor index = at::empty({RB}, rate.options().dtype(at::kLong));
    int64_t *index_data = index.data_ptr<int64_t>();

    // backtracking, finding the optimal allocation
    for (int r = RB; r-- > 0;) {
        int p = q_tab[r * NC + c_best];
        index_data[r] = p;
        c_best -= p;
    }

    return index;
}

TORCH_LIBRARY(pars, m) {
    m.def("allocate_mckp(Tensor rate) -> Tensor");
}

TORCH_LIBRARY_IMPL(pars, CPU, m) {
    m.impl("allocate_mckp", &allocate_mckp);
}
