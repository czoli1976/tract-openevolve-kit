#include <metal_math>
#include <metal_stdlib>

using namespace metal;

// TGPOLICY: div=4 cap=1024 mink=512 contig=1

// EVOLVE-BLOCK-START
template <typename U> struct Sum {
    typedef U acc_t;

    U simd_reduce(U val, size_t reduce_dim) { return simd_sum(val); }

    U simd_accumulate(U val) { return simd_sum(val); }

    U combine(U a, U b) { return a + b; }

    static constexpr constant U init = U(0);

    // Operator
    U operator()(U acc, U a) { return acc + a; }
};

template <typename U> struct Max {
    typedef U acc_t;

    template <typename T> T simd_reduce(T val, size_t reduce_dim) {
        return simd_max(val);
    }

    U simd_accumulate(U val) { return simd_max(val); }

    U combine(U a, U b) { return a > b ? a : b; }

    static constexpr constant U init = -metal::numeric_limits<U>::infinity();

    // Operator
    U operator()(U a, U b) { return a > b ? a : b; }
};

template <typename F, typename Op, typename IdxT>
[[kernel]] void reduce_nd3(device const void *input_b, device void *output_b,
                           constant const size_t input_shape[3],
                           constant const size_t input_strides[3],
                           constant const size_t output_strides[3],
                           uint3 tgpig [[threadgroup_position_in_grid]],
                           uint tiisg [[thread_index_in_simdgroup]],
                           uint tpsg [[threads_per_simdgroup]],
                           uint sgitg [[simdgroup_index_in_threadgroup]],
                           uint3 ntg [[threads_per_threadgroup]]) {

    device const F *input = (device const F *)input_b;
    device F *output = (device F *)output_b;

    Op op = Op();

    IdxT reduce_dim = input_shape[1];
    IdxT stride = input_strides[1];

    IdxT out_idx = IdxT(tgpig.x) * IdxT(output_strides[2]) +
                   IdxT(tgpig.y) * IdxT(output_strides[1]) +
                   IdxT(tgpig.z) * IdxT(output_strides[0]);

    device const F *row = input + IdxT(tgpig.x) * IdxT(input_strides[2]) +
                          IdxT(tgpig.z) * IdxT(input_strides[0]);

    IdxT nthreads = ntg.x;
    IdxT tid = sgitg * tpsg + tiisg;

    auto partial_acc = Op::init;
    if (stride == 1 && reduce_dim >= 256) {
        IdxT blocks = reduce_dim / 4;
        for (IdxT b = tid; b < blocks; b += nthreads) {
            IdxT o = b * 4;
            partial_acc = op(partial_acc, row[o]);
            partial_acc = op(partial_acc, row[o + 1]);
            partial_acc = op(partial_acc, row[o + 2]);
            partial_acc = op(partial_acc, row[o + 3]);
        }
        for (IdxT i = blocks * 4 + tid; i < reduce_dim; i += nthreads) {
            partial_acc = op(partial_acc, row[i]);
        }
    } else {
        for (IdxT i = tid; i < reduce_dim; i += nthreads) {
            partial_acc = op(partial_acc, row[i * stride]);
        }
    }

    if (nthreads <= tpsg) {
        auto acc = op.simd_reduce(partial_acc, reduce_dim);
        if (tiisg == 0) {
            output[out_idx] = F(acc);
        }
        return;
    }

    // A threadgroup holds at most 1024 threads, so at most 32 simdgroups.
    threadgroup typename Op::acc_t partials[32];
    auto sg_acc = op.simd_accumulate(partial_acc);
    if (tiisg == 0) {
        partials[sgitg] = sg_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        uint nsg = (ntg.x + tpsg - 1) / tpsg;
        auto acc = Op::init;
        for (uint i = tiisg; i < nsg; i += tpsg) {
            acc = op.combine(acc, partials[i]);
        }
        auto total = op.simd_reduce(acc, reduce_dim);
        if (tiisg == 0) {
            output[out_idx] = F(total);
        }
    }
}
// EVOLVE-BLOCK-END

typedef decltype(reduce_nd3<float, Sum<float>, uint>) reduce_nd3_t;

template [[host_name("reduce_nd3_sum_f32")]] [[kernel]]
reduce_nd3_t reduce_nd3<float, Sum<float>, uint>;
template [[host_name("reduce_nd3_max_f32")]] [[kernel]]
reduce_nd3_t reduce_nd3<float, Max<float>, uint>;
