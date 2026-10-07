//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

#ifndef GGML_SYCL_MMQ_XMX_HPP
#define GGML_SYCL_MMQ_XMX_HPP

#include "common.hpp"

// Ternary weights x int8 activations on Xe2 XMX with native s2 x s8 DPAS. The weights must first be
// reordered in place; the buffer must hold NP = N padded to 16 rows (the extra columns are zero).
//  PQ2_0:  uint32 qs[K/16][NP] as s2 codes, then half d[K/128][NP]. Codes are ternary only:
//          PQ2_0 code 3 (+2) has no s2 value.
//  PTQ1_0: uint32 [K/128][7][NP]: the 24 qs bytes, then qh[0] | qh[1] << 8 | d << 16. The trits are
//          decoded in the kernels, so the weights stay at 1.75 bits.

// src is a copy of the weight data, dst the tensor data that gets the reordered layout.
sycl::event ggml_sycl_reorder_pq2_0_xmx(const uint8_t * src, uint8_t * dst, int ncols, int nrows,
                                        dpct::queue_ptr stream);
sycl::event ggml_sycl_reorder_ptq1_0_xmx(const uint8_t * src, uint8_t * dst, int ncols, int nrows,
                                         dpct::queue_ptr stream);

// dst = src0 x src1 for a reordered PQ2_0 or PTQ1_0 src0, f32 src1 and contiguous f32 dst.
void ggml_sycl_mul_mat_xmx(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                                 ggml_tensor * dst);

// Activation quantized for the XMX kernels (int8, one scale per 128), reusable by any number of
// weights of type wtype (the K order differs between PQ2_0 and PTQ1_0). With had_signs, x is first transformed per row as FWHT_1024(x * had_signs), normalized
// as in ggml_sycl_op_fwht; x->ne[0] must then be a multiple of 1024. Freeing returns the memory to
// the pool, which is safe once the last kernel that reads it is submitted.
struct ggml_sycl_xmx_act;
ggml_sycl_xmx_act * ggml_sycl_xmx_act_quantize(ggml_backend_sycl_context & ctx, const ggml_tensor * x,
                                               const float * had_signs, ggml_type wtype);
void                ggml_sycl_xmx_act_free(ggml_sycl_xmx_act * act);

// epilogues on the f32 result (TernSYCL postop numbering); other has the layout of dst
enum ggml_sycl_xmx_epi {
    GGML_SYCL_XMX_EPI_NONE   = 0,
    GGML_SYCL_XMX_EPI_SWIGLU = 1,  // silu(acc) * other
    GGML_SYCL_XMX_EPI_ADD    = 2,  // acc + other
};

// dst = epi(w x act): [w->ne[1], tokens] f32 with row stride ldc. dst and other may alias.
void ggml_sycl_mul_mat_xmx_act(ggml_backend_sycl_context & ctx, const ggml_tensor * w,
                                     const ggml_sycl_xmx_act * act, float * dst, int ldc, int epi,
                                     const float * other);

// dst = FWHT_1024(x * signs) per row, contiguous [x->ne[0], rows].
void ggml_sycl_hadamard_signs_fwht(ggml_backend_sycl_context & ctx, const ggml_tensor * x, const float * signs,
                                   float * dst);

#endif // GGML_SYCL_MMQ_XMX_HPP
