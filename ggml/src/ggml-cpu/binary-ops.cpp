#include "binary-ops.h"
#include "ggml-quants.h"

#if defined(GGML_USE_ACCELERATE)
#include <Accelerate/Accelerate.h>

using vDSP_fn_t = void (*)(const float *, vDSP_Stride, const float *, vDSP_Stride, float *, vDSP_Stride, vDSP_Length);
#endif

static inline float op_add(float a, float b) {
    return a + b;
}

static inline float op_sub(float a, float b) {
    return a - b;
}

static inline float op_mul(float a, float b) {
    return a * b;
}

static inline float op_div(float a, float b) {
    return a / b;
}

template <float (*op)(float, float), typename src0_t, typename src1_t, typename dst_t>
static inline void vec_binary_op_contiguous(const int64_t n, dst_t * z, const src0_t * x, const src1_t * y) {
    constexpr auto src0_to_f32 = type_conversion_table<src0_t>::to_f32;
    constexpr auto src1_to_f32 = type_conversion_table<src1_t>::to_f32;
    constexpr auto f32_to_dst  = type_conversion_table<dst_t >::from_f32;

    for (int i = 0; i < n; i++) {
        z[i] = f32_to_dst(op(src0_to_f32(x[i]), src1_to_f32(y[i])));
    }
}

template <float (*op)(float, float), typename src0_t, typename src1_t, typename dst_t>
static inline void vec_binary_op_non_contiguous(const int64_t n, const int64_t ne10, const int64_t nb10, dst_t * z, const src0_t * x, const src1_t * y) {
    constexpr auto src0_to_f32 = type_conversion_table<src0_t>::to_f32;
    constexpr auto src1_to_f32 = type_conversion_table<src1_t>::to_f32;
    constexpr auto f32_to_dst  = type_conversion_table<dst_t >::from_f32;

    for (int i = 0; i < n; i++) {
        int i10 = i % ne10;
        const src1_t * y_ptr = (const src1_t *)((const char *)y + i10*nb10);
        z[i] = f32_to_dst(op(src0_to_f32(x[i]), src1_to_f32(*y_ptr)));
    }
}

template <float (*op)(float, float), typename src0_t, typename src1_t, typename dst_t>
static void apply_binary_op(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_can_repeat(src1, src0) && ggml_are_same_shape(src0, dst));

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(dst_t));
    GGML_ASSERT(nb00 == sizeof(src0_t));

    const auto [ir0, ir1] = get_thread_range(params, src0);
    const bool is_src1_contiguous = (nb10 == sizeof(src1_t));

    if (!is_src1_contiguous) { // broadcast not implemented yet for non-contiguous
        GGML_ASSERT(ggml_are_same_shape(src0, src1));
    }

#ifdef GGML_USE_ACCELERATE
    vDSP_fn_t vDSP_op = nullptr;
    // TODO - avoid the f32-only check using type 'trait' lookup tables and row-based src-to-float conversion functions
    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        if (op == op_add) {
            vDSP_op = vDSP_vadd;
        } else if (op == op_sub) {
            vDSP_op = vDSP_vsub;
        } else if (op == op_mul) {
            vDSP_op = vDSP_vmul;
        } else if (op == op_div) {
            vDSP_op = vDSP_vdiv;
        }
    }
#endif

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        const int64_t i13 = i03 % ne13;
        const int64_t i12 = i02 % ne12;
        const int64_t i11 = i01 % ne11;

        dst_t        * dst_ptr  = (dst_t  *)       ((char *)       dst->data  + i03*nb3  + i02*nb2  + i01*nb1 );
        const src0_t * src0_ptr = (const src0_t *) ((const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01);
        const src1_t * src1_ptr = (const src1_t *) ((const char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11);

        if (is_src1_contiguous) {
            // src1 is broadcastable across src0 and dst in i1, i2, i3
            const int64_t nr0 = ne00 / ne10;

            for (int64_t r = 0; r < nr0; ++r) {
#ifdef GGML_USE_ACCELERATE
                if constexpr (std::is_same_v<src0_t, float> && std::is_same_v<src1_t, float> && std::is_same_v<dst_t, float>) {
                    if (vDSP_op != nullptr) {
                        vDSP_op(src1_ptr, 1, src0_ptr + r*ne10, 1, dst_ptr + r*ne10, 1, ne10);
                        continue;
                    }
                }
#endif
                vec_binary_op_contiguous<op>(ne10, dst_ptr + r*ne10, src0_ptr + r*ne10, src1_ptr);
            }
        } else {
            vec_binary_op_non_contiguous<op>(ne0, ne10, nb10, dst_ptr, src0_ptr, src1_ptr);
        }
    }
}

// Q4_SA * Q16_SA 的逐元素操作
template <float (*op)(float, float)>
static inline void vec_binary_op_q4_SA_q16_SA(const int n, block_q16_SA * d, const block_q4_SA * x, const block_q16_SA * y) {
    const int qk = QK16_SA;
    const int nb = n / qk;
    GGML_ASSERT(n % qk == 0);
    GGML_ASSERT(QK4_SA == QK16_SA); 
    GGML_ASSERT(op == op_mul); 
    
    for (int ib = 0; ib < nb; ++ib) {
        const float x_scale = GGML_FP16_TO_FP32(x[ib].scale);
        const float y_scale = GGML_FP16_TO_FP32(y[ib].scale);
        const float d_scale = GGML_FP16_TO_FP32(d[ib].scale);
        const int16_t x_zp = 8; 
        const int16_t y_zp = y[ib].zero_point;
        const int16_t d_zp = d[ib].zero_point;
        
        const float scale_factor = (x_scale * y_scale) / d_scale;
        int exp_n;
        const float norm_factor = frexp(scale_factor, &exp_n);
        const int16_t fixed_factor_i16 = (int16_t)(norm_factor * (1LL << 15) + 0.5f);
        
        // Q4_SA 中每个 byte 存储 2 个 4-bit 值
        for (int j = 0; j < qk / 2; ++j) {
            // 提取低 4 位和高 4 位
            const int v0 = (x[ib].qs[j] & 0x0F) - x_zp;  // 低位
            const int v1 = (x[ib].qs[j] >> 4) - x_zp;    // 高位
            
            const int32_t y_val0 = y[ib].qs[j] - y_zp;
            const int32_t y_val1 = y[ib].qs[j + qk / 2] - y_zp;
            
            const int64_t prod0 = (int64_t)v0 * (int64_t)y_val0;
            const int64_t prod1 = (int64_t)v1 * (int64_t)y_val1;
            
            const int64_t out0 = ((prod0 * fixed_factor_i16 + (1LL << (14 - exp_n))) >> (15 - exp_n)) + d_zp;
            const int64_t out1 = ((prod1 * fixed_factor_i16 + (1LL << (14 - exp_n))) >> (15 - exp_n)) + d_zp;
            
            d[ib].qs[j] = (int16_t)MAX(MIN(out0, INT16_MAX), INT16_MIN);
            d[ib].qs[j + qk / 2] = (int16_t)MAX(MIN(out1, INT16_MAX), INT16_MIN);
        }
    }
}

// Q16_SA * Q16_SA 的逐元素操作
template <float (*op)(float, float)>
static inline void vec_binary_op_q16_SA_q16_SA(const int n, block_q16_SA * d, const block_q16_SA * x, const block_q16_SA * y) {
    const int qk = QK16_SA;
    const int nb = n / qk;
    GGML_ASSERT(n % qk == 0);
    
    for (int ib = 0; ib < nb; ++ib) {
        const float x_scale = GGML_FP16_TO_FP32(x[ib].scale);
        const float y_scale = GGML_FP16_TO_FP32(y[ib].scale);
        const float d_scale = GGML_FP16_TO_FP32(d[ib].scale);
        const int16_t x_zp = x[ib].zero_point;
        const int16_t y_zp = y[ib].zero_point;
        const int16_t d_zp = d[ib].zero_point;
        
        if (op == op_mul) {
            const float scale_factor = (x_scale * y_scale) / d_scale;
            int exp_n;
            const float norm_factor = frexp(scale_factor, &exp_n);
            // const int16_t fixed_factor_i16 = (int16_t)(norm_factor * (1LL << 15) + 0.5f);
            const int32_t fixed_factor_i32 = (int32_t)(norm_factor * (1LL << 31) + 0.5f);
            
            for (int j = 0; j < qk; ++j) {
                const int32_t x_val = x[ib].qs[j] - x_zp;
                const int32_t y_val = y[ib].qs[j] - y_zp;
                const int64_t prod = (int64_t)x_val * (int64_t)y_val;
                // const int64_t out = ((prod * fixed_factor_i16 + (1LL << (14 - exp_n))) >> (15 - exp_n)) + d_zp;
                const int64_t out = ((prod * fixed_factor_i32 + (1LL << (30 - exp_n))) >> (31 - exp_n)) + d_zp;
                d[ib].qs[j] = (int16_t)MAX(MIN(out, INT16_MAX), INT16_MIN);
            }
        } else if (op == op_add) {
            const float scale_factor_x = x_scale / d_scale;
            const float scale_factor_y = y_scale / d_scale;
            
            int exp_n_x, exp_n_y;
            const float norm_factor_x = frexp(scale_factor_x, &exp_n_x);
            const float norm_factor_y = frexp(scale_factor_y, &exp_n_y);
            // const int16_t fixed_factor_x_i16 = (int16_t)(norm_factor_x * (1LL << 15) + 0.5f);
            // const int16_t fixed_factor_y_i16 = (int16_t)(norm_factor_y * (1LL << 15) + 0.5f);
            const int32_t fixed_factor_x_i32 = (int32_t)(norm_factor_x * (1LL << 31) + 0.5f);
            const int32_t fixed_factor_y_i32 = (int32_t)(norm_factor_y * (1LL << 31) + 0.5f);
            
            for (int j = 0; j < qk; ++j) {
                const int32_t x_val = x[ib].qs[j] - x_zp;
                const int32_t y_val = y[ib].qs[j] - y_zp;
                
                // const int64_t x_contrib = ((int64_t)x_val * fixed_factor_x_i16 + (1LL << (14 - exp_n_x))) >> (15 - exp_n_x);
                // const int64_t y_contrib = ((int64_t)y_val * fixed_factor_y_i16 + (1LL << (14 - exp_n_y))) >> (15 - exp_n_y);
                const int64_t x_contrib = ((int64_t)x_val * fixed_factor_x_i32 + (1LL << (30 - exp_n_x))) >> (31 - exp_n_x);
                const int64_t y_contrib = ((int64_t)y_val * fixed_factor_y_i32 + (1LL << (30 - exp_n_y))) >> (31 - exp_n_y);
                
                const int64_t out = x_contrib + y_contrib + d_zp;
                d[ib].qs[j] = (int16_t)MAX(MIN(out, INT16_MAX), INT16_MIN);
            }
        } else {
            GGML_ABORT("Unsupported operation for Q16_SA");
        }
    }
}

//  apply_binary_op 用于 Q16_SA 类型（支持 Q4_SA 和 Q16_SA 作为 src0）
template <float (*op)(float, float)>
static void apply_binary_op_q16_SA(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(dst->type == GGML_TYPE_Q16_SA);
    GGML_ASSERT(src0->type == GGML_TYPE_Q4_SA || src0->type == GGML_TYPE_Q16_SA);
    GGML_ASSERT(op == op_mul || op == op_add); // 支持乘法和加法 

    GGML_TENSOR_BINARY_OP_LOCALS

    const auto [ir0, ir1] = get_thread_range(params, dst);
    
    char * wdata = NULL;
    const size_t nbw1 = src1->type == GGML_TYPE_Q16_SA ? nb11 : ggml_row_size(GGML_TYPE_Q16_SA, ne0);
    const size_t nbw2 = nbw1 * ne11;
    const size_t nbw3 = nbw2 * ne12;
    
    // 量化浮点类型的 src1 到 Q16_SA
    if (src1->type != GGML_TYPE_Q16_SA) {
        wdata = (char *)params->wdata;
        assert(params->wsize >= ne13 * nbw3);
        GGML_ASSERT(src1->type == GGML_TYPE_F32);
        float src1_scale;
        float src1_zp;
        // mul 使用第 2/3 个元素，add 使用第 0/1 个元素
        const int base = (op == op_mul) ? 2 : 0;
        memcpy(&src1_scale, (float *)src1->op_params + base + 0, sizeof(float));
        memcpy(&src1_zp,    (float *)src1->op_params + base + 1, sizeof(float));
        float custom_qinfo[] = {src1_scale, src1_zp};
        ggml_quantize_chunk(GGML_TYPE_Q16_SA, (float *)(char *)src1->data, wdata, 0, 1, ne0*ne1*ne2*ne3, NULL, custom_qinfo);
    } else {
        wdata = (char *)src1->data;
    }
    
    const void * wdata_ptr = wdata;
    
    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir / (ne02 * ne01);
        const int64_t i02 = (ir - i03 * ne02 * ne01) / ne01;
        const int64_t i01 = (ir - i03 * ne02 * ne01 - i02 * ne01);
        
        const int64_t i13 = i03 % ne13;
        const int64_t i12 = i02 % ne12;
        const int64_t i11 = i01 % ne11;
        
        block_q16_SA * d_row = (block_q16_SA *)((char *)dst->data + i03 * nb3 + i02 * nb2 + i01 * nb1);
        const block_q16_SA * y_row = (const block_q16_SA *)((const char *)wdata_ptr + i13 * nbw3 + i12 * nbw2 + i11 * nbw1);
        
        if (src0->type == GGML_TYPE_Q4_SA) {
            // Q4_SA 目前只支持乘法
            GGML_ASSERT(op == op_mul);
            const block_q4_SA * x_row = (const block_q4_SA *)((const char *)src0->data + i03 * nb03 + i02 * nb02 + i01 * nb01);
            vec_binary_op_q4_SA_q16_SA<op>(ne0, d_row, x_row, y_row);
        } else {
            const block_q16_SA * x_row = (const block_q16_SA *)((const char *)src0->data + i03 * nb03 + i02 * nb02 + i01 * nb01);
            vec_binary_op_q16_SA_q16_SA<op>(ne0, d_row, x_row, y_row);
        }
    }
}

// TODO: Use the 'traits' lookup table (for type conversion fns), instead of a mass of 'if' conditions with long templates
template <float (*op)(float, float)>
static void binary_op(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    /*  */ if (src0->type == GGML_TYPE_F32  && src1->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F32) { // all f32
        apply_binary_op<op, float, float, float>(params, dst);
    } else if (src0->type == GGML_TYPE_F16  && src1->type == GGML_TYPE_F16  && dst->type == GGML_TYPE_F16) { // all f16
        apply_binary_op<op, ggml_fp16_t, ggml_fp16_t, ggml_fp16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) { // all bf16
        apply_binary_op<op, ggml_bf16_t, ggml_bf16_t, ggml_bf16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_BF16) {
        apply_binary_op<op, ggml_bf16_t, float, ggml_bf16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F32) {
        apply_binary_op<op, ggml_bf16_t, float, float>(params, dst);
    } else if (src0->type == GGML_TYPE_F16  && src1->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F16) {
        apply_binary_op<op, ggml_fp16_t, float, ggml_fp16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_F16  && src1->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F32) {
        apply_binary_op<op, ggml_fp16_t, float, float>(params, dst);
    } else if ((op == op_mul || op == op_add) && dst->type == GGML_TYPE_Q16_SA && (src0->type == GGML_TYPE_Q4_SA || src0->type == GGML_TYPE_Q16_SA)) {
        // Q4_SA 只支持乘法
        if (src0->type == GGML_TYPE_Q4_SA && op == op_add) {
            GGML_ABORT("%s: Q4_SA + Q16_SA not supported\n", __func__);
        }
        apply_binary_op_q16_SA<op>(params, dst);
    } else {
        GGML_ABORT("%s: unsupported types: dst: %s, src0: %s, src1: %s\n", __func__,
            ggml_type_name(dst->type), ggml_type_name(src0->type), ggml_type_name(src1->type));
    }
}

void ggml_compute_forward_add_non_quantized(const ggml_compute_params * params, ggml_tensor * dst) {
    binary_op<op_add>(params, dst);
}

void ggml_compute_forward_sub(const ggml_compute_params * params, ggml_tensor * dst) {
    binary_op<op_sub>(params, dst);
}

void ggml_compute_forward_mul(const ggml_compute_params * params, ggml_tensor * dst) {
    binary_op<op_mul>(params, dst);
}

void ggml_compute_forward_div(const ggml_compute_params * params, ggml_tensor * dst) {
    binary_op<op_div>(params, dst);
}
