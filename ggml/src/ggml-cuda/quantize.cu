#include "quantize.cuh"
#include <cstdint>

static __global__ void quantize_q8_1(
        const float * __restrict__ x, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int ne1, const int ne2) {
    const int64_t i0 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i1 = blockIdx.y;
    const int64_t i2 = blockIdx.z % ne2;
    const int64_t i3 = blockIdx.z / ne2;

    const int64_t & i00 = i0;
    const int64_t & i01 = i1;
    const int64_t & i02 = i2;
    const int64_t & i03 = i3;

    const int64_t i_cont = ((i3*ne2 + i2) * ne1 + i1) * ne0 + i0;

    block_q8_1 * y = (block_q8_1 *) vy;

    const int64_t ib  = i_cont / QK8_1; // block index
    const int64_t iqs = i_cont % QK8_1; // quant index

    const float xi = i0 < ne00 ? x[i03*s03 + i02*s02 + i01*s01 + i00] : 0.0f;
    float amax = fabsf(xi);
    float sum = xi;

    amax = warp_reduce_max(amax);
    sum  = warp_reduce_sum(sum);

    const float  d = amax / 127;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    y[ib].qs[iqs] = q;

    if (iqs > 0) {
        return;
    }

    reinterpret_cast<half&>(y[ib].ds.x) = d;
    reinterpret_cast<half&>(y[ib].ds.y) = sum;
}

template <mmq_q8_1_ds_layout ds_layout>
static __global__ void quantize_mmq_q8_1(
        const float * __restrict__ x, const int32_t * __restrict__ ids, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int ne1, const int ne2) {

    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i1 = blockIdx.x;
    const int64_t i2 = blockIdx.z % ne2;
    const int64_t i3 = blockIdx.z / ne2;

    const int64_t i00 = i0;
    const int64_t i01 = ids ? ids[i1] : i1;
    const int64_t i02 = i2;
    const int64_t i03 = i3;

    const float4 * x4 = (const float4 *) x;

    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;

    const int64_t ib0 = blockIdx.z*((int64_t)gridDim.x*gridDim.y*blockDim.x/QK8_1); // first block of channel
    const int64_t ib  = ib0 + (i0 / (4*QK8_1))*ne1 + blockIdx.x;                    // block index in channel
    const int64_t iqs = i0 % (4*QK8_1);                                             // quant index in block

    // Load 4 floats per thread and calculate max. abs. value between them:
    const float4 xi = i0 < ne00 ? x4[(i03*s03 + i02*s02 + i01*s01 + i00)/4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

    // Exchange max. abs. value between vals_per_scale/4 threads.
#pragma unroll
    for (int offset = vals_per_scale/8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }

    float sum;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        sum = xi.x + xi.y + xi.z + xi.w;

        // Calculate sums across vals_per_sum/4 threads.
#pragma unroll
        for (int offset = vals_per_sum/8; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset, WARP_SIZE);
        }
    }

    const float d_inv = 127.0f / amax;
    char4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);

    // Write back 4 int8 values as a single 32 bit value for better memroy bandwidth:
    char4 * yqs4 = (char4 *) y[ib].qs;
    yqs4[iqs/4] = q;

    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        if (iqs % 16 != 0 || iqs >= 96) {
            return;
        }

        y[ib].d2s6[2 + iqs/16] = sum;

        if (iqs % 64 != 0) {
            return;
        }

        const float d = 1.0f / d_inv;

        y[ib].d2s6[iqs/64] = d;

        return;
    }

    if (iqs % 32 != 0) {
        return;
    }

    const float d = 1.0f / d_inv;

    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
        y[ib].ds4[iqs/32] = make_half2(d, sum);
    } else {
        y[ib].d4[iqs/32]  = d;
    }
}

void quantize_row_q8_1_cuda(
        const float * x, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(!ids);
    GGML_ASSERT(ne0 % QK8_1 == 0);

    const int64_t block_num_x = (ne0 + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
    const dim3 num_blocks(block_num_x, ne1, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    quantize_q8_1<<<num_blocks, block_size, 0, stream>>>(x, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
    GGML_UNUSED(type_src0);
}

void quantize_mmq_q8_1_cuda(
        const float * x, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ne0 % (4*QK8_1) == 0);

    // ne1 tends to assume the highest values, therefore use it as the "x" dimension of the CUDA grid:
    const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(ne1, block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    switch (mmq_get_q8_1_ds_layout(type_src0)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D4>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
            break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_DS4>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
            break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6:
            quantize_mmq_q8_1<MMQ_Q8_1_DS_LAYOUT_D2S6>
                <<<num_blocks, block_size, 0, stream>>>(x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

static __global__ void quantize_mmq_q16_SA(
        const float * __restrict__ x, const int32_t * __restrict__ ids, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int ne1, const int ne2, const float * __restrict__ custom_qinfo) {

    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i1 = blockIdx.x;
    const int64_t i2 = blockIdx.z % ne2;
    const int64_t i3 = blockIdx.z / ne2;

    const int64_t i00 = i0;
    const int64_t i01 = ids ? ids[i1] : i1;
    const int64_t i02 = i2;
    const int64_t i03 = i3;

    const float4 * x4 = (const float4 *) x;
    block_q16_SA_mmq * y = (block_q16_SA_mmq *) vy;

    const int64_t ib0 = blockIdx.z*((int64_t)gridDim.x*gridDim.y*blockDim.x/QK16_SA); // first block of channel
    const int64_t ib  = ib0 + (i0 / (4*QK16_SA))*ne1 + blockIdx.x;                   // block index in channel
    const int64_t iqs = i0 % (4*QK16_SA);                                            // quant index in block

    // Load 4 floats per thread
    const float4 xi = i0 < ne00 ? x4[(i03*s03 + i02*s02 + i01*s01 + i00)/4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Check if we have custom quantization info
    const bool use_custom_qinfo = custom_qinfo != nullptr;

    float scale_val;
    int16_t zero_point;

    if (use_custom_qinfo) {
        // Use provided custom quantization info
        scale_val = custom_qinfo[0];
        zero_point = (int16_t)custom_qinfo[1];
    } else {
        // Find min and max values across the 4 elements
        float min_val = fminf(fminf(xi.x, xi.y), fminf(xi.z, xi.w));
        float max_val = fmaxf(fmaxf(xi.x, xi.y), fmaxf(xi.z, xi.w));

        // Exchange min/max values between all threads in warp to find global min/max for the block
    #pragma unroll
        for (int offset = WARP_SIZE/2; offset > 0; offset /= 2) {
            min_val = fminf(min_val, __shfl_xor_sync(0xFFFFFFFF, min_val, offset, WARP_SIZE));
            max_val = fmaxf(max_val, __shfl_xor_sync(0xFFFFFFFF, max_val, offset, WARP_SIZE));
        }

        // Quantization parameters
        const int16_t quant_min = - (1 << 15);
        const int16_t quant_max = (1 << 15) - 1;

        // Calculate scale and zero_point
        scale_val = (max_val - min_val) / (quant_max - quant_min);
        const float inv_scale = scale_val ? 1.0f/scale_val : 0.0f;
        zero_point = fmaxf(fminf(quant_min - roundf(min_val*inv_scale), quant_max), quant_min);
    }

    const float inv_scale = scale_val ? 1.0f/scale_val : 0.0f;
    const int16_t quant_min = - (1 << 15);
    const int16_t quant_max = (1 << 15) - 1;

    // Quantize the 4 values
    // 超出边界时填充 zero_point 而不是 0，这样反量化后值为 0
    int16_t q[4];
    q[0] = (i0 + 0 < ne00) ? fmaxf(fminf(roundf(xi.x*inv_scale) + zero_point, quant_max), quant_min) : zero_point;
    q[1] = (i0 + 1 < ne00) ? fmaxf(fminf(roundf(xi.y*inv_scale) + zero_point, quant_max), quant_min) : zero_point;
    q[2] = (i0 + 2 < ne00) ? fmaxf(fminf(roundf(xi.z*inv_scale) + zero_point, quant_max), quant_min) : zero_point;
    q[3] = (i0 + 3 < ne00) ? fmaxf(fminf(roundf(xi.w*inv_scale) + zero_point, quant_max), quant_min) : zero_point;

    // Write quantized values to global memory
    if (i0 + 0 < ne0) y[ib].qs[iqs + 0] = q[0];
    if (i0 + 1 < ne0) y[ib].qs[iqs + 1] = q[1];
    if (i0 + 2 < ne0) y[ib].qs[iqs + 2] = q[2];
    if (i0 + 3 < ne0) y[ib].qs[iqs + 3] = q[3];
    
    // Write scale and zero_point (only one thread per slot should do this)
    if (iqs % QK16_SA == 0) {
        y[ib].scale[iqs/32] = scale_val;
        y[ib].zero_point[iqs/32] = zero_point;
    }
}

void quantize_mmq_q16_SA_cuda(
        const float * x, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3,
        const float * custom_qinfo, cudaStream_t stream) {
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ne0 % (4*QK16_SA) == 0);

    // ne1 tends to assume the highest values, therefore use it as the "x" dimension of the CUDA grid:
    const int64_t block_num_y = (ne0 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(ne1, block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);

    quantize_mmq_q16_SA<<<num_blocks, block_size, 0, stream>>>(
        x, ids, vy, ne00, s01, s02, s03, ne0, ne1, ne2, custom_qinfo);
    GGML_UNUSED(type_src0);
}

static __global__ void quantize_row_q16_SA(
        const float * __restrict__ x, void * __restrict__ vy,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int ne1, const int ne2,
        const float * __restrict__ custom_qinfo) {

    const int64_t i0 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i1 = blockIdx.y;
    const int64_t i2 = blockIdx.z % ne2;
    const int64_t i3 = blockIdx.z / ne2;

    const int64_t & i00 = i0;
    const int64_t & i01 = i1;
    const int64_t & i02 = i2;
    const int64_t & i03 = i3;

    const int64_t i_cont = ((i3*ne2 + i2) * ne1 + i1) * ne0 + i0;

    block_q16_SA * y = (block_q16_SA *) vy;

    const int64_t ib  = i_cont / QK16_SA; // block index
    const int64_t iqs = i_cont % QK16_SA; // quant index in block

    const float xi = i0 < ne00 ? x[i03*s03 + i02*s02 + i01*s01 + i00] : 0.0f;

    const bool use_custom_qinfo = custom_qinfo != nullptr;

    float scale_val;
    int16_t zero_point;

    if (use_custom_qinfo) {
        scale_val = custom_qinfo[0];
        zero_point = (int16_t)custom_qinfo[1];
    } else {
        float min_val = xi;
        float max_val = xi;

    #pragma unroll
        for (int offset = WARP_SIZE/2; offset > 0; offset /= 2) {
            min_val = fminf(min_val, __shfl_xor_sync(0xFFFFFFFF, min_val, offset, WARP_SIZE));
            max_val = fmaxf(max_val, __shfl_xor_sync(0xFFFFFFFF, max_val, offset, WARP_SIZE));
        }

        const int16_t quant_min = -(1 << 15);
        const int16_t quant_max = (1 << 15) - 1;

        scale_val = (max_val - min_val) / (quant_max - quant_min);
        const float inv_scale = scale_val ? 1.0f/scale_val : 0.0f;
        zero_point = fmaxf(fminf(quant_min - roundf(min_val*inv_scale), quant_max), quant_min);
    }

    const float inv_scale = scale_val ? 1.0f/scale_val : 0.0f;
    const int16_t quant_min = -(1 << 15);
    const int16_t quant_max = (1 << 15) - 1;

    const int16_t q = (i0 < ne00) ? 
        (int16_t)fmaxf(fminf(roundf(xi*inv_scale) + zero_point, quant_max), quant_min) : 
        zero_point;

    y[ib].qs[iqs] = q;

    if (iqs > 0) {
        return;
    }

    y[ib].scale = __float2half(scale_val);
    y[ib].zero_point = zero_point;
}

void quantize_row_q16_SA_cuda(
        const float * x, const int32_t * ids, void * vy, const ggml_type type_src0,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3,
        const float * custom_qinfo, cudaStream_t stream) {
    GGML_ASSERT(!ids);
    GGML_ASSERT(ne0 % QK16_SA == 0);

    const int64_t block_num_x = (ne0 + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
    const dim3 num_blocks(block_num_x, ne1, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
    quantize_row_q16_SA<<<num_blocks, block_size, 0, stream>>>(x, vy, ne00, s01, s02, s03, ne0, ne1, ne2, custom_qinfo);
    GGML_UNUSED(type_src0);
}

static __global__ void dequantize_and_quantize_f32_to_q16_sa_kernel(
        const float * f32_data, block_q16_SA * q16_data, int64_t n_elements) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n_elements) {
        return;
    }

    int64_t block_index = i / QK16_SA;
    int64_t in_block_index = i % QK16_SA;

    float f_val = f32_data[i];

    float scale = __half2float(q16_data[block_index].scale);
    int16_t zero_point = q16_data[block_index].zero_point;

    float inv_scale = scale != 0.0f ? 1.0f / scale : 0.0f;

    const int16_t quant_min = -(1 << 15);
    const int16_t quant_max = (1 << 15) - 1;

    int16_t q_val = fmaxf(fminf(roundf(f_val * inv_scale) + zero_point, quant_max), quant_min);

    q16_data[block_index].qs[in_block_index] = q_val;
}

void dequantize_and_quantize_f32_to_q16_sa_cuda(
        const float * f32_data, block_q16_SA * q16_data,
        int64_t n_elements, cudaStream_t stream) {
    const int num_blocks = (n_elements + CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / CUDA_QUANTIZE_BLOCK_SIZE_MMQ;
    const int num_threads = CUDA_QUANTIZE_BLOCK_SIZE_MMQ;

    dequantize_and_quantize_f32_to_q16_sa_kernel<<<num_blocks, num_threads, 0, stream>>>(
        f32_data, q16_data, n_elements);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void convert_q16_SA_to_mmq(
        const block_q16_SA * __restrict__ x, block_q16_SA_mmq * __restrict__ y,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0_padded) {
    // 索引与 quantize_mmq_q16_SA 一致
    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;
    
    if (i0 >= ne0_padded) {
        return;
    }
    
    const int64_t i1 = blockIdx.x;
    const int64_t i2 = blockIdx.z % ne2;
    const int64_t i3 = blockIdx.z / ne2;
    
    // 目标 mmq 块索引（公式同 quantize_mmq_q16_SA）
    const int64_t ib0 = blockIdx.z*((int64_t)gridDim.x*gridDim.y*blockDim.x/QK16_SA);
    const int64_t ib = ib0 + (i0 / (4*QK16_SA))*ne1 + blockIdx.x;
    const int64_t iqs = i0 % (4*QK16_SA);
    // 每个 mmq 块含 4 个 q16_SA 块，slot 为槽位 (0-3)，offset_in_slot 为槽内偏移 (0-31)
    const int64_t slot = iqs / QK16_SA;
    const int64_t offset_in_slot = iqs % QK16_SA;
    
    const int64_t n_blocks_mmq_per_row = (ne0_padded + 4*QK16_SA - 1) / (4*QK16_SA);
    const int64_t total_blocks_mmq = ne3*ne2*ne1*n_blocks_mmq_per_row;
    if (ib < 0 || ib >= total_blocks_mmq || slot < 0 || slot >= 4) {
        return;
    }
    
    // 源偏移（s01/s02/s03 以块为单位）
    const int64_t src_offset = i3*s03 + i2*s02 + i1*s01;
    const int64_t ib_q16_SA = i0 / QK16_SA;
    const int64_t n_blocks_q16_SA_per_row = (ne0 + QK16_SA - 1) / QK16_SA;
    
    if (ib_q16_SA >= 0 && ib_q16_SA < n_blocks_q16_SA_per_row &&
        i1 >= 0 && i1 < ne1 && i2 >= 0 && i2 < ne2 && i3 >= 0 && i3 < ne3) {
        const int64_t src_idx = src_offset + ib_q16_SA;
        const int64_t max_src_idx = ne3 * ne2 * ne1 * n_blocks_q16_SA_per_row;
        if (src_idx >= 0 && src_idx < max_src_idx) {
            const block_q16_SA * src_block = &x[src_idx];
            const int64_t src_elem_offset = i0 % QK16_SA;
            // scale/zero_point 由每块的首元素线程写入
            if (offset_in_slot == 0 && slot < 4) {
                y[ib].scale[slot] = __half2float(src_block->scale);
                y[ib].zero_point[slot] = src_block->zero_point;
            }
            for (int k = 0; k < 4; k++) {
                const int64_t elem_idx = i0 + k;
                const int64_t qs_idx = slot*QK16_SA + offset_in_slot + k;
                const int64_t src_elem_idx = src_elem_offset + k;
                
                if (elem_idx < ne0 && src_elem_idx < QK16_SA && qs_idx < 4*QK16_SA && slot < 4) {
                    y[ib].qs[qs_idx] = src_block->qs[src_elem_idx];
                } else if (elem_idx < ne0_padded && qs_idx < 4*QK16_SA && slot < 4) {
                    y[ib].qs[qs_idx] = 0;  // 填充写 0
                }
            }
        } else {
            // 源越界，用填充
            if (offset_in_slot == 0 && slot < 4) {
                y[ib].scale[slot] = 1.0f;
                y[ib].zero_point[slot] = 0;
            }
            for (int k = 0; k < 4; k++) {
                const int64_t elem_idx = i0 + k;
                const int64_t qs_idx = slot*QK16_SA + offset_in_slot + k;
                if (elem_idx < ne0_padded && qs_idx < 4*QK16_SA && slot < 4) {
                    y[ib].qs[qs_idx] = 0;
                }
            }
        }
    } else {
        // 越界时填充写 0
        if (offset_in_slot == 0 && slot < 4) {
            y[ib].scale[slot] = 1.0f;
            y[ib].zero_point[slot] = 0;
        }
        for (int k = 0; k < 4; k++) {
            const int64_t elem_idx = i0 + k;
            const int64_t qs_idx = slot*QK16_SA + offset_in_slot + k;
            if (elem_idx < ne0_padded && qs_idx < 4*QK16_SA && slot < 4) {
                y[ib].qs[qs_idx] = 0;
            }
        }
    }
}

void convert_q16_SA_to_mmq_cuda(
        const block_q16_SA * x, block_q16_SA_mmq * y,
        const int64_t ne0, const int64_t ne1, const int64_t ne2, const int64_t ne3,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne0_padded, cudaStream_t stream) {
    // 与 quantize_mmq_q16_SA_cuda 使用相同 grid/block 配置
    const int64_t block_num_y = (ne0_padded + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(ne1, block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    
    convert_q16_SA_to_mmq<<<num_blocks, block_size, 0, stream>>>(
        x, y, ne0, ne1, ne2, ne3, s01, s02, s03, ne0_padded);
    CUDA_CHECK(cudaGetLastError());
}