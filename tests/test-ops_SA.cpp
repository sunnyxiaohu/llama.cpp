// This file defines tests for various GGML ops and backends.
// For the forward pass it asserts that the results of multiple backends computing the same GGML ops are consistent.
// For the backward pass it asserts that the gradients from backpropagation are consistent
// with the gradients obtained via the method of finite differences ("grad" mode, this is optional).
// It is also possible to check the performance ("perf" mode).
//
// this file has three sections: Section 1 does general setup, section 2 defines the GGML ops to be tested,
// and section 3 defines which tests to run.
// Quick start for adding a new GGML op: Go to section 2 and create a struct that inherits from test_case,
// then go to section 3 and add an instantiation of your struct.


// ##############################
// ## Section 1: General Setup ##
// ##############################


#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpp.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <random>
#include <regex>
#include <string>
#include <thread>
#include <vector>
#include <cmath>
#include <climits>

static void init_tensor_uniform(ggml_tensor * tensor, float min = -1.0f, float max = 1.0f) {
    size_t nels = ggml_nelements(tensor);
    std::vector<float> data(nels);
    {
        // parallel initialization
        static const size_t n_threads = 1; // std::thread::hardware_concurrency();
        // static RNG initialization (revisit if n_threads stops being constant)
        static std::vector<std::default_random_engine> generators = []() {
            std::random_device rd;
            std::vector<std::default_random_engine> vec;
            vec.reserve(n_threads);
            for (size_t i = 0; i < n_threads; i++) { vec.emplace_back(10 + i*2); } // fixed seed
            // for (size_t i = 0; i < n_threads; i++) { vec.emplace_back(rd()); }
            return vec;
        }();

        auto init_thread = [&](size_t ith, size_t start, size_t end) {
            std::uniform_real_distribution<float> distribution(min, max);
            auto & gen = generators[ith];
            for (size_t i = start; i < end; i++) {
                data[i] = distribution(gen);
            }
        };

        std::vector<std::future<void>> tasks;
        tasks.reserve(n_threads);
        for (size_t i = 0; i < n_threads; i++) {
            size_t start =     i*nels/n_threads;
            size_t end   = (i+1)*nels/n_threads;
            tasks.push_back(std::async(std::launch::async, init_thread, i, start, end));
        }
        for (auto & t : tasks) {
            t.get();
        }
    }

    if (tensor->type == GGML_TYPE_F32 || tensor->type == GGML_TYPE_I32) {
        ggml_backend_tensor_set(tensor, data.data(), 0, nels * sizeof(float));
    } else if (ggml_is_quantized(tensor->type) || tensor->type == GGML_TYPE_F16 || tensor->type == GGML_TYPE_BF16) {
        GGML_ASSERT(nels % ggml_blck_size(tensor->type) == 0);

         // dummy importance matrix
        std::vector<float> imatrix(tensor->ne[0], 1.0f);
        const float * im = imatrix.data();
        if (!ggml_quantize_requires_imatrix(tensor->type)) {
            // when the imatrix is optional, we want to test both quantization with and without imatrix
            // use one of the random numbers to decide
            if (data[0] > 0.5f*(min + max)) {
                im = nullptr;
            }
        }
        const float * cqinfo = nullptr;
        std::vector<uint8_t> dataq(ggml_row_size(tensor->type, nels));
        {
            // parallel quantization by block
            size_t blck_size = ggml_blck_size(tensor->type);
            size_t n_blocks = nels / blck_size;

            auto quantize_thread = [&](size_t start, size_t end) {
                ggml_quantize_chunk(tensor->type, data.data(), dataq.data(),
                    start * blck_size, end - start, blck_size, im, cqinfo);
            };

            const size_t min_blocks_per_thread = 1;
            const size_t n_threads = std::min<size_t>(std::thread::hardware_concurrency()/2,
                                                      std::max<size_t>(1, n_blocks / min_blocks_per_thread));
            std::vector<std::future<void>> tasks;
            tasks.reserve(n_threads);
            for (size_t i = 0; i < n_threads; i++) {
                size_t start =     i*n_blocks/n_threads;
                size_t end   = (i+1)*n_blocks/n_threads;
                tasks.push_back(std::async(std::launch::async, quantize_thread, start, end));
            }
            for (auto & t : tasks) {
                t.get();
            }
        }
        ggml_backend_tensor_set(tensor, dataq.data(), 0, dataq.size());
    } else if (tensor->type == GGML_TYPE_I8 || tensor->type == GGML_TYPE_I16 || tensor->type == GGML_TYPE_I32) {
        // This is going to create some weird integers though.
        ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_I64) {
        // Integers with a size of 8 bytes can be set by mirroring the float data, the specific values are again not really meaningful.
        const size_t nbytes_half = ggml_nbytes(tensor)/2;
        ggml_backend_tensor_set(tensor, data.data(), 0*nbytes_half, nbytes_half);
        ggml_backend_tensor_set(tensor, data.data(), 1*nbytes_half, nbytes_half);
    } else {
        GGML_ABORT("fatal error");
    }
}

static void init_tensor_constant(ggml_tensor * tensor, float constant_value = 0.0f) {
    size_t nels = ggml_nelements(tensor);

    // 对于非量化或整数类型，直接设置常量值
    if (tensor->type == GGML_TYPE_F32 || tensor->type == GGML_TYPE_I32 ||
        tensor->type == GGML_TYPE_I8 || tensor->type == GGML_TYPE_I16 ||
        tensor->type == GGML_TYPE_I64) {

        // 创建指定类型的常量数据
        size_t type_size = ggml_type_size(tensor->type);
        std::vector<uint8_t> const_data(nels * type_size);

        // 根据类型填充常量值
        auto fill_constant = [&](auto * data, size_t count) {
            using T = std::decay_t<decltype(*data)>;
            T const_val = static_cast<T>(constant_value);
            std::fill_n(data, count, const_val);
        };

        if (tensor->type == GGML_TYPE_F32) {
            fill_constant(reinterpret_cast<float*>(const_data.data()), nels);
        } 
        else if (tensor->type == GGML_TYPE_I32) {
            fill_constant(reinterpret_cast<int32_t*>(const_data.data()), nels);
        }
        else if (tensor->type == GGML_TYPE_I16) {
            fill_constant(reinterpret_cast<int16_t*>(const_data.data()), nels);
        }
        else if (tensor->type == GGML_TYPE_I8) {
            fill_constant(reinterpret_cast<int8_t*>(const_data.data()), nels);
        }
        else if (tensor->type == GGML_TYPE_I64) {
            fill_constant(reinterpret_cast<int64_t*>(const_data.data()), nels);
        }
        
        // 设置张量数据
        ggml_backend_tensor_set(tensor, const_data.data(), 0, const_data.size());
    }
    // 处理量化类型
    else if (ggml_is_quantized(tensor->type) ||
             tensor->type == GGML_TYPE_F16 ||
             tensor->type == GGML_TYPE_BF16) {

        GGML_ASSERT(nels % ggml_blck_size(tensor->type) == 0);

        // 创建常量浮点数据
        std::vector<float> const_data(nels, constant_value);

        // 创建量化数据缓冲区
        std::vector<uint8_t> dataq(ggml_row_size(tensor->type, nels));

        // 定义量化分块函数
        auto quantize_chunk = [&](size_t start, size_t end) {
            // 没有实际的重要性矩阵
            const float * im = nullptr;
            const float * cqinfo = nullptr;
            float cqinfo_q16[2];
            if (tensor->type == GGML_TYPE_Q16_SA) {
                // choose scale so that constant_value quantizes to integer 1 (or 0 if constant is 0)
                // float scale = (constant_value == 0.0f) ? 1.0f : constant_value;
                float scale = 1e-4f;
                float zp    = 0.0f;
                cqinfo_q16[0] = scale;
                cqinfo_q16[1] = zp;
                cqinfo = cqinfo_q16;
            }
            
            ggml_quantize_chunk(
                tensor->type, 
                const_data.data(),   // 常量输入数据
                dataq.data(),        // 量化输出数据
                start * ggml_blck_size(tensor->type), 
                end - start, 
                ggml_blck_size(tensor->type), 
                im, 
                cqinfo
            );
        };

        // 并行量化
        size_t blck_size = ggml_blck_size(tensor->type);
        size_t n_blocks = nels / blck_size;

        const size_t min_blocks_per_thread = 1;
        const size_t n_threads = std::min<size_t>(
            std::thread::hardware_concurrency()/2,
            std::max<size_t>(1, n_blocks / min_blocks_per_thread)
        );

        std::vector<std::future<void>> tasks;
        tasks.reserve(n_threads);

        for (size_t i = 0; i < n_threads; i++) {
            size_t start = i * n_blocks / n_threads;
            size_t end = (i+1) * n_blocks / n_threads;
            tasks.push_back(std::async(std::launch::async, quantize_chunk, start, end));
        }

        for (auto & t : tasks) {
            t.get();
        }

        // 设置量化张量数据
        ggml_backend_tensor_set(tensor, dataq.data(), 0, dataq.size());
    } 
    else {
        // 不支持的张量类型
        GGML_ABORT("Unsupported tensor type in init_tensor_constant");
    }
}

static std::vector<float> tensor_to_float(const ggml_tensor * t) {
    std::vector<float> tv;
    tv.reserve(ggml_nelements(t));

    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));

    const auto * tt = ggml_get_type_traits(t->type);
    size_t bs = ggml_blck_size(t->type);
    std::vector<float> vq(ggml_blck_size(t->type));
    bool quantized = ggml_is_quantized(t->type);

    // access elements by index to avoid gaps in views
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
                for (int64_t i0 = 0; i0 < t->ne[0]; i0 += bs) {
                    size_t i = i3*t->nb[3] + i2*t->nb[2] + i1*t->nb[1] + i0/bs*t->nb[0];
                    if (t->type == GGML_TYPE_F16) {
                        tv.push_back(ggml_fp16_to_fp32(*(ggml_fp16_t*)&buf[i]));
                    } else if (t->type == GGML_TYPE_BF16) {
                        tv.push_back(ggml_bf16_to_fp32(*(ggml_bf16_t*)&buf[i]));
                    } else if (t->type == GGML_TYPE_F32) {
                        tv.push_back(*(float *) &buf[i]);
                    } else if (t->type == GGML_TYPE_I64) {
                        tv.push_back((float)*(int64_t *) &buf[i]);
                    } else if (t->type == GGML_TYPE_I32) {
                        tv.push_back((float)*(int32_t *) &buf[i]);
                    } else if (t->type == GGML_TYPE_I16) {
                        tv.push_back((float)*(int16_t *) &buf[i]);
                    } else if (t->type == GGML_TYPE_I8) {
                        tv.push_back((float)*(int8_t *) &buf[i]);
                    } else if (quantized) {
                        tt->to_float(&buf[i], vq.data(), bs);
                        tv.insert(tv.end(), vq.begin(), vq.end());
                    } else {
                        GGML_ABORT("fatal error");
                    }
                }
            }
        }
    }

    return tv;
}

static void init_tensor_reference(ggml_tensor * tensor, ggml_tensor * tensor_ref) {
    size_t nels = ggml_nelements(tensor);
    size_t nels_ref = ggml_nelements(tensor_ref);
    GGML_ASSERT(nels == nels_ref);
    std::vector<float> data = tensor_to_float(tensor_ref);

    if (tensor->type == GGML_TYPE_F32 || tensor->type == GGML_TYPE_I32) {
        ggml_backend_tensor_set(tensor, data.data(), 0, nels * sizeof(float));
    } else if (ggml_is_quantized(tensor->type) || tensor->type == GGML_TYPE_F16 || tensor->type == GGML_TYPE_BF16) {
        GGML_ASSERT(nels % ggml_blck_size(tensor->type) == 0);

         // dummy importance matrix
        std::vector<float> imatrix(tensor->ne[0], 1.0f);
        const float * im =  nullptr; // imatrix.data();

        const float * cqinfo = nullptr;
        std::vector<uint8_t> dataq(ggml_row_size(tensor->type, nels));
        const int64_t nelements_matrix = tensor->ne[0] * tensor->ne[1];
        const int64_t row_size = ggml_row_size(tensor->type, tensor->ne[0]);
        for (int i = 0; i < tensor->ne[2] * tensor->ne[3]; ++i) {
            const float * f32_data_03 = data.data() + i * nelements_matrix;
            void * new_data_03 = (char *)dataq.data() + row_size * i * tensor->ne[1];            
            ggml_quantize_chunk(tensor->type, f32_data_03, new_data_03, 0, tensor->ne[1], tensor->ne[0], im, cqinfo);
        }

        ggml_backend_tensor_set(tensor, dataq.data(), 0, dataq.size());
    } else if (tensor->type == GGML_TYPE_I8 || tensor->type == GGML_TYPE_I16 || tensor->type == GGML_TYPE_I32) {
        // This is going to create some weird integers though.
        ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_I64) {
        // Integers with a size of 8 bytes can be set by mirroring the float data, the specific values are again not really meaningful.
        const size_t nbytes_half = ggml_nbytes(tensor)/2;
        ggml_backend_tensor_set(tensor, data.data(), 0*nbytes_half, nbytes_half);
        ggml_backend_tensor_set(tensor, data.data(), 1*nbytes_half, nbytes_half);
    } else {
        GGML_ABORT("fatal error");
    }
}

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const float * a, const float * b, size_t n) {
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < n; i++) {
        float a_i = a[i];
        float b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    return mse_a_b / mse_a_0;
}

// maximum absolute asymmetry between a and b
// asymmetry: (a - b) / (a + b)
// This is more stable than relative error if one of the values fluctuates towards zero.
// n: number of values to compare.
// expected_vals: optional vector of expected values for a. If expected_vals is not empty, filter out all comparisons where
//     a does not match any of the expected values. Needed for noncontinuous gradients where the numerical calculation can fail.
static double mean_abs_asymm(const float * a, const float * b, const size_t n, const std::vector<float> & expected_vals) {
    double sum = 0.0f;

    size_t nvalid = 0;
    for (size_t i = 0; i < n; i++) {
        if (!expected_vals.empty()) {
            bool matches_any = false;
            for (const float & ev : expected_vals) {
                if (fabsf(a[i] - ev) < 1e-3f) {
                    matches_any = true;
                    break;
                }
            }
            if (!matches_any) {
                continue;
            }
        }

        const float asymm = (a[i] - b[i]) / (a[i] + b[i]);

        sum += fabsf(asymm);
        nvalid++;
    }

    return sum/nvalid;
}

// utils for printing the variables of the test cases

template<typename T>
static std::string var_to_str(const T & x) {
    return std::to_string(x);
}

template<typename T, size_t N>
static std::string var_to_str(const T (&x)[N]) {
    std::string s = "[";
    for (size_t i = 0; i < N; i++) {
        if (i > 0) {
            s += ",";
        }
        s += var_to_str(x[i]);
    }
    s += "]";
    return s;
}

template<typename T, size_t N>
static std::string var_to_str(const std::array<T, N> & x) {
    std::string s = "[";
    for (size_t i = 0; i < N; i++) {
        if (i > 0) {
            s += ",";
        }
        s += var_to_str(x[i]);
    }
    s += "]";
    return s;
}

static std::string var_to_str(ggml_type type) {
    return ggml_type_name(type);
}

static std::string var_to_str(ggml_prec prec) {
    return prec == GGML_PREC_F32 ? "f32" : "def";
}

static std::string var_to_str(ggml_op_pool pool) {
    switch (pool) {
        case GGML_OP_POOL_AVG:  return "avg";
        case GGML_OP_POOL_MAX:  return "max";
        default:                return std::to_string(pool);
    }
}

static std::string var_to_str(ggml_scale_mode mode) {
    switch (mode) {
        case GGML_SCALE_MODE_NEAREST:  return "nearest";
        case GGML_SCALE_MODE_BILINEAR: return "bilinear";
        default:                      return std::to_string(mode);
    }
}

#define VAR_TO_STR(x) (#x "=" + var_to_str(x))

#define VARS_TO_STR1(a) VAR_TO_STR(a)
#define VARS_TO_STR2(a, b) VAR_TO_STR(a) + "," + VAR_TO_STR(b)
#define VARS_TO_STR3(a, b, c) VAR_TO_STR(a) + "," + VARS_TO_STR2(b, c)
#define VARS_TO_STR4(a, b, c, d) VAR_TO_STR(a) + "," + VARS_TO_STR3(b, c, d)
#define VARS_TO_STR5(a, b, c, d, e) VAR_TO_STR(a) + "," + VARS_TO_STR4(b, c, d, e)
#define VARS_TO_STR6(a, b, c, d, e, f) VAR_TO_STR(a) + "," + VARS_TO_STR5(b, c, d, e, f)
#define VARS_TO_STR7(a, b, c, d, e, f, g) VAR_TO_STR(a) + "," + VARS_TO_STR6(b, c, d, e, f, g)
#define VARS_TO_STR8(a, b, c, d, e, f, g, h) VAR_TO_STR(a) + "," + VARS_TO_STR7(b, c, d, e, f, g, h)
#define VARS_TO_STR9(a, b, c, d, e, f, g, h, i) VAR_TO_STR(a) + "," + VARS_TO_STR8(b, c, d, e, f, g, h, i)
#define VARS_TO_STR10(a, b, c, d, e, f, g, h, i, j) VAR_TO_STR(a) + "," + VARS_TO_STR9(b, c, d, e, f, g, h, i, j)
#define VARS_TO_STR11(a, b, c, d, e, f, g, h, i, j, k) VAR_TO_STR(a) + "," + VARS_TO_STR10(b, c, d, e, f, g, h, i, j, k)
#define VARS_TO_STR12(a, b, c, d, e, f, g, h, i, j, k, l) VAR_TO_STR(a) + "," + VARS_TO_STR11(b, c, d, e, f, g, h, i, j, k, l)

#ifdef GGML_USE_SYCL
static bool inline _isinf(float f) {
    return (*(uint32_t *)&f & 0x7fffffff) == 0x7f800000;
}
#else
static bool inline _isinf(float f) { return std::isinf(f); }
#endif

// accept FLT_MAX as infinity
static bool isinf_or_max(float f) {
    return _isinf(f) || f == FLT_MAX || f == -FLT_MAX;
}

enum test_mode {
    MODE_TEST,
    MODE_PERF,
    MODE_GRAD,
};

enum test_type {
    TYPE_FP32,
    TYPE_SA4_16,
    TYPE_SA16_16,
    TYPE_COUNT,
};

struct test_case {
    virtual ~test_case() {}

    virtual std::string op_desc(ggml_tensor * t) {
        return ggml_op_desc(t);
    }

    virtual std::string vars() {
        return "";
    }

    virtual ggml_tensor * build_graph(ggml_context * ctx, test_type type_idx) = 0;

    virtual double max_nmse_err() {
        if (ttype == TYPE_SA4_16) {
            return 1e-3;
        } else {
            return 1e-7;
        }
    }

    virtual double max_maa_err() {
        return 1e-4;
    }

    virtual float grad_eps() {
        return 1e-1f;
    }

    // If false, estimate gradient with 2 points, neglects 3rd order derivative and higher.
    // If true,  estimate gradient with 4 points, neglects 5th order derivative and higher.
    virtual bool grad_precise() {
        return false;
    }

    // Skip gradient checks if total number of gradients to be checked is larger than this (to speed up the tests).
    virtual int64_t grad_nmax() {
        return 10000;
    }

    // No effect if empty.
    // If not empty, skip all gradient checks where the numerical result does not match any of the values.
    // Needed for dealing with noncontinuous gradients (e.g. ReLU) where estimation using finite differences is unreliable.
    virtual std::vector<float> grad_expect() {
        return {};
    }

    virtual size_t op_size(ggml_tensor * t) {
        size_t size = ggml_nbytes(t);
        // add source tensors
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (t->src[i] != NULL) {
                size += ggml_nbytes(t->src[i]);
            }
        }
        return size;
    }

    virtual uint64_t op_flops(ggml_tensor * t) {
        GGML_UNUSED(t);
        return 0;
    }

    struct ggml_type_traits {
        ggml_context * ctx;        
        ggml_cgraph * gf;
        ggml_type type_a;
        ggml_type type_b;
    };

    struct ggml_type_traits type_traits[TYPE_COUNT] = {
        [TYPE_FP32] = {
            /*.ctx            =*/ nullptr,
            /*.gf             =*/ nullptr,
            /*.type_a         =*/ GGML_TYPE_F32,
            /*.type_b         =*/ GGML_TYPE_F32,
        },
        [TYPE_SA4_16] = {
            /*.ctx            =*/ nullptr,
            /*.gf             =*/ nullptr,
            /*.type_a         =*/ GGML_TYPE_Q4_SA,
            /*.type_b         =*/ GGML_TYPE_Q16_SA,
        },    
        [TYPE_SA16_16] = {
            /*.ctx            =*/ nullptr,
            /*.gf             =*/ nullptr,
            /*.type_a         =*/ GGML_TYPE_Q16_SA,
            /*.type_b         =*/ GGML_TYPE_Q16_SA,
        },

    }; // 0: fp32, 1: sa

    test_mode mode;
    test_type ttype;

    virtual bool eval(ggml_backend_t backend, const char * op_name) {
        return false;
        GGML_UNUSED(backend);
        GGML_UNUSED(op_name);
    }

    virtual void initialize_tensors() {
        ggml_context * ctx_ref = type_traits[TYPE_FP32].ctx;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_ref); t != nullptr; t = ggml_get_next_tensor(ctx_ref, t)) {
            printf("ctx %d, init %s; ", TYPE_FP32, t->name);
            init_tensor_uniform(t);
        }
    }

    bool eval_build(ggml_backend_t backend, const char * op_name, const test_type type_idx) {
        mode = MODE_TEST;

        ggml_init_params params = {
            /* .mem_size = */ ggml_tensor_overhead()*128 + ggml_graph_overhead(),
            /* .mem_base = */ NULL,
            /* .no_alloc = */ true,
        };
        ggml_context * ctx = ggml_init(params);
        GGML_ASSERT(ctx);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * out = build_graph(ctx, type_idx);
        if (op_name != nullptr && op_desc(out) != op_name) {
            //printf("  %s: skipping\n", op_desc(out).c_str());
            ggml_free(ctx);
            return false;
        }
        printf("\n  %s(%s): \n", op_desc(out).c_str(), vars().c_str());
        fflush(stdout);

        // check if the backends support the ops
        bool supported = true;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (!ggml_backend_supports_op(backend, t)) {
                printf("not supported [%s] ", ggml_backend_name(backend));
                supported = false;
                break;
            }
        }

        if (!supported) {
            printf("\n");
            ggml_free(ctx);
            return false;
        }

        // allocate
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

        if (buf == NULL) {
            printf("failed to allocate tensors [%s] ", ggml_backend_name(backend));
            ggml_free(ctx);
            return false;
        }

        // build graph
        ggml_build_forward_expand(gf, out);

        type_traits[type_idx].ctx = ctx;
        type_traits[type_idx].gf = gf;

        return true;
    }
};


// ###################################
// ## Section 2: GGML Op Defintions ##
// ###################################


// GGML_OP_MUL_MAT
struct test_mul_mat : public test_case {
    const enum test_type ttype;
    const int64_t m;
    const int64_t n;
    const int64_t k;
    const std::array<int64_t, 2> bs;  // dims 3 and 4
    const std::array<int64_t, 2> nr;  // repeat in dims 3 and 4
    const std::array<int64_t, 4> per; // permutation of dimensions
    const bool v; // whether a and b are non-contiguous views

    std::string vars() override {
        return VARS_TO_STR8(ttype, m, n, k, bs, nr, per, v);
    }

    double max_nmse_err() {
        if (ttype == TYPE_SA4_16) {
            return 8e-3;
        } else {
            return 5e-4;
        }
    }

    test_mul_mat(test_type ttype = TYPE_SA16_16, int64_t m = 32, int64_t n = 32, int64_t k = 32,
            std::array<int64_t, 2> bs = {10, 10},
            std::array<int64_t, 2> nr = {2, 2},
            std::array<int64_t, 4> per = {0, 1, 2, 3},
            bool v = false)
        : ttype(ttype), m(m), n(n), k(k), bs(bs), nr(nr), per(per), v(v) {}

    ggml_tensor * build_graph(ggml_context * ctx, test_type type_idx) override {
        ggml_type type_a = type_traits[type_idx].type_a;
        ggml_type type_b = type_traits[type_idx].type_b;
        // C^T = A * B^T: (k, m) * (k, n) => (m, n)
        ggml_tensor * a;
        ggml_tensor * b;

        const int npermuted = (per[0] != 0) + (per[1] != 1) + (per[2] != 2) + (per[3] != 3);
        if (npermuted > 0) {
            GGML_ASSERT(npermuted == 2);
            GGML_ASSERT(!v); // not handled
            GGML_ASSERT(!ggml_is_quantized(type_a) || per[0] == 0);
            GGML_ASSERT(!ggml_is_quantized(type_b) || per[0] == 0);

            // Create tensors with the permuted dimensions, then permute them back to the dimensions given by m,n,k.
            const int64_t ne_a[4] = {k, m, bs[0],       bs[1]};
            const int64_t ne_b[4] = {k, n, bs[0]*nr[0], bs[1]*nr[1]};

            a = ggml_new_tensor_4d(ctx, type_a, ne_a[per[0]], ne_a[per[1]], ne_a[per[2]], ne_a[per[3]]);
            b = ggml_new_tensor_4d(ctx, type_b, ne_b[per[0]], ne_b[per[1]], ne_b[per[2]], ne_b[per[3]]);

            ggml_set_name(a, "a");
            ggml_set_name(b, "b");

            a = ggml_permute(ctx, a, per[0], per[1], per[2], per[3]);
            b = ggml_permute(ctx, b, per[0], per[1], per[2], per[3]);
            ggml_set_name(a, "a_permuted");
            ggml_set_name(b, "b_permuted");
        } else {
            if (v) {
                a = ggml_new_tensor_4d(ctx, type_a, k*2, m, bs[0],       bs[1]);
                b = ggml_new_tensor_4d(ctx, type_b, k*2, n, bs[0]*nr[0], bs[1]*nr[1]);

                a = ggml_view_4d(ctx, a, k, m, bs[0],       bs[1],       a->nb[1], a->nb[2], a->nb[3], 0);
                b = ggml_view_4d(ctx, b, k, n, bs[0]*nr[0], bs[1]*nr[1], b->nb[1], b->nb[2], b->nb[3], 0);
            } else {
                a = ggml_new_tensor_4d(ctx, type_a, k, m, bs[0],       bs[1]);
                b = ggml_new_tensor_4d(ctx, type_b, k, n, bs[0]*nr[0], bs[1]*nr[1]);

            }
            ggml_set_name(a, "a");
            ggml_set_name(b, "b");
        }

        ggml_tensor * out = ggml_mul_mat(ctx, a, b);
        ggml_set_name(out, "out");

        return out;
    }

    virtual bool eval(ggml_backend_t backend, const char * op_name) override {
        // 1. build fp32 graph
        if (!eval_build(backend, op_name, TYPE_FP32)) {
            printf("faild to build eval build ctx %d for op: %s\n", TYPE_FP32, op_name);
            return false;
        }
        // 2. init tensors for reference graph (fp32)
        initialize_tensors();

        // 3. build ttype graph
        if (!eval_build(backend, op_name, ttype)) {
            printf("faild to build eval build ctx %d for op: %s\n", ttype, op_name);
            return false;
        }

        struct callback_userdata {
            bool   ok;
            double max_err;
            test_type ttype;
            test_type ttype_ref;
        };
        // 4. init tensors for ttype graph, using reference graph
        auto init_callback = [](int index, ggml_tensor * t1, ggml_tensor * t2, void * user_data) -> bool {
            callback_userdata * ud = (callback_userdata *) user_data;
            const test_type type1 = ud->ttype_ref;
            const test_type type2 = ud->ttype;
            std::vector<float> f1;
            std::vector<float> f2;
            double err;          
            if (t1->src[0] && t2->src[0]) {
                init_tensor_reference(t2->src[0], t1->src[0]);
                f1 = tensor_to_float(t1->src[0]);
                f2 = tensor_to_float(t2->src[0]);
                err = nmse(f1.data(), f2.data(), f1.size());
                printf("ctx %d, init %s src0 from ctx %d %s, err: %9.6f; ", type2, t2->name, type1, t1->name, err);
            }
            if (t1->src[1] && t2->src[1]) {                       
                init_tensor_reference(t2->src[1], t1->src[1]);
                f1 = tensor_to_float(t1->src[1]);
                f2 = tensor_to_float(t2->src[1]); 
                err = nmse(f1.data(), f2.data(), f1.size());
                printf("ctx %d, init %s src1 from ctx %d %s, err: %9.6f; ", type2, t2->name, type1, t1->name, err);
            }
            if (t1 && t2) {
                init_tensor_reference(t2, t1);
                f1 = tensor_to_float(t1);
                f2 = tensor_to_float(t2);
                err = nmse(f1.data(), f2.data(), f1.size());
                printf("ctx %d, init %s dst from ctx %d %s, err: %9.6f; ", type2, t2->name, type1, t1->name, err);
            }
            // for (int i = 0; i < (int) f2.size(); i++) {
            //     printf("%5d %9.6f %9.6f, diff = %9.6f\n", i, f1[i], f2[i], f1[i] - f2[i]);
            // }
            // fflush(stdout);
            return true;
            GGML_UNUSED(index);
        };
        // 5. compare precision between ttype graph and fp32 graph
        auto callback = [](int index, ggml_tensor * t1, ggml_tensor * t2, void * user_data) -> bool {
            callback_userdata * ud = (callback_userdata *) user_data;
            const test_type type1 = ud->ttype_ref;
            const test_type type2 = ud->ttype;

            std::vector<float> f1 = tensor_to_float(t1);
            std::vector<float> f2 = tensor_to_float(t2);

            for (size_t i = 0; i < f1.size(); i++) {
                // check for nans
                if (std::isnan(f1[i]) || std::isnan(f2[i])) {
                    printf("[%s] NaN at index %zu (%d=%f %d=%f) ", ggml_op_desc(t1), i, type1, f1[i], type2, f2[i]);
                    ud->ok = false;
                    return true;
                }
                // check for infs: both must be inf of the same sign, or both must be finite
                if (isinf_or_max(f1[i]) || isinf_or_max(f2[i])) {
                    if (isinf_or_max(f1[i]) && isinf_or_max(f2[i])) {
                        if (std::signbit(f1[i]) != std::signbit(f2[i])) {
                            printf("[%s] inf sign mismatch: %d=%f %d=%f ", ggml_op_desc(t1), type1, f1[i], type2, f2[i]);
                            ud->ok = false;
                            return true;
                        }
                    } else {
                        printf("[%s] inf mismatch: %d=%f %d=%f ", ggml_op_desc(t1), type1, f1[i], type2, f2[i]);
                        ud->ok = false;
                        return true;
                    }
                }
            }

            double err = nmse(f1.data(), f2.data(), f1.size());
            if (err > ud->max_err) {
                printf("[%s] NMSE = %.9f > %.9f ", ggml_op_desc(t1), err, ud->max_err);
                for (int i = 0; i < (int) f1.size(); i++) {
                   printf("%5d %9.6f %9.6f, diff = %9.6f\n", i, f1[i], f2[i], f1[i] - f2[i]);
                }
                printf("\n");
                //exit(1);
                ud->ok = false;
            }
            return true;

            GGML_UNUSED(index);
        };

        ggml_cgraph * gf_ref = type_traits[TYPE_FP32].gf;
        ggml_cgraph * gf = type_traits[ttype].gf;

        callback_userdata ud {
            true,
            max_nmse_err(),
            ttype,
            TYPE_FP32,
        };

        const bool cmp_ok = ggml_backend_compare_graph_dtype(backend, gf_ref, gf, init_callback, callback, &ud);

        if (!cmp_ok || !ud.ok) {
            printf("test type %d compare failed \n", ttype);
        }

        ggml_free(type_traits[TYPE_FP32].ctx);
        ggml_free(type_traits[ttype].ctx);

        // printf("\033[1;31mOK\033[0m\n");
        return cmp_ok;
    }
};

enum llm_norm_type {
    LLM_NORM,
    LLM_NORM_RMS,
};

// GGML_OP_RMS_NORM
struct test_rms_norm : public test_case {
    const enum test_type ttype;
    const std::array<int64_t, 4> ne;
    const bool v; // whether a is a non-contiguous view
    const float eps;

    std::string vars() override {
        return VARS_TO_STR4(ttype, ne, v, eps);
    }

    double max_nmse_err() {
        if (ttype == TYPE_SA16_16) {
            return 1e-3;
        } else {
            return 1e-5;
        }
    }

    test_rms_norm(test_type ttype = TYPE_FP32,
            std::array<int64_t, 4> ne = {64, 5, 4, 3},
            bool v = false,
            float eps = 1e-6f)
        : ttype(ttype), ne(ne), v(v), eps(eps) {}

    ggml_tensor * build_graph(ggml_context * ctx, test_type type_idx) override {
        ggml_type type_a = type_traits[type_idx].type_a;
        ggml_type type_b = type_traits[type_idx].type_b;
        ggml_tensor * a = ggml_new_tensor(ctx, type_b, 4, ne.data());
        // std::array<int64_t, 4> gamma_ne = {ne[0], 1, ne[2], ne[3]};
        std::array<int64_t, 4> gamma_ne = {ne[0], 1, 1, 1};
        // TODO: 加上gamma不为1的方式
        // TODO: 什么情况下会为true
        ggml_tensor * gamma = NULL;
        ggml_set_param(a);
        ggml_set_name(a, "a");
        if (type_idx == TYPE_SA4_16 || type_idx == TYPE_SA16_16) {
            gamma = ggml_new_tensor(ctx, type_a, 4, gamma_ne.data());
            ggml_set_name(gamma, "gamma");
        }
        if (v) {
            a = ggml_view_4d(ctx, a, a->ne[0]/2, a->ne[1]/2, a->ne[2]/2, a->ne[3]/2, a->nb[1], a->nb[2], a->nb[3], 0);
            ggml_set_name(a, "view of a");
        }

        ggml_tensor * out = NULL;
        if (type_idx == TYPE_SA4_16 || type_idx == TYPE_SA16_16) {
            // 构建用于定点除法的查找表 (LUT)，参考 src/llama-model.cpp
            const int ltu_min_value = 1;
            const int ltu_max_value = 65536;
            const int ltu_size      = ltu_max_value - ltu_min_value + 1;
            // 这里按参考实现分配：以 I32 类型，长度为字节数（元素个数）
            ggml_tensor * lut_inv = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t)ltu_size * (int64_t)sizeof(lut_cell_t));
            ggml_set_name(lut_inv, "lut_inv");
            // op_params 存放可用范围，实际数据在 init_callback 中填充
            lut_inv->op_params[0] = ltu_min_value;
            lut_inv->op_params[1] = ltu_max_value;
            out = ggml_rms_norm_q(ctx, a, gamma, lut_inv, eps);
        } else {
            out = ggml_rms_norm(ctx, a, eps);
        }

        ggml_set_name(out, "out");

        return out;
    }

    void initialize_tensors() override {
        ggml_context * ctx_ref = type_traits[TYPE_FP32].ctx;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_ref); t != nullptr; t = ggml_get_next_tensor(ctx_ref, t)) {
            printf("ctx %d, init %s; ", TYPE_FP32, t->name);
            init_tensor_uniform(t, -10.f, 10.f);
        }
    }

    virtual bool eval(ggml_backend_t backend, const char * op_name) override {
        // 1. build fp32 graph
        if (!eval_build(backend, op_name, TYPE_FP32)) {
            printf("faild to build eval build ctx %d for op: %s\n", TYPE_FP32, op_name);
            return false;
        }
        // 2. init tensors for reference graph (fp32)
        initialize_tensors();

        // 3. build ttype graph
        if (!eval_build(backend, op_name, ttype)) {
            printf("faild to build eval build ctx %d for op: %s\n", ttype, op_name);
            return false;
        }

        struct callback_userdata {
            bool   ok;
            double max_err;
            test_type ttype;
            test_type ttype_ref;
        };
        // 4. init tensors for ttype graph, using reference graph
        auto init_callback = [](int index, ggml_tensor * t1, ggml_tensor * t2, void * user_data) -> bool {
            callback_userdata * ud = (callback_userdata *) user_data;
            const test_type type1 = ud->ttype_ref;
            const test_type type2 = ud->ttype;
            std::vector<float> f1;
            std::vector<float> f2;
            double err;
            if (t1->src[0] && t2->src[0]) {
                init_tensor_reference(t2->src[0], t1->src[0]);
                f1 = tensor_to_float(t1->src[0]);
                f2 = tensor_to_float(t2->src[0]);
                err = nmse(f1.data(), f2.data(), f1.size());
                printf("ctx %d, init %s src0 from ctx %d %s, err: %9.6f; ", type2, t2->name, type1, t1->name, err);
            }
            if (t1->src[1] == NULL && t2->src[1]) {
                float value = 1.0f;
                init_tensor_constant(t2->src[1], value);
                printf("ctx %d, init %s src1 with constant %9.6f; ", type2, t2->name, value);
            }
            // 初始化 LUT（src2 = lut_inv），参考 src/llama-model.cpp
            if (t2->src[2]) {
                const int ltu_min_value = 1;
                const int ltu_max_value = 65536;
                const int ltu_size      = ltu_max_value - ltu_min_value + 1;
                lut_cell_t ltu[ltu_size];
                for (int x = ltu_min_value; x <= ltu_max_value; x++) {
                    double inv = 1.0 / (double)x;
                    int exp_n;
                    double m0 = frexp(inv, &exp_n);
                    double scaled = m0 * (double)(1ULL << 15);
                    int16_t m16;
                    if (scaled < (double)INT16_MAX) {
                        m16 = (int16_t)llround(scaled);
                    } else {
                        m16 = INT16_MAX;
                    }
                    ltu[x - ltu_min_value] = { (int16_t)m16, (int16_t)exp_n };
                }
                t2->src[2]->op_params[0] = ltu_min_value;
                t2->src[2]->op_params[1] = ltu_max_value;
                ggml_backend_tensor_set(t2->src[2], (void *)ltu, 0, (size_t)ltu_size * sizeof(lut_cell_t));
                printf("ctx %d, init %s src2 LUT[%d,%d]; ", type2, t2->name, ltu_min_value, ltu_max_value);
            }
            if (t1 && t2) {
                init_tensor_reference(t2, t1);
                f1 = tensor_to_float(t1);
                f2 = tensor_to_float(t2); 
                err = nmse(f1.data(), f2.data(), f1.size());
                printf("ctx %d, init %s dst from ctx %d %s, err: %9.6f; ", type2, t2->name, type1, t1->name, err);              
            }
            // for (int i = 0; i < (int) f2.size(); i++) {
            //     printf("%5d %9.6f %9.6f, diff = %9.6f\n", i, f1[i], f2[i], f1[i] - f2[i]);
            // }
            // fflush(stdout);
            return true;
            GGML_UNUSED(index);
        };
        // 5. compare precision between ttype graph and fp32 graph
        auto callback = [](int index, ggml_tensor * t1, ggml_tensor * t2, void * user_data) -> bool {
            callback_userdata * ud = (callback_userdata *) user_data;
            const test_type type1 = ud->ttype_ref;
            const test_type type2 = ud->ttype;

            std::vector<float> f1 = tensor_to_float(t1);
            std::vector<float> f2 = tensor_to_float(t2);

            for (size_t i = 0; i < f1.size(); i++) {
                // check for nans
                if (std::isnan(f1[i]) || std::isnan(f2[i])) {
                    printf("[%s] NaN at index %zu (%d=%f %d=%f) ", ggml_op_desc(t1), i, type1, f1[i], type2, f2[i]);
                    ud->ok = false;
                    return true;
                }
                // check for infs: both must be inf of the same sign, or both must be finite
                if (isinf_or_max(f1[i]) || isinf_or_max(f2[i])) {
                    if (isinf_or_max(f1[i]) && isinf_or_max(f2[i])) {
                        if (std::signbit(f1[i]) != std::signbit(f2[i])) {
                            printf("[%s] inf sign mismatch: %d=%f %d=%f ", ggml_op_desc(t1), type1, f1[i], type2, f2[i]);
                            ud->ok = false;
                            return true;
                        }
                    } else {
                        printf("[%s] inf mismatch: %d=%f %d=%f ", ggml_op_desc(t1), type1, f1[i], type2, f2[i]);
                        ud->ok = false;
                        return true;
                    }
                }
            }

            double err = nmse(f1.data(), f2.data(), f1.size());
            if (err > ud->max_err) {
                printf("[%s] NMSE = %.9f > %.9f \n", ggml_op_desc(t1), err, ud->max_err);
                for (int i = 0; i < (int) f1.size(); i++) {
                   printf("%5d %9.6f %9.6f, diff = %9.6f\n", i, f1[i], f2[i], f1[i] - f2[i]);
                }
                printf("\n");
                //exit(1);
                ud->ok = false;
            }
            return true;

            GGML_UNUSED(index);
        };

        ggml_cgraph * gf_ref = type_traits[TYPE_FP32].gf;
        ggml_cgraph * gf = type_traits[ttype].gf;

        callback_userdata ud {
            true,
            max_nmse_err(),
            ttype,
            TYPE_FP32,
        };

        const bool cmp_ok = ggml_backend_compare_graph_dtype(backend, gf_ref, gf, init_callback, callback, &ud);

        if (!cmp_ok || !ud.ok) {
            printf("test type %d compare failed \n", ttype);
        }

        ggml_free(type_traits[TYPE_FP32].ctx);
        ggml_free(type_traits[ttype].ctx);

        // printf("\033[1;31mOK\033[0m\n");
        return cmp_ok;
    }

};

struct test_silu_q : public test_case {
    const enum test_type ttype;
    const std::array<int64_t, 4> ne;
    const float data_range;  // 新增：数据范围参数

    std::string vars() override {
        return VARS_TO_STR3(ttype, ne, data_range);
    }

    double max_nmse_err() override {
        if (ttype == TYPE_SA16_16) {
            return 1e-5;
        } else {
            return 1e-5;
        }
    }

    test_silu_q(test_type ttype = TYPE_SA16_16,
                std::array<int64_t, 4> ne = {64, 5, 1, 1},
                float data_range = 8.0f)  // 新增：默认范围为 8.0f
        : ttype(ttype), ne(ne), data_range(data_range) {}

    ggml_tensor * build_graph(ggml_context * ctx, test_type type_idx) override {
        ggml_type type_a = type_traits[type_idx].type_a;
        ggml_tensor * a = ggml_new_tensor(ctx, type_a, 4, ne.data());
        ggml_set_name(a, "a");
        ggml_tensor * out;
        if (type_idx == TYPE_FP32) {
            out = ggml_silu(ctx, a);
        } else {
            out = ggml_silu_q(ctx, a);
        }
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors() override {
        // 参考图 FP32，使用动态数据范围
        ggml_context * ctx_ref = type_traits[TYPE_FP32].ctx;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_ref); t != nullptr; t = ggml_get_next_tensor(ctx_ref, t)) {
            printf("ctx %d, init %s, range [%.1f, %.1f]; ", TYPE_FP32, t->name, -data_range, data_range);
            init_tensor_uniform(t, -data_range, data_range);
        }
    }

    virtual bool eval(ggml_backend_t backend, const char * op_name) override {
        // 1. fp32 graph
        if (!eval_build(backend, op_name, TYPE_FP32)) return false;
        initialize_tensors();
        // 2. q graph
        if (!eval_build(backend, op_name, ttype)) return false;

        struct callback_userdata {
            bool   ok;
            double max_err;
            test_type ttype;
            test_type ttype_ref;
        };

        auto init_callback = [](int index, ggml_tensor * t1, ggml_tensor * t2, void * user_data) -> bool {
            callback_userdata * ud = (callback_userdata *) user_data;
            const test_type type1 = ud->ttype_ref; // FP32 ctx
            const test_type type2 = ud->ttype;     // Q ctx
            if (t1->src[0] && t2->src[0]) {
                init_tensor_reference(t2->src[0], t1->src[0]);
                printf("ctx %d, init %s src0 from ctx %d; ", type2, t2->name, type1);
            }
            
            if (t1 && t2) {
                init_tensor_reference(t2, t1);
                printf("ctx %d, init %s dst from ctx %d; ", type2, t2->name, type1);
            }
            return true;
            GGML_UNUSED(index);
        };

        auto callback = [](int index, ggml_tensor * t1, ggml_tensor * t2, void * user_data) -> bool {
            callback_userdata * ud = (callback_userdata *) user_data;
            const test_type type1 = ud->ttype_ref;
            const test_type type2 = ud->ttype;
            std::vector<float> f1 = tensor_to_float(t1);
            std::vector<float> f2 = tensor_to_float(t2);
            for (size_t i = 0; i < f1.size(); i++) {
                if (std::isnan(f1[i]) || std::isnan(f2[i])) {
                    printf("[%s] NaN at %zu (%d=%f %d=%f) ", ggml_op_desc(t1), i, type1, f1[i], type2, f2[i]);
                    ud->ok = false; return true;
                }
                if (isinf_or_max(f1[i]) || isinf_or_max(f2[i])) {
                    if (!(isinf_or_max(f1[i]) && isinf_or_max(f2[i]) && std::signbit(f1[i]) == std::signbit(f2[i]))) {
                        printf("[%s] inf mismatch: %d=%f %d=%f ", ggml_op_desc(t1), type1, f1[i], type2, f2[i]);
                        ud->ok = false; return true;
                    }
                }
            }
            double err = nmse(f1.data(), f2.data(), f1.size());
            if (err > ud->max_err) {
                printf("[%s] NMSE = %.9f > %.9f \n", ggml_op_desc(t1), err, ud->max_err);
                // for (int i = 0; i < (int) f1.size(); i++) {
                //    printf("%5d %9.6f %9.6f, diff = %9.6f\n", i, f1[i], f2[i], f1[i] - f2[i]);
                // }
                // printf("\n");
                ud->ok = false;
            }
            return true;
            GGML_UNUSED(index);
        };

        ggml_cgraph * gf_ref = type_traits[TYPE_FP32].gf;
        ggml_cgraph * gf = type_traits[ttype].gf;
        callback_userdata ud { true, max_nmse_err(), ttype, TYPE_FP32 };
        const bool cmp_ok = ggml_backend_compare_graph_dtype(backend, gf_ref, gf, init_callback, callback, &ud);
        if (!cmp_ok || !ud.ok) {
            printf("test type %d compare failed \n", ttype);
        }
        ggml_free(type_traits[TYPE_FP32].ctx);
        ggml_free(type_traits[ttype].ctx);
        return ud.ok;
    }
};

struct test_mul : public test_case {
    const enum test_type ttype;
    const std::array<int64_t, 4> ne;
    const float data_range;

    std::string vars() override {
        return VARS_TO_STR3(ttype, ne, data_range);
    }

    double max_nmse_err() override {
        if (ttype == TYPE_SA4_16) {
            return 5e-3;
        } else if (ttype == TYPE_SA16_16) {
            return 1e-5;
        } else {
            return 1e-5;
        }
    }

    test_mul(test_type ttype = TYPE_SA16_16,
             std::array<int64_t, 4> ne = {64, 5, 1, 1},
             float data_range = 1.0f)
        : ttype(ttype), ne(ne), data_range(data_range) {}

    ggml_tensor * build_graph(ggml_context * ctx, test_type type_idx) override {
        ggml_type type_a = type_traits[type_idx].type_a;
        ggml_type type_b = type_traits[type_idx].type_b;
        
        ggml_tensor * a = ggml_new_tensor(ctx, type_a, 4, ne.data());
        ggml_tensor * b = ggml_new_tensor(ctx, type_b, 4, ne.data());
        ggml_set_name(a, "a");
        ggml_set_name(b, "b");
        
        ggml_tensor * out = ggml_mul(ctx, a, b);
        ggml_set_name(out, "out");
        
        return out;
    }

    void initialize_tensors() override {
        ggml_context * ctx_ref = type_traits[TYPE_FP32].ctx;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_ref); t != nullptr; t = ggml_get_next_tensor(ctx_ref, t)) {
            printf("ctx %d, init %s, range [%.1f, %.1f]; ", TYPE_FP32, t->name, -data_range, data_range);
            init_tensor_uniform(t, -data_range, data_range);
        }
    }

    virtual bool eval(ggml_backend_t backend, const char * op_name) override {
        // 1. fp32 graph
        if (!eval_build(backend, op_name, TYPE_FP32)) return false;
        initialize_tensors();
        // 2. q graph
        if (!eval_build(backend, op_name, ttype)) return false;

        struct callback_userdata {
            bool   ok;
            double max_err;
            test_type ttype;
            test_type ttype_ref;
        };

        auto init_callback = [](int index, ggml_tensor * t1, ggml_tensor * t2, void * user_data) -> bool {
            callback_userdata * ud = (callback_userdata *) user_data;
            const test_type type1 = ud->ttype_ref; // FP32 ctx
            const test_type type2 = ud->ttype;     // Q ctx
            std::vector<float> f1;
            std::vector<float> f2;
            double err;
            
            if (t1->src[0] && t2->src[0]) {
                init_tensor_reference(t2->src[0], t1->src[0]);
                f1 = tensor_to_float(t1->src[0]);
                f2 = tensor_to_float(t2->src[0]);
                err = nmse(f1.data(), f2.data(), f1.size());
                printf("ctx %d, init %s src0 from ctx %d %s, err: %9.6f; ", type2, t2->name, type1, t1->name, err);
            }
            if (t1->src[1] && t2->src[1]) {
                init_tensor_reference(t2->src[1], t1->src[1]);
                f1 = tensor_to_float(t1->src[1]);
                f2 = tensor_to_float(t2->src[1]);
                err = nmse(f1.data(), f2.data(), f1.size());
                printf("ctx %d, init %s src1 from ctx %d %s, err: %9.6f; ", type2, t2->name, type1, t1->name, err);
            }
            if (t1 && t2) {
                init_tensor_reference(t2, t1);
                f1 = tensor_to_float(t1);
                f2 = tensor_to_float(t2);
                err = nmse(f1.data(), f2.data(), f1.size());
                printf("ctx %d, init %s dst from ctx %d %s, err: %9.6f; ", type2, t2->name, type1, t1->name, err);
            }
            return true;
            GGML_UNUSED(index);
        };

        auto callback = [](int index, ggml_tensor * t1, ggml_tensor * t2, void * user_data) -> bool {
            callback_userdata * ud = (callback_userdata *) user_data;
            const test_type type1 = ud->ttype_ref;
            const test_type type2 = ud->ttype;
            std::vector<float> f1 = tensor_to_float(t1);
            std::vector<float> f2 = tensor_to_float(t2);
            
            for (size_t i = 0; i < f1.size(); i++) {
                if (std::isnan(f1[i]) || std::isnan(f2[i])) {
                    printf("[%s] NaN at %zu (%d=%f %d=%f) ", ggml_op_desc(t1), i, type1, f1[i], type2, f2[i]);
                    ud->ok = false; return true;
                }
                if (isinf_or_max(f1[i]) || isinf_or_max(f2[i])) {
                    if (!(isinf_or_max(f1[i]) && isinf_or_max(f2[i]) && std::signbit(f1[i]) == std::signbit(f2[i]))) {
                        printf("[%s] inf mismatch: %d=%f %d=%f ", ggml_op_desc(t1), type1, f1[i], type2, f2[i]);
                        ud->ok = false; return true;
                    }
                }
            }
            double err = nmse(f1.data(), f2.data(), f1.size());
            if (err > ud->max_err) {
                printf("[%s] NMSE = %.9f > %.9f \n", ggml_op_desc(t1), err, ud->max_err);
                for (int i = 0; i < (int) f1.size() && i < 10; i++) {
                   printf("%5d %9.6f %9.6f, diff = %9.6f\n", i, f1[i], f2[i], f1[i] - f2[i]);
                }
                ud->ok = false;
            }
            return true;
            GGML_UNUSED(index);
        };

        ggml_cgraph * gf_ref = type_traits[TYPE_FP32].gf;
        ggml_cgraph * gf = type_traits[ttype].gf;
        callback_userdata ud { true, max_nmse_err(), ttype, TYPE_FP32 };
        const bool cmp_ok = ggml_backend_compare_graph_dtype(backend, gf_ref, gf, init_callback, callback, &ud);
        if (!cmp_ok || !ud.ok) {
            printf("test type %d compare failed \n", ttype);
        }
        ggml_free(type_traits[TYPE_FP32].ctx);
        ggml_free(type_traits[ttype].ctx);
        return ud.ok;
    }
};

struct test_add : public test_case {
    const enum test_type ttype;
    const std::array<int64_t, 4> ne;
    const float data_range;

    std::string vars() override {
        return VARS_TO_STR3(ttype, ne, data_range);
    }

    double max_nmse_err() override {
        if (ttype == TYPE_SA16_16) {
            return 1e-5;
        } else {
            return 1e-5;
        }
    }

    test_add(test_type ttype = TYPE_SA16_16,
             std::array<int64_t, 4> ne = {64, 5, 1, 1},
             float data_range = 1.0f)
        : ttype(ttype), ne(ne), data_range(data_range) {}

    ggml_tensor * build_graph(ggml_context * ctx, test_type type_idx) override {
        ggml_type type_a = type_traits[type_idx].type_a;
        ggml_type type_b = type_traits[type_idx].type_b;
        
        ggml_tensor * a = ggml_new_tensor(ctx, type_a, 4, ne.data());
        ggml_tensor * b = ggml_new_tensor(ctx, type_b, 4, ne.data());
        ggml_set_name(a, "a");
        ggml_set_name(b, "b");
        
        ggml_tensor * out = ggml_add(ctx, a, b);
        ggml_set_name(out, "out");
        
        return out;
    }

    void initialize_tensors() override {
        ggml_context * ctx_ref = type_traits[TYPE_FP32].ctx;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_ref); t != nullptr; t = ggml_get_next_tensor(ctx_ref, t)) {
            printf("ctx %d, init %s, range [%.1f, %.1f]; ", TYPE_FP32, t->name, -data_range, data_range);
            init_tensor_uniform(t, -data_range, data_range);
        }
    }

    virtual bool eval(ggml_backend_t backend, const char * op_name) override {
        // 1. fp32 graph
        if (!eval_build(backend, op_name, TYPE_FP32)) return false;
        initialize_tensors();
        // 2. q graph
        if (!eval_build(backend, op_name, ttype)) return false;

        struct callback_userdata {
            bool   ok;
            double max_err;
            test_type ttype;
            test_type ttype_ref;
        };

        auto init_callback = [](int index, ggml_tensor * t1, ggml_tensor * t2, void * user_data) -> bool {
            callback_userdata * ud = (callback_userdata *) user_data;
            const test_type type1 = ud->ttype_ref; // FP32 ctx
            const test_type type2 = ud->ttype;     // Q ctx
            std::vector<float> f1;
            std::vector<float> f2;
            double err;
            
            if (t1->src[0] && t2->src[0]) {
                init_tensor_reference(t2->src[0], t1->src[0]);
                f1 = tensor_to_float(t1->src[0]);
                f2 = tensor_to_float(t2->src[0]);
                err = nmse(f1.data(), f2.data(), f1.size());
                printf("ctx %d, init %s src0 from ctx %d %s, err: %9.6f; ", type2, t2->name, type1, t1->name, err);
            }
            if (t1->src[1] && t2->src[1]) {
                init_tensor_reference(t2->src[1], t1->src[1]);
                f1 = tensor_to_float(t1->src[1]);
                f2 = tensor_to_float(t2->src[1]);
                err = nmse(f1.data(), f2.data(), f1.size());
                printf("ctx %d, init %s src1 from ctx %d %s, err: %9.6f; ", type2, t2->name, type1, t1->name, err);
            }
            if (t1 && t2) {
                init_tensor_reference(t2, t1);
                f1 = tensor_to_float(t1);
                f2 = tensor_to_float(t2);
                err = nmse(f1.data(), f2.data(), f1.size());
                printf("ctx %d, init %s dst from ctx %d %s, err: %9.6f; ", type2, t2->name, type1, t1->name, err);
            }
            return true;
            GGML_UNUSED(index);
        };

        auto callback = [](int index, ggml_tensor * t1, ggml_tensor * t2, void * user_data) -> bool {
            callback_userdata * ud = (callback_userdata *) user_data;
            const test_type type1 = ud->ttype_ref;
            const test_type type2 = ud->ttype;
            std::vector<float> f1 = tensor_to_float(t1);
            std::vector<float> f2 = tensor_to_float(t2);
            
            for (size_t i = 0; i < f1.size(); i++) {
                if (std::isnan(f1[i]) || std::isnan(f2[i])) {
                    printf("[%s] NaN at %zu (%d=%f %d=%f) ", ggml_op_desc(t1), i, type1, f1[i], type2, f2[i]);
                    ud->ok = false; return true;
                }
                if (isinf_or_max(f1[i]) || isinf_or_max(f2[i])) {
                    if (!(isinf_or_max(f1[i]) && isinf_or_max(f2[i]) && std::signbit(f1[i]) == std::signbit(f2[i]))) {
                        printf("[%s] inf mismatch: %d=%f %d=%f ", ggml_op_desc(t1), type1, f1[i], type2, f2[i]);
                        ud->ok = false; return true;
                    }
                }
            }
            double err = nmse(f1.data(), f2.data(), f1.size());
            if (err > ud->max_err) {
                printf("[%s] NMSE = %.9f > %.9f \n", ggml_op_desc(t1), err, ud->max_err);
                for (int i = 0; i < (int) f1.size() && i < 10; i++) {
                   printf("%5d %9.6f %9.6f, diff = %9.6f\n", i, f1[i], f2[i], f1[i] - f2[i]);
                }
                ud->ok = false;
            }
            return true;
            GGML_UNUSED(index);
        };

        ggml_cgraph * gf_ref = type_traits[TYPE_FP32].gf;
        ggml_cgraph * gf = type_traits[ttype].gf;
        callback_userdata ud { true, max_nmse_err(), ttype, TYPE_FP32 };
        const bool cmp_ok = ggml_backend_compare_graph_dtype(backend, gf_ref, gf, init_callback, callback, &ud);
        if (!cmp_ok || !ud.ok) {
            printf("test type %d compare failed \n", ttype);
        }
        ggml_free(type_traits[TYPE_FP32].ctx);
        ggml_free(type_traits[ttype].ctx);
        return ud.ok;
    }
};

// Test cases for evaluation: should try to cover edge cases while using small input sizes to keep the runtime low
static std::vector<std::unique_ptr<test_case>> make_test_cases_eval() {
    std::vector<std::unique_ptr<test_case>> test_cases;
    std::default_random_engine rng(0);

    // for SuperACME
    // test_cases.emplace_back(new test_mul_mat(4,  2, 8, {1, 1}, {1, 1}));
    // W4A16, W16A16
    for (test_type ttype: {TYPE_SA4_16, TYPE_SA16_16}) {
        test_cases.emplace_back(new test_mul_mat(ttype, 32, 32, 32, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(ttype, 64, 64, 256, {1, 1}, {1, 1}));
        test_cases.emplace_back(new test_mul_mat(ttype, 64, 70, 256, {1, 1}, {1, 1})); // 70不能被32整除
    }
    // test_cases.emplace_back(new test_qwen3(1));
    // test_cases.emplace_back(new test_rms_norm(TYPE_SA4_16, {64, 5, 1, 1}, false, 0.0f));
    for (float eps : {0.0f, 1e-6f}) { //}, 1e-4f, 1e-1f}) {
        for (bool v : {false}) {
            test_cases.emplace_back(new test_rms_norm(TYPE_SA16_16, {64, 5, 1, 1}, v, eps));
            test_cases.emplace_back(new test_rms_norm(TYPE_SA16_16, {64, 64, 1, 1}, v, eps));
            // test_cases.emplace_back(new test_rms_norm(TYPE_SA16_16, {64, 5, 2, 3}, v, eps));
        }
    }

    // 新增：Q16_SA 的 SiLU 与 FP32 对比，测试不同数据范围
    // 小范围测试 (标准范围)
    test_cases.emplace_back(new test_silu_q(TYPE_SA16_16, std::array<int64_t,4>{64, 5, 1, 1}, 8.0f));
    test_cases.emplace_back(new test_silu_q(TYPE_SA16_16, std::array<int64_t,4>{96, 10, 1, 1}, 8.0f));
    
    // 中等范围测试
    test_cases.emplace_back(new test_silu_q(TYPE_SA16_16, std::array<int64_t,4>{64, 5, 1, 1}, 10.0f));
    test_cases.emplace_back(new test_silu_q(TYPE_SA16_16, std::array<int64_t,4>{64, 8, 1, 1}, 30.0f));
    test_cases.emplace_back(new test_silu_q(TYPE_SA16_16, std::array<int64_t,4>{64, 5, 1, 1}, 50.0f));
    test_cases.emplace_back(new test_silu_q(TYPE_SA16_16, std::array<int64_t,4>{64, 8, 1, 1}, 80.0f));
    
    // // 大范围测试 (挑战极限)
    test_cases.emplace_back(new test_silu_q(TYPE_SA16_16, std::array<int64_t,4>{64, 4, 1, 1}, 150.0f));
    test_cases.emplace_back(new test_silu_q(TYPE_SA16_16, std::array<int64_t,4>{32, 4, 1, 1}, 200.0f));

    // 新增：Q4_SA * Q16_SA 和 Q16_SA * Q16_SA 的 MUL 测试
    // Q4_SA * Q16_SA 测试
    test_cases.emplace_back(new test_mul(TYPE_SA4_16, std::array<int64_t,4>{32, 5, 1, 1}, 1.0f));
    test_cases.emplace_back(new test_mul(TYPE_SA4_16, std::array<int64_t,4>{64, 5, 1, 1}, 1.0f));
    test_cases.emplace_back(new test_mul(TYPE_SA4_16, std::array<int64_t,4>{32, 10, 1, 1}, 0.5f));
    
    // Q16_SA * Q16_SA 测试
    test_cases.emplace_back(new test_mul(TYPE_SA16_16, std::array<int64_t,4>{32, 5, 1, 1}, 1.0f));
    test_cases.emplace_back(new test_mul(TYPE_SA16_16, std::array<int64_t,4>{64, 5, 1, 1}, 1.0f));
    test_cases.emplace_back(new test_mul(TYPE_SA16_16, std::array<int64_t,4>{64, 10, 1, 1}, 0.5f));
    test_cases.emplace_back(new test_mul(TYPE_SA16_16, std::array<int64_t,4>{32, 5, 2, 1}, 1.0f));
    test_cases.emplace_back(new test_mul(TYPE_SA16_16, std::array<int64_t,4>{32, 5, 2, 1}, 100.0f));

    // 新增：Q16_SA + Q16_SA 的 ADD 测试
    test_cases.emplace_back(new test_add(TYPE_SA16_16, std::array<int64_t,4>{32, 5, 1, 1}, 1.0f));
    test_cases.emplace_back(new test_add(TYPE_SA16_16, std::array<int64_t,4>{64, 5, 1, 1}, 1.0f));
    test_cases.emplace_back(new test_add(TYPE_SA16_16, std::array<int64_t,4>{64, 10, 1, 1}, 0.5f));
    test_cases.emplace_back(new test_add(TYPE_SA16_16, std::array<int64_t,4>{32, 5, 2, 1}, 1.0f));

    // test_cases.emplace_back(new test_qwen3(2));

    return test_cases;
}

static bool test_backend(ggml_backend_t backend, test_mode mode, const char * op_name, const char * params_filter) {
    auto filter_test_cases = [](std::vector<std::unique_ptr<test_case>> & test_cases, const char * params_filter) {
        if (params_filter == nullptr) {
            return;
        }

        std::regex params_filter_regex(params_filter);

        for (auto it = test_cases.begin(); it != test_cases.end();) {
            if (!std::regex_search((*it)->vars(), params_filter_regex)) {
                it = test_cases.erase(it);
                continue;
            }

            it++;
        }
    };
    GGML_ASSERT(mode == MODE_TEST);

    if (mode == MODE_TEST) {
        auto test_cases = make_test_cases_eval();
        // 预过滤：按算子名删除不匹配的用例
        if (op_name) {
            auto match = [&](test_case * t) {
                if (strcmp(op_name, "MUL_MAT") == 0) return dynamic_cast<test_mul_mat*>(t) != nullptr;
                if (strcmp(op_name, "RMS_NORM") == 0) return dynamic_cast<test_rms_norm*>(t) != nullptr;
                if (strcmp(op_name, "SILU") == 0) return dynamic_cast<test_silu_q*>(t) != nullptr;
                if (strcmp(op_name, "MUL") == 0) return dynamic_cast<test_mul*>(t) != nullptr;
                if (strcmp(op_name, "ADD") == 0) return dynamic_cast<test_add*>(t) != nullptr;
                return true;
            };
            for (auto it = test_cases.begin(); it != test_cases.end(); ) {
                if (!match(it->get())) it = test_cases.erase(it); else ++it;
            }
        }
        filter_test_cases(test_cases, params_filter);

        size_t n_ok = 0;
        for (auto & test : test_cases) {
            if (test->eval(backend, op_name)) {
                n_ok++;
            }
        }
        printf("  %zu/%zu tests passed\n", n_ok, test_cases.size());

        return n_ok == test_cases.size();
    }

    GGML_ABORT("fatal error");
}

static void usage(char ** argv) {
    printf("Usage: %s [mode] [-o <op>] [-b <backend>] [-p <params regex>]\n", argv[0]);
    printf("    valid modes:\n");
    printf("      - test (default, compare with CPU backend for correctness)\n");
    printf("      - grad (compare gradients from backpropagation with method of finite differences)\n");
    printf("      - perf (performance evaluation)\n");
    printf("    op names for -o are as given by ggml_op_desc() (e.g. ADD, MUL_MAT, etc)\n");
}

int main(int argc, char ** argv) {
    test_mode mode = MODE_TEST;
    const char * op_name_filter = nullptr;
    const char * backend_filter = nullptr;
    const char * params_filter = nullptr;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "test") == 0) {
            mode = MODE_TEST;
        } else if (strcmp(argv[i], "perf") == 0) {
            mode = MODE_PERF;
        } else if (strcmp(argv[i], "grad") == 0) {
            mode = MODE_GRAD;
        } else if (strcmp(argv[i], "-o") == 0) {
            if (i + 1 < argc) {
                op_name_filter = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-b") == 0) {
            if (i + 1 < argc) {
                backend_filter = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-p") == 0) {
            if (i + 1 < argc) {
                params_filter = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else {
            usage(argv);
            return 1;
        }
    }

    // load and enumerate backends
    ggml_backend_load_all();

    printf("Testing %zu devices\n\n", ggml_backend_dev_count());

    size_t n_ok = 0;

    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL);
    GGML_ASSERT(backend != NULL);    

    // ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    // auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    // if (ggml_backend_set_n_threads_fn) {
    //     // TODO: better value for n_threads
    //     ggml_backend_set_n_threads_fn(backend, std::thread::hardware_concurrency());
    // }

    bool ok = test_backend(backend, mode, op_name_filter, params_filter);

    printf("  Backend %s: ", ggml_backend_name(backend));
    if (ok) {
        printf("\033[1;32mOK\033[0m\n");
        n_ok++;
    } else {
        printf("\033[1;31mFAIL\033[0m\n");
    }

    printf("\n");

    ggml_backend_free(backend);

    ggml_quantize_free();

    return 0;
}
