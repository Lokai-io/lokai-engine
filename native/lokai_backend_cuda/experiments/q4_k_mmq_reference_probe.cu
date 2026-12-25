// Diagnostic only: compare Lokai's exact Q4_K prompt kernel with the pinned
// Strata/llama.cpp MMQ primitive. This file does not create a product dependency.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kQ4KType = 12;
constexpr size_t kQ4KBlockBytes = 144;
constexpr size_t kQ4KValues = 256;
constexpr size_t kQ81BlockValues = 128;

void require_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ":" + cudaGetErrorString(status));
    }
}

uint16_t read_u16(const std::vector<uint8_t>& bytes, size_t offset) {
    uint16_t value;
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    return value;
}

uint64_t read_u64(const std::vector<uint8_t>& bytes, size_t offset) {
    uint64_t value;
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    return value;
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) throw std::runtime_error("open_failed:" + path);
    const auto length = stream.tellg();
    if (length <= 0) throw std::runtime_error("empty_file:" + path);
    std::vector<uint8_t> bytes(static_cast<size_t>(length));
    stream.seekg(0);
    stream.read(reinterpret_cast<char*>(bytes.data()), length);
    if (!stream) throw std::runtime_error("read_failed:" + path);
    return bytes;
}

struct MlfMatrix {
    uint64_t rows;
    uint64_t cols;
    std::string name;
    std::vector<uint8_t> payload;
};

MlfMatrix read_q4_k_mlf(const std::string& path) {
    const auto bytes = read_file(path);
    if (bytes.size() < 56 || std::memcmp(bytes.data(), "MLF1", 4) != 0) {
        throw std::runtime_error("invalid_mlf_header");
    }
    const uint16_t version = read_u16(bytes, 4);
    const uint16_t name_bytes = read_u16(bytes, 8);
    const uint64_t shard_index = read_u64(bytes, 14);
    const uint64_t payload_bytes = read_u64(bytes, 22);
    const uint16_t rank = read_u16(bytes, 30);
    const uint64_t rows = read_u64(bytes, 32);
    const uint64_t cols = read_u64(bytes, 40);
    const size_t payload_offset = 48 + name_bytes;
    if (version != 1 || shard_index != 0 || rank != 2 || cols % kQ4KValues != 0 ||
        payload_bytes != rows * (cols / kQ4KValues) * kQ4KBlockBytes ||
        payload_offset + payload_bytes + 8 != bytes.size()) {
        throw std::runtime_error("unsupported_q4_k_mlf_geometry");
    }
    return MlfMatrix{
        rows,
        cols,
        std::string(reinterpret_cast<const char*>(bytes.data() + 48), name_bytes),
        std::vector<uint8_t>(bytes.begin() + payload_offset,
                             bytes.begin() + payload_offset + payload_bytes),
    };
}

__device__ __forceinline__ float half_bits_to_float(uint16_t bits) {
    return __half2float(*reinterpret_cast<const __half*>(&bits));
}

template <unsigned RowsPerTile, bool Full>
__global__ void lokai_q4_k_exact_rows(
    const uint8_t* __restrict__ weight,
    const float* __restrict__ input,
    float* __restrict__ output,
    uint64_t batch,
    uint64_t output_rows,
    uint64_t input_cols) {
    const unsigned lane = threadIdx.x & 31U;
    const unsigned warp = threadIdx.x >> 5U;
    const unsigned warps_per_block = blockDim.x >> 5U;
    const uint64_t output_row = static_cast<uint64_t>(blockIdx.x) * warps_per_block + warp;
    const uint64_t batch_begin = static_cast<uint64_t>(blockIdx.y) * RowsPerTile;
    if (output_row >= output_rows || batch_begin >= batch) return;
    const unsigned tile_count = static_cast<unsigned>(min(
        static_cast<uint64_t>(RowsPerTile), batch - batch_begin));
    const uint64_t blocks_per_row = input_cols / kQ4KValues;
    const uint64_t weight_block_begin = output_row * blocks_per_row;
    float sums[RowsPerTile] = {0.0f};
    for (uint64_t row_block = 0; row_block < blocks_per_row; ++row_block) {
        const uint64_t base = (weight_block_begin + row_block) * kQ4KBlockBytes;
        const uint16_t d_bits = static_cast<uint16_t>(weight[base]) |
            (static_cast<uint16_t>(weight[base + 1]) << 8);
        const uint16_t dmin_bits = static_cast<uint16_t>(weight[base + 2]) |
            (static_cast<uint16_t>(weight[base + 3]) << 8);
        const float d = half_bits_to_float(d_bits);
        const float dmin = half_bits_to_float(dmin_bits);
        const uint8_t* scales = weight + base + 4;
        const uint8_t* quants = weight + base + 16;
        const uint64_t column_base = row_block * kQ4KValues;
#pragma unroll
        for (unsigned pair = 0; pair < 4; ++pair) {
            const uint8_t packed = quants[pair * 32 + lane];
#pragma unroll
            for (unsigned half = 0; half < 2; ++half) {
                const unsigned group = pair * 2 + half;
                unsigned scale;
                unsigned minimum;
                if (group < 4) {
                    scale = scales[group] & 0x3fU;
                    minimum = scales[4 + group] & 0x3fU;
                } else {
                    const unsigned index = group - 4;
                    const unsigned mixed = scales[8 + index];
                    scale = (mixed & 0x0fU) | ((scales[index] >> 2) & 0x30U);
                    minimum = (mixed >> 4) | ((scales[4 + index] >> 2) & 0x30U);
                }
                const unsigned quant = half == 0 ? packed & 0x0fU : packed >> 4;
                const float value = d * static_cast<float>(scale * quant) -
                    dmin * static_cast<float>(minimum);
                const uint64_t column = column_base + group * 32 + lane;
#pragma unroll
                for (unsigned row = 0; row < RowsPerTile; ++row) {
                    if (Full || row < tile_count) {
                        sums[row] += input[(batch_begin + row) * input_cols + column] * value;
                    }
                }
            }
        }
    }
#pragma unroll
    for (unsigned row = 0; row < RowsPerTile; ++row) {
        if (Full || row < tile_count) {
#pragma unroll
            for (unsigned offset = 16; offset > 0; offset >>= 1) {
                sums[row] += __shfl_down_sync(0xffffffffU, sums[row], offset);
            }
            if (lane == 0) {
                output[(batch_begin + row) * output_rows + output_row] = sums[row];
            }
        }
    }
}

struct BlockQ81Mmq {
    __half2 ds4[4];
    int8_t qs[kQ81BlockValues];
};
static_assert(sizeof(BlockQ81Mmq) == 144, "unexpected Q8_1 MMQ block size");

__global__ void quantize_q8_1_mmq_ds4(
    const float* __restrict__ input,
    BlockQ81Mmq* __restrict__ output,
    uint64_t cols,
    uint64_t padded_cols,
    uint64_t batch) {
    const uint64_t row = blockIdx.x;
    const uint64_t i0 = (static_cast<uint64_t>(blockDim.x) * blockIdx.y + threadIdx.x) * 4;
    if (row >= batch || i0 >= padded_cols) return;
    float4 values = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i0 + 3 < cols) {
        values = reinterpret_cast<const float4*>(input + row * cols)[i0 / 4];
    }
    float maximum = fmaxf(fmaxf(fabsf(values.x), fabsf(values.y)),
                          fmaxf(fabsf(values.z), fabsf(values.w)));
    float sum = values.x + values.y + values.z + values.w;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, offset));
        sum += __shfl_xor_sync(0xffffffffU, sum, offset);
    }
    const float inverse = maximum > 0.0f ? 127.0f / maximum : 0.0f;
    const float scale = inverse > 0.0f ? 1.0f / inverse : 0.0f;
    char4 quantized = make_char4(
        static_cast<signed char>(roundf(values.x * inverse)),
        static_cast<signed char>(roundf(values.y * inverse)),
        static_cast<signed char>(roundf(values.z * inverse)),
        static_cast<signed char>(roundf(values.w * inverse)));
    const uint64_t block_index = (i0 / kQ81BlockValues) * batch + row;
    const unsigned index = static_cast<unsigned>(i0 % kQ81BlockValues);
    reinterpret_cast<char4*>(output[block_index].qs)[index / 4] = quantized;
    if ((index & 31U) == 0U) {
        output[block_index].ds4[index / 32] = __floats2half2_rn(scale, sum);
    }
}

// Matches the pinned llama.cpp mmq_args ABI used by libstrata_kq.so.
struct MmqArgs {
    const char* x;
    int32_t type_x;
    const int* y;
    const int32_t* ids_dst;
    const int32_t* expert_bounds;
    float* dst;
    const float* y_scale;
    int64_t ncols_x;
    int64_t nrows_x;
    int64_t ncols_dst;
    int64_t stride_row_x;
    int64_t ncols_y;
    int64_t nrows_dst;
    int64_t nchannels_x;
    int64_t nchannels_y;
    int64_t stride_channel_x;
    int64_t stride_channel_y;
    int64_t stride_channel_dst;
    int64_t nsamples_x;
    int64_t nsamples_y;
    int64_t stride_sample_x;
    int64_t stride_sample_y;
    int64_t stride_sample_dst;
    int64_t ncols_max;
    int64_t ncols_opt;
};
static_assert(sizeof(MmqArgs) == 200, "unexpected MMQ ABI size");

using StrataAbi = int (*)();
using StrataInit = int (*)(int);
using StrataRun = int (*)(int, int, const void*, void*);

template <typename T>
T load_symbol(void* library, const char* name) {
    dlerror();
    void* address = dlsym(library, name);
    if (const char* error = dlerror()) throw std::runtime_error(error);
    return reinterpret_cast<T>(address);
}

struct EventPair {
    cudaEvent_t begin{};
    cudaEvent_t end{};
    EventPair() {
        require_cuda(cudaEventCreate(&begin), "cudaEventCreate(begin)");
        require_cuda(cudaEventCreate(&end), "cudaEventCreate(end)");
    }
    ~EventPair() {
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
    }
    template <typename Function>
    float average_ms(int iterations, Function&& function) {
        require_cuda(cudaEventRecord(begin), "cudaEventRecord(begin)");
        for (int i = 0; i < iterations; ++i) function();
        require_cuda(cudaEventRecord(end), "cudaEventRecord(end)");
        require_cuda(cudaEventSynchronize(end), "cudaEventSynchronize(end)");
        float elapsed = 0.0f;
        require_cuda(cudaEventElapsedTime(&elapsed, begin, end), "cudaEventElapsedTime");
        return elapsed / iterations;
    }
};

template <typename T>
struct DeviceBuffer {
    T* pointer = nullptr;
    size_t count = 0;
    explicit DeviceBuffer(size_t values) : count(values) {
        require_cuda(cudaMalloc(&pointer, values * sizeof(T)), "cudaMalloc");
    }
    ~DeviceBuffer() {
        if (pointer) cudaFree(pointer);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct Comparison {
    bool finite = true;
    double normalized_rms = 0.0;
    double cosine = 0.0;
    double maximum_absolute = 0.0;
    size_t exact_argmax = 0;
    size_t mmq_argmax = 0;
};

Comparison compare(const std::vector<float>& exact, const std::vector<float>& candidate,
                   size_t output_rows) {
    double error_energy = 0.0;
    double exact_energy = 0.0;
    double candidate_energy = 0.0;
    double dot = 0.0;
    Comparison result;
    for (size_t i = 0; i < exact.size(); ++i) {
        result.finite &= std::isfinite(exact[i]) && std::isfinite(candidate[i]);
        const double x = exact[i];
        const double y = candidate[i];
        const double delta = y - x;
        error_energy += delta * delta;
        exact_energy += x * x;
        candidate_energy += y * y;
        dot += x * y;
        result.maximum_absolute = std::max(result.maximum_absolute, std::abs(delta));
    }
    result.normalized_rms = std::sqrt(error_energy / std::max(exact_energy, std::numeric_limits<double>::min()));
    result.cosine = dot / std::sqrt(std::max(exact_energy * candidate_energy,
                                             std::numeric_limits<double>::min()));
    result.exact_argmax = std::max_element(exact.begin(), exact.begin() + output_rows) - exact.begin();
    result.mmq_argmax = std::max_element(candidate.begin(), candidate.begin() + output_rows) - candidate.begin();
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3) {
            std::cerr << "usage: q4_k_mmq_reference_probe <matrix.mlf> <libstrata_kq.so> [batch] [iterations]\n";
            return 2;
        }
        const std::string matrix_path = argv[1];
        const std::string library_path = argv[2];
        const uint64_t batch = argc > 3 ? std::stoull(argv[3]) : 194;
        const int iterations = argc > 4 ? std::stoi(argv[4]) : 20;
        if (batch == 0 || iterations <= 0) throw std::runtime_error("invalid_probe_shape");
        const MlfMatrix matrix = read_q4_k_mlf(matrix_path);
        const uint64_t padded_cols = (matrix.cols + 511) / 512 * 512;
        if (matrix.cols != padded_cols) {
            throw std::runtime_error("probe_currently_requires_512_aligned_columns");
        }

        require_cuda(cudaSetDevice(0), "cudaSetDevice");
        void* library = dlopen(library_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!library) throw std::runtime_error(dlerror());
        const auto strata_abi = load_symbol<StrataAbi>(library, "strata_kq_abi");
        const auto strata_init = load_symbol<StrataInit>(library, "strata_kq_init");
        const auto strata_run = load_symbol<StrataRun>(library, "strata_kq_run");
        const int abi = strata_abi();
        if (abi != 100200) throw std::runtime_error("strata_kq_abi_mismatch:" + std::to_string(abi));
        const int init_status = strata_init(0);
        if (init_status != 0) throw std::runtime_error("strata_kq_init:" + std::to_string(init_status));

        std::vector<float> input(batch * matrix.cols);
        for (size_t i = 0; i < input.size(); ++i) {
            float value = std::sin(static_cast<float>((i * 37) % 1009) * 0.017f);
            if (i % 997 == 0) value *= 4.0f;
            input[i] = value;
        }
        std::vector<int32_t> ids(batch);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int32_t>(i);
        const int32_t bounds[2] = {0, static_cast<int32_t>(batch)};

        const size_t weight_padding = 4096;
        DeviceBuffer<uint8_t> device_weight(matrix.payload.size() + weight_padding);
        DeviceBuffer<float> device_input(input.size());
        DeviceBuffer<float> device_exact(batch * matrix.rows);
        DeviceBuffer<float> device_mmq(batch * matrix.rows);
        DeviceBuffer<int32_t> device_ids(ids.size());
        DeviceBuffer<int32_t> device_bounds(2);
        const size_t q8_blocks = (padded_cols / kQ81BlockValues) * batch + 128;
        DeviceBuffer<BlockQ81Mmq> device_q8(q8_blocks);
        require_cuda(cudaMemset(device_weight.pointer, 0, device_weight.count), "cudaMemset(weight)");
        require_cuda(cudaMemcpy(device_weight.pointer, matrix.payload.data(), matrix.payload.size(),
                                cudaMemcpyHostToDevice), "cudaMemcpy(weight)");
        require_cuda(cudaMemcpy(device_input.pointer, input.data(), input.size() * sizeof(float),
                                cudaMemcpyHostToDevice), "cudaMemcpy(input)");
        require_cuda(cudaMemcpy(device_ids.pointer, ids.data(), ids.size() * sizeof(int32_t),
                                cudaMemcpyHostToDevice), "cudaMemcpy(ids)");
        require_cuda(cudaMemcpy(device_bounds.pointer, bounds, sizeof(bounds),
                                cudaMemcpyHostToDevice), "cudaMemcpy(bounds)");

        MmqArgs arguments{
            reinterpret_cast<const char*>(device_weight.pointer), kQ4KType,
            reinterpret_cast<const int*>(device_q8.pointer), device_ids.pointer,
            device_bounds.pointer, device_mmq.pointer, nullptr,
            static_cast<int64_t>(matrix.cols), static_cast<int64_t>(matrix.rows),
            static_cast<int64_t>(batch), static_cast<int64_t>(matrix.cols / kQ4KValues),
            static_cast<int64_t>(batch), static_cast<int64_t>(matrix.rows),
            1, 1, static_cast<int64_t>(matrix.payload.size() / kQ4KBlockBytes), 0, 0,
            1, 1, 0, 0, 0, static_cast<int64_t>(batch), static_cast<int64_t>(batch),
        };

        const dim3 quant_grid(static_cast<unsigned>(batch), static_cast<unsigned>(padded_cols / 512));
        const dim3 quant_block(128);
        const dim3 exact_grid(static_cast<unsigned>((matrix.rows + 3) / 4),
                              static_cast<unsigned>((batch + 15) / 16));
        const dim3 exact_block(128);
        auto launch_quant = [&] {
            quantize_q8_1_mmq_ds4<<<quant_grid, quant_block>>>(
                device_input.pointer, device_q8.pointer, matrix.cols, padded_cols, batch);
        };
        auto launch_exact = [&] {
            lokai_q4_k_exact_rows<16, false><<<exact_grid, exact_block>>>(
                device_weight.pointer, device_input.pointer, device_exact.pointer,
                batch, matrix.rows, matrix.cols);
        };
        auto launch_mmq = [&] {
            const int status = strata_run(0, kQ4KType, &arguments, nullptr);
            if (status != 0) throw std::runtime_error("strata_kq_run:" + std::to_string(status));
        };

        for (int i = 0; i < 3; ++i) {
            launch_quant();
            require_cuda(cudaMemset(device_mmq.pointer, 0, device_mmq.count * sizeof(float)),
                         "cudaMemset(mmq_warmup)");
            launch_mmq();
            launch_exact();
        }
        require_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(warmup)");

        EventPair events;
        const float quantize_ms = events.average_ms(iterations, launch_quant);
        const float exact_ms = events.average_ms(iterations, launch_exact);
        const float mmq_ms = events.average_ms(iterations, launch_mmq);
        const float end_to_end_ms = events.average_ms(iterations, [&] {
            launch_quant();
            require_cuda(cudaMemsetAsync(device_mmq.pointer, 0,
                                         device_mmq.count * sizeof(float)), "cudaMemsetAsync(mmq)");
            launch_mmq();
        });

        launch_exact();
        launch_quant();
        require_cuda(cudaMemset(device_mmq.pointer, 0, device_mmq.count * sizeof(float)),
                     "cudaMemset(mmq_validation)");
        launch_mmq();
        require_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(validation)");
        std::vector<float> exact(device_exact.count);
        std::vector<float> candidate(device_mmq.count);
        require_cuda(cudaMemcpy(exact.data(), device_exact.pointer, exact.size() * sizeof(float),
                                cudaMemcpyDeviceToHost), "cudaMemcpy(exact)");
        require_cuda(cudaMemcpy(candidate.data(), device_mmq.pointer,
                                candidate.size() * sizeof(float), cudaMemcpyDeviceToHost),
                     "cudaMemcpy(mmq)");
        const Comparison comparison = compare(exact, candidate, matrix.rows);

        const double operation_count = 2.0 * static_cast<double>(batch) * matrix.rows * matrix.cols;
        const double mmq_tflops = operation_count / (static_cast<double>(mmq_ms) * 1.0e9);
        std::cout << std::setprecision(9)
                  << "{\n"
                  << "  \"schema\": \"lokai.q4-k-mmq-reference-probe.v1\",\n"
                  << "  \"production_admission\": false,\n"
                  << "  \"matrix\": \"" << matrix.name << "\",\n"
                  << "  \"rows\": " << matrix.rows << ",\n"
                  << "  \"cols\": " << matrix.cols << ",\n"
                  << "  \"batch\": " << batch << ",\n"
                  << "  \"iterations\": " << iterations << ",\n"
                  << "  \"strata_kq_abi\": " << abi << ",\n"
                  << "  \"exact_rows16_ms\": " << exact_ms << ",\n"
                  << "  \"q8_1_quantize_ms\": " << quantize_ms << ",\n"
                  << "  \"mmq_prequantized_ms\": " << mmq_ms << ",\n"
                  << "  \"mmq_end_to_end_ms\": " << end_to_end_ms << ",\n"
                  << "  \"exact_to_mmq_speedup\": " << exact_ms / mmq_ms << ",\n"
                  << "  \"exact_to_mmq_end_to_end_speedup\": " << exact_ms / end_to_end_ms << ",\n"
                  << "  \"mmq_effective_tflops\": " << mmq_tflops << ",\n"
                  << "  \"finite\": " << (comparison.finite ? "true" : "false") << ",\n"
                  << "  \"normalized_rms\": " << comparison.normalized_rms << ",\n"
                  << "  \"cosine_similarity\": " << comparison.cosine << ",\n"
                  << "  \"maximum_absolute_error\": " << comparison.maximum_absolute << ",\n"
                  << "  \"exact_argmax\": " << comparison.exact_argmax << ",\n"
                  << "  \"mmq_argmax\": " << comparison.mmq_argmax << ",\n"
                  << "  \"argmax_equal\": "
                  << (comparison.exact_argmax == comparison.mmq_argmax ? "true" : "false") << "\n"
                  << "}\n";
        dlclose(library);
        return comparison.finite ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "q4_k_mmq_reference_probe:" << error.what() << "\n";
        return 1;
    }
}
