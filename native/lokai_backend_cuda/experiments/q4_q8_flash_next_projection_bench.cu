#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

#include "q4_q8_projection_probe.cu"

namespace {

void require_cuda(cudaError_t status, const char* stage) {
    if (status != cudaSuccess) {
        std::cerr << stage << ": " << cudaGetErrorString(status) << '\n';
        std::exit(1);
    }
}

std::uint32_t next_random(std::uint32_t& state) {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

float random_input(std::uint32_t& state) {
    constexpr float inverse = 1.0f / 16777215.0f;
    const float unit = static_cast<float>(next_random(state) & 0x00FFFFFFU) * inverse;
    return unit * 2.0f - 1.0f;
}

template <typename Launch>
float elapsed_ms_per_iteration(int iterations, Launch launch) {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    require_cuda(cudaEventCreate(&start), "cudaEventCreate(start)");
    require_cuda(cudaEventCreate(&stop), "cudaEventCreate(stop)");
    require_cuda(cudaEventRecord(start), "cudaEventRecord(start)");
    for (int iteration = 0; iteration < iterations; ++iteration) {
        launch();
    }
    require_cuda(cudaEventRecord(stop), "cudaEventRecord(stop)");
    require_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)");
    float elapsed_ms = 0.0f;
    require_cuda(cudaEventElapsedTime(&elapsed_ms, start, stop), "cudaEventElapsedTime");
    require_cuda(cudaEventDestroy(stop), "cudaEventDestroy(stop)");
    require_cuda(cudaEventDestroy(start), "cudaEventDestroy(start)");
    return elapsed_ms / static_cast<float>(iterations);
}

}  // namespace

int main(int argc, char** argv) {
    const std::uint64_t rows = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 6144ULL;
    const std::uint64_t cols = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 5120ULL;
    const int iterations = argc > 3 ? std::atoi(argv[3]) : 500;
    if (rows == 0ULL || cols == 0ULL || (cols & 255ULL) != 0ULL || iterations <= 0) {
        std::cerr << "usage: q4_q8_flash_next_projection_bench [rows] [cols] [iterations]\n";
        return 2;
    }

    const std::uint64_t blocks_per_row = cols >> 8U;
    const std::size_t payload_bytes =
        static_cast<std::size_t>(rows * blocks_per_row * 144ULL);
    const std::size_t input_bytes = static_cast<std::size_t>(cols) * sizeof(float);
    const std::size_t output_bytes = static_cast<std::size_t>(rows) * sizeof(float);
    const std::size_t q8_bytes = static_cast<std::size_t>(cols);
    const std::size_t q8_scale_count = static_cast<std::size_t>(cols >> 5U);

    std::vector<unsigned char> payload(payload_bytes);
    std::vector<float> input(static_cast<std::size_t>(cols));
    std::uint32_t random_state = 0x51A7C0DEU;
    for (float& value : input) {
        value = random_input(random_state);
    }
    for (std::uint64_t block = 0ULL; block < rows * blocks_per_row; ++block) {
        const std::size_t base = static_cast<std::size_t>(block * 144ULL);
        // Deterministic, finite Q4_K headers: d=2^-7 and dmin=2^-10.
        payload[base] = 0x00U;
        payload[base + 1U] = 0x20U;
        payload[base + 2U] = 0x00U;
        payload[base + 3U] = 0x14U;
        for (std::size_t index = 4U; index < 144U; ++index) {
            payload[base + index] = static_cast<unsigned char>(next_random(random_state));
        }
    }

    float* device_input = nullptr;
    unsigned char* device_payload = nullptr;
    float* device_reference = nullptr;
    float* device_candidate = nullptr;
    signed char* device_q8 = nullptr;
    float* device_q8_scales = nullptr;
    require_cuda(cudaMalloc(&device_input, input_bytes), "cudaMalloc(input)");
    require_cuda(cudaMalloc(&device_payload, payload_bytes), "cudaMalloc(payload)");
    require_cuda(cudaMalloc(&device_reference, output_bytes), "cudaMalloc(reference)");
    require_cuda(cudaMalloc(&device_candidate, output_bytes), "cudaMalloc(candidate)");
    require_cuda(cudaMalloc(&device_q8, q8_bytes), "cudaMalloc(q8)");
    require_cuda(
        cudaMalloc(&device_q8_scales, q8_scale_count * sizeof(float)),
        "cudaMalloc(q8_scales)"
    );
    require_cuda(
        cudaMemcpy(device_input, input.data(), input_bytes, cudaMemcpyHostToDevice),
        "cudaMemcpy(input)"
    );
    require_cuda(
        cudaMemcpy(device_payload, payload.data(), payload_bytes, cudaMemcpyHostToDevice),
        "cudaMemcpy(payload)"
    );

    constexpr unsigned int threads = 256U;
    const unsigned int warps_per_block = threads >> 5U;
    const unsigned int projection_grid =
        static_cast<unsigned int>((rows + warps_per_block - 1ULL) / warps_per_block);
    const unsigned int quant_grid =
        static_cast<unsigned int>(((cols >> 5U) + warps_per_block - 1ULL) / warps_per_block);

    auto launch_reference = [&] {
        lokai_probe_q4_k_f32_warp_row<<<projection_grid, threads>>>(
            device_input,
            device_payload,
            device_reference,
            rows,
            cols
        );
    };
    auto launch_quantize = [&] {
        lokai_probe_quantize_q8_1_f32<<<quant_grid, threads>>>(
            device_input,
            device_q8,
            device_q8_scales,
            cols
        );
    };
    auto launch_candidate = [&] {
        lokai_probe_q4_k_q8_1_dp4a_warp_row<<<projection_grid, threads>>>(
            device_q8,
            device_q8_scales,
            device_payload,
            device_candidate,
            rows,
            cols
        );
    };

    for (int warmup = 0; warmup < 20; ++warmup) {
        launch_reference();
        launch_quantize();
        launch_candidate();
    }
    require_cuda(cudaGetLastError(), "warmup launch");
    require_cuda(cudaDeviceSynchronize(), "warmup synchronize");

    launch_reference();
    launch_quantize();
    launch_candidate();
    require_cuda(cudaGetLastError(), "correctness launch");
    require_cuda(cudaDeviceSynchronize(), "correctness synchronize");
    std::vector<float> reference(static_cast<std::size_t>(rows));
    std::vector<float> candidate(static_cast<std::size_t>(rows));
    require_cuda(
        cudaMemcpy(reference.data(), device_reference, output_bytes, cudaMemcpyDeviceToHost),
        "cudaMemcpy(reference)"
    );
    require_cuda(
        cudaMemcpy(candidate.data(), device_candidate, output_bytes, cudaMemcpyDeviceToHost),
        "cudaMemcpy(candidate)"
    );

    double squared_error = 0.0;
    double reference_energy = 0.0;
    double candidate_energy = 0.0;
    double dot = 0.0;
    double max_absolute_error = 0.0;
    double max_relative_error = 0.0;
    bool finite = true;
    std::size_t reference_argmax = 0;
    std::size_t candidate_argmax = 0;
    for (std::size_t index = 0; index < reference.size(); ++index) {
        const double expected = reference[index];
        const double actual = candidate[index];
        finite = finite && std::isfinite(expected) && std::isfinite(actual);
        const double error = actual - expected;
        squared_error += error * error;
        reference_energy += expected * expected;
        candidate_energy += actual * actual;
        dot += expected * actual;
        max_absolute_error = std::max(max_absolute_error, std::abs(error));
        max_relative_error = std::max(
            max_relative_error,
            std::abs(error) / std::max(1.0e-12, std::abs(expected))
        );
        if (reference[index] > reference[reference_argmax]) {
            reference_argmax = index;
        }
        if (candidate[index] > candidate[candidate_argmax]) {
            candidate_argmax = index;
        }
    }

    const float reference_ms = elapsed_ms_per_iteration(iterations, launch_reference);
    launch_quantize();
    require_cuda(cudaDeviceSynchronize(), "pre-reused synchronize");
    const float q8_reused_ms = elapsed_ms_per_iteration(iterations, launch_candidate);
    const float q8_full_ms = elapsed_ms_per_iteration(iterations, [&] {
        launch_quantize();
        launch_candidate();
    });
    require_cuda(cudaGetLastError(), "timed launch");

    const double rmse = std::sqrt(squared_error / static_cast<double>(rows));
    const double normalized_rmse = std::sqrt(
        squared_error / std::max(reference_energy, std::numeric_limits<double>::min())
    );
    const double cosine = dot / std::sqrt(
        std::max(
            reference_energy * candidate_energy,
            std::numeric_limits<double>::min()
        )
    );

    std::cout << std::setprecision(10)
              << "{\n"
              << "  \"schema\": \"lokai.qwen38.flash_next.q4_q8_projection_shape_probe.v1\",\n"
              << "  \"rows\": " << rows << ",\n"
              << "  \"cols\": " << cols << ",\n"
              << "  \"iterations\": " << iterations << ",\n"
              << "  \"payload_bytes\": " << payload_bytes << ",\n"
              << "  \"finite\": " << (finite ? "true" : "false") << ",\n"
              << "  \"reference_ms\": " << reference_ms << ",\n"
              << "  \"q8_reused_ms\": " << q8_reused_ms << ",\n"
              << "  \"q8_quantize_and_projection_ms\": " << q8_full_ms << ",\n"
              << "  \"q8_reused_speedup\": " << (reference_ms / q8_reused_ms) << ",\n"
              << "  \"q8_full_speedup\": " << (reference_ms / q8_full_ms) << ",\n"
              << "  \"rmse\": " << rmse << ",\n"
              << "  \"normalized_rmse\": " << normalized_rmse << ",\n"
              << "  \"max_absolute_error\": " << max_absolute_error << ",\n"
              << "  \"max_relative_error\": " << max_relative_error << ",\n"
              << "  \"cosine_similarity\": " << cosine << ",\n"
              << "  \"reference_argmax\": " << reference_argmax << ",\n"
              << "  \"candidate_argmax\": " << candidate_argmax << ",\n"
              << "  \"argmax_equal\": "
              << (reference_argmax == candidate_argmax ? "true" : "false") << "\n"
              << "}\n";

    require_cuda(cudaFree(device_q8_scales), "cudaFree(q8_scales)");
    require_cuda(cudaFree(device_q8), "cudaFree(q8)");
    require_cuda(cudaFree(device_candidate), "cudaFree(candidate)");
    require_cuda(cudaFree(device_reference), "cudaFree(reference)");
    require_cuda(cudaFree(device_payload), "cudaFree(payload)");
    require_cuda(cudaFree(device_input), "cudaFree(input)");
    return finite ? 0 : 3;
}
