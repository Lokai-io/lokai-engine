// Minimal host symbols required by the pinned MIT ggml MMQ templates.
#include "common.cuh"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <vector>

[[noreturn]] void ggml_cuda_error(
    const char* statement,
    const char* function,
    const char* file,
    int line,
    const char* message
) {
    std::fprintf(
        stderr,
        "ggml-cuda (Lokai Q4_K MMQ): %s: %s\n  in %s at %s:%d\n",
        message,
        statement,
        function,
        file,
        line
    );
    std::abort();
}

int ggml_cuda_get_device() {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    return device;
}

const ggml_cuda_device_info& ggml_cuda_info() {
    static ggml_cuda_device_info info = [] {
        ggml_cuda_device_info result = {};
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess) {
            count = 0;
        }
        count = count > GGML_CUDA_MAX_DEVICES ? GGML_CUDA_MAX_DEVICES : count;
        result.device_count = count;
        result.physical_device_count = count;
        for (int device = 0; device < count; ++device) {
            cudaDeviceProp properties;
            CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
            auto attribute = [device](cudaDeviceAttr name) {
                int value = 0;
                CUDA_CHECK(cudaDeviceGetAttribute(&value, name, device));
                return value;
            };
            auto& target = result.devices[device];
            target.cc =
                100 * attribute(cudaDevAttrComputeCapabilityMajor) +
                10 * attribute(cudaDevAttrComputeCapabilityMinor);
            target.smpbo = attribute(cudaDevAttrMaxSharedMemoryPerBlockOptin);
            target.integrated = attribute(cudaDevAttrIntegrated) != 0;
            target.supports_cooperative_launch =
                attribute(cudaDevAttrCooperativeLaunch) != 0;
            target.nsm = attribute(cudaDevAttrMultiProcessorCount);
            target.smpb = (size_t)attribute(cudaDevAttrMaxSharedMemoryPerBlock);
            target.warp_size = attribute(cudaDevAttrWarpSize);
            target.vmm = false;
            target.total_vram = properties.totalGlobalMem;
            target.physical_device = device;
            target.physical_share_count = 1;
            target.virtual_index = 0;
        }
        return result;
    }();
    return info;
}

namespace {
struct CachingPool : ggml_cuda_pool {
    struct Buffer {
        void* pointer;
        size_t size;
        bool used;
    };

    std::vector<Buffer> buffers;
    std::mutex mutex;

    void* alloc(size_t size, size_t* actual_size) override {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto& buffer : buffers) {
            if (!buffer.used && buffer.size >= size) {
                buffer.used = true;
                *actual_size = buffer.size;
                return buffer.pointer;
            }
        }
        void* pointer = nullptr;
        CUDA_CHECK(cudaMalloc(&pointer, size));
        buffers.push_back({pointer, size, true});
        *actual_size = size;
        return pointer;
    }

    void free(void* pointer, size_t) override {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto& buffer : buffers) {
            if (buffer.pointer == pointer) {
                buffer.used = false;
                return;
            }
        }
    }

    ~CachingPool() override {
        for (auto& buffer : buffers) {
            cudaFree(buffer.pointer);
        }
    }
};
}  // namespace

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(
    int,
    int
) {
    return std::unique_ptr<ggml_cuda_pool>(new CachingPool());
}

ggml_backend_cuda_context::~ggml_backend_cuda_context() {}
