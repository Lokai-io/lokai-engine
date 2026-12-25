// Each attention session loads an independent CUDA module. Set the grid on
// its own stream once per prompt, outside decode graph capture.
static __device__ unsigned long long lokai_grid[3];

extern "C" __global__ void lokai_set_image_layout(
    unsigned long long first, unsigned long long height, unsigned long long width) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        lokai_grid[0] = first;
        lokai_grid[1] = height;
        lokai_grid[2] = width;
    }
}

// Qwen's interleaved 11/11/10 rotary pairs. KV slots and causal masks still
// use physical rows, including all the image patches.
static __device__ __forceinline__ float lokai_image_position(
    unsigned long long physical, unsigned int pair) {
    const unsigned long long first = lokai_grid[0];
    const unsigned long long height = lokai_grid[1];
    const unsigned long long width = lokai_grid[2];
    if (height == 0 || physical < first) return (float)physical;
    const unsigned long long offset = physical - first;
    if (offset >= height * width)
        return (float)(physical - height * width + (height > width ? height : width));
    switch (pair % 3U) {
    case 1U: return (float)(first + offset / width);
    case 2U: return (float)(first + offset % width);
    default: return (float)first;
    }
}
#define LOKAI_IMAGE_POSITION(p, d) lokai_image_position((p), (d))
