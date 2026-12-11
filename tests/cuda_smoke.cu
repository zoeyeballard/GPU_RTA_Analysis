#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

__global__ void add_one(int* value) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        ++(*value);
    }
}

int main() {
    int host_value = 41;
    int* device_value = nullptr;
    if (cudaMalloc(&device_value, sizeof(*device_value)) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed\n");
        return 1;
    }
    if (cudaMemcpy(device_value, &host_value, sizeof(host_value),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy to device failed\n");
        return 1;
    }

    add_one<<<1, 32>>>(device_value);
    if (cudaGetLastError() != cudaSuccess) {
        std::fprintf(stderr, "CUDA kernel launch failed\n");
        return 1;
    }
    if (cudaMemcpy(&host_value, device_value, sizeof(host_value),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy to host failed\n");
        return 1;
    }
    cudaFree(device_value);

    if (host_value != 42) {
        std::fprintf(stderr, "cuda smoke mismatch: got %d\n", host_value);
        return 1;
    }
    std::printf("CUDA smoke: PASS (41 + 1 = %d)\n", host_value);
    return 0;
}
