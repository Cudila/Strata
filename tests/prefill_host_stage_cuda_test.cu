#include "../src/core/expert_host_stage.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    constexpr std::size_t slots = 8, copies = 96, up_bytes = 123457, down_bytes = 65431;
    constexpr std::size_t bytes = up_bytes + down_bytes;
    std::vector<std::vector<std::uint8_t>> up(copies, std::vector<std::uint8_t>(up_bytes));
    std::vector<std::vector<std::uint8_t>> down(copies, std::vector<std::uint8_t>(down_bytes));
    for (std::size_t n = 0; n < copies; ++n) {
        for (std::size_t i = 0; i < up_bytes; ++i) up[n][i] = std::uint8_t(n * 17 + i * 3);
        for (std::size_t i = 0; i < down_bytes; ++i) down[n][i] = std::uint8_t(n * 11 + i * 7);
    }
    std::vector<std::uint8_t*> host(slots, nullptr);
    std::vector<cudaEvent_t> done(slots, nullptr);
    std::vector<bool> busy(slots, false);
    std::uint8_t* device = nullptr;
    cudaStream_t stream = nullptr;
    if (cudaMalloc((void**) &device, copies * bytes) != cudaSuccess ||
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return 2;
    for (std::size_t i = 0; i < slots; ++i) {
        if (cudaMallocHost((void**) &host[i], bytes) != cudaSuccess ||
            cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming) != cudaSuccess) return 2;
    }
    {
        strata::core::ExpertHostStagePool pool(host, 4);
        for (std::size_t start = 0; start < copies; start += slots) {
            for (std::size_t s = 0; s < slots; ++s) {
                if (busy[s] && cudaEventSynchronize(done[s]) != cudaSuccess) return 2;
                pool.submit(s, up[start + s].data(), up_bytes, down[start + s].data(), down_bytes);
            }
            for (std::size_t s = 0; s < slots; ++s) {
                pool.wait(s);
                if (cudaMemcpyAsync(device + (start + s) * bytes, host[s], bytes,
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess ||
                    cudaEventRecord(done[s], stream) != cudaSuccess) return 2;
                busy[s] = true;
            }
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) return 2;
    }
    std::vector<std::uint8_t> result(copies * bytes);
    if (cudaMemcpy(result.data(), device, result.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return 2;
    for (std::size_t n = 0; n < copies; ++n) {
        for (std::size_t i = 0; i < bytes; ++i) {
            const std::uint8_t expected = i < up_bytes ? up[n][i] : down[n][i - up_bytes];
            if (result[n * bytes + i] != expected) {
                std::cerr << "GPU copy mismatch: copy " << n << ", offset " << i << '\n';
                return 1;
            }
        }
    }
    for (std::size_t i = 0; i < slots; ++i) { cudaEventDestroy(done[i]); cudaFreeHost(host[i]); }
    cudaStreamDestroy(stream);
    cudaFree(device);
    std::cout << "prefill host stage: 96 GPU copies matched\n";
}
