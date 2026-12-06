#include "../src/core/expert_host_stage.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    constexpr std::size_t slots = 8;
    constexpr std::size_t capacity = 4096;
    std::vector<std::vector<std::uint8_t>> destination(slots, std::vector<std::uint8_t>(capacity, 0xcc));
    std::vector<std::vector<std::uint8_t>> up(slots, std::vector<std::uint8_t>(1103));
    std::vector<std::vector<std::uint8_t>> down(slots, std::vector<std::uint8_t>(1709));
    std::vector<std::uint8_t*> buffers;
    for (auto& slot : destination) buffers.push_back(slot.data());

    {
        strata::core::ExpertHostStagePool pool(buffers, 4);
        for (int round = 0; round < 100; ++round) {
            for (std::size_t s = 0; s < slots; ++s) {
                for (std::size_t i = 0; i < up[s].size(); ++i) up[s][i] = std::uint8_t(i * 7 + s + round);
                for (std::size_t i = 0; i < down[s].size(); ++i) down[s][i] = std::uint8_t(i * 13 + s + round);
                std::fill(destination[s].begin(), destination[s].end(), 0xcc);
                pool.submit(s, up[s].data(), up[s].size(), down[s].data(), down[s].size());
            }
            for (std::size_t reverse = slots; reverse-- > 0;) {
                pool.wait(reverse);
                const auto& d = destination[reverse];
                if (!std::equal(up[reverse].begin(), up[reverse].end(), d.begin()) ||
                    !std::equal(down[reverse].begin(), down[reverse].end(), d.begin() + up[reverse].size()) ||
                    !std::all_of(d.begin() + up[reverse].size() + down[reverse].size(), d.end(),
                                 [](std::uint8_t x) { return x == 0xcc; })) {
                    std::cerr << "wrong bytes at round " << round << ", slot " << reverse << '\n';
                    return 1;
                }
            }
        }
        for (std::size_t s = 0; s < slots; ++s) {
            std::fill(destination[s].begin(), destination[s].end(), 0);
            pool.submit(s, up[s].data(), up[s].size(), down[s].data(), down[s].size());
        }
    }  // The worker pool must finish pending writes before destruction returns.
    for (std::size_t s = 0; s < slots; ++s) {
        if (!std::equal(up[s].begin(), up[s].end(), destination[s].begin()) ||
            !std::equal(down[s].begin(), down[s].end(), destination[s].begin() + up[s].size())) {
            std::cerr << "shutdown lost a pending copy in slot " << s << '\n';
            return 1;
        }
    }
    std::cout << "prefill host stage: byte checks and shutdown passed\n";
}
