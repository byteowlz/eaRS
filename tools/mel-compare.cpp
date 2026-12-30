// Standalone benchmark for the two native mel APIs; never linked into eaRS.
// Arguments: local mono, 16 kHz, little-endian f32 clips, up to 20 s each.
#include "hex_dsp.h"
#include "transcribe-mel.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

using Samples = std::vector<float>;
using Clock = std::chrono::steady_clock;

static void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

static Samples load(const char *path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = file.tellg();
    check(bytes > 0 && bytes <= 20 * 16000 * 4 && bytes % 4 == 0, "bad clip size");
    Samples pcm(bytes / 4);
    file.seekg(0);
    check(bool(file.read(reinterpret_cast<char *>(pcm.data()), bytes)), "short read");
    for (float x : pcm) check(std::isfinite(x), "invalid PCM");
    return pcm;
}

static void difference(const Samples &reference, const Samples &actual) {
    double peak = 0, squared = 0;
    for (size_t i = 0; i < reference.size(); ++i) {
        double delta = std::abs(double(reference[i]) - actual[i]);
        check(std::isfinite(delta), "nonfinite feature");
        peak = std::max(peak, delta);
        squared += delta * delta;
    }
    std::cout << ' ' << peak << '/' << std::sqrt(squared / reference.size());
}

static void blood_mel(const Samples &pcm, Samples &out, uint64_t shared, int lane) {
    // Includes handle open, fresh scratch and close, not process/runtime startup.
    const auto handle = lane == 4 ? hex_dsp_mel_open_parakeet() : shared;
    check(handle != 0, "open Blood mel");
    auto compute = lane == 2 ? hex_dsp_mel_compute : hex_dsp_mel_compute_par;
    const auto frames = compute(handle, pcm.data(), pcm.size(), out.data(), out.size());
    if (lane == 4) hex_dsp_mel_close(handle);
    check(frames == static_cast<int64_t>(out.size() / 128), "Blood mel");
}

static void compare(const Samples &pcm, transcribe::MelFrontend &cpp, uint64_t blood) {
    const int frames = cpp.n_frames_for(pcm.size());
    check(frames > 1 && frames == hex_dsp_mel_out_frames(blood, pcm.size()), "frame mismatch");
    Samples baseline(frames * 128);
    Samples outputs[3] = {baseline, baseline, baseline};
    constexpr int lanes = 5;
    std::vector<double> times[lanes];
    // Rotate first position equally across the twenty measured rounds.
    for (int round = -3; round < 20; ++round) {
        for (int k = 0; k < lanes; ++k) {
            const int lane = (round + lanes + k) % lanes;
            const auto start = Clock::now();
            if (lane < 2) {
                int bins, produced;
                auto status = cpp.compute(pcm.data(), pcm.size(), baseline, bins, produced,
                                          lane == 0 ? 1 : 0);
                check(status == TRANSCRIBE_OK && bins == 128 && produced == frames, "C++ mel");
            } else {
                blood_mel(pcm, outputs[lane - 2], blood, lane);
            }
            const std::chrono::duration<double, std::micro> elapsed = Clock::now() - start;
            if (round >= 0) times[lane].push_back(elapsed.count());
        }
        check(std::memcmp(outputs[1].data(), outputs[2].data(), baseline.size() * sizeof(float)) == 0,
              "reused and fresh parallel Blood features differ");
    }
    std::cout << frames;
    for (auto &lane : times) {
        std::sort(lane.begin(), lane.end());
        std::cout << ' ' << (lane[9] + lane[10]) / 2 << '/' << lane[18];
    }
    difference(baseline, outputs[0]);
    difference(baseline, outputs[1]);
    std::cout << '\n';
}

int main(int argc, char **argv) try {
    check(argc > 1 && argc <= 9 && hex_dsp_abi_version() == 1, "need 1-8 clips and ABI 1");
    transcribe::MelFrontend cpp(transcribe::MelConfig{});
    auto blood = hex_dsp_mel_open_parakeet();
    check(blood && hex_dsp_mel_n_mels(blood) == 128, "Parakeet frontend");
    std::cout << "frames cpp1_us cpp_auto_us blood1_us blood_par_us blood_fresh_par_us serial_err parallel_err\n";
    for (int i = 1; i < argc; ++i) compare(load(argv[i]), cpp, blood);
    hex_dsp_mel_close(blood);
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
