#include "NeuralAudio/NeuralModel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace NeuralAudio;
using Json = nlohmann::json;

static void Require(bool ok, const char* message)
{
    if (!ok) throw std::runtime_error(message);
}

static std::unique_ptr<NeuralModel> Load(NeuralModelLoader& loader, Json config, bool dc = false)
{
    std::unique_ptr<NeuralModel> model(loader.CreateFromJson(config, ".nam"));
    Require(model != nullptr, "Model load failed");
    Require(model->GetDCBlockerEnabled(), "DC blocker must default on");
    model->SetDCBlockerEnabled(dc);
    return model;
}

static Json Linear(std::vector<float> taps, float bias = 0)
{
    const auto size = taps.size();
    taps.push_back(bias);
    return {{"version", "0.7.0"}, {"architecture", "Linear"}, {"sample_rate", 48000},
            {"config", {{"receptive_field", size}, {"bias", true}}},
            {"weights", taps}};
}

static std::vector<float> Process(NeuralModel& model, const std::vector<float>& input,
                                  bool inPlace = false)
{
    // Irregular block lengths exercise partial SIMD tiles, history wraps and FFT boundaries.
    constexpr std::array<size_t, 7> blocks{1, 7, 16, 63, 64, 127, 33};
    std::vector<float> output(input.size());
    if (inPlace) output = input;
    for (size_t offset = 0, index = 0; offset < input.size(); ++index)
    {
        const auto count = std::min(blocks[index % blocks.size()], input.size() - offset);
        model.Process(inPlace ? output.data() + offset : input.data() + offset,
                      output.data() + offset, count);
        offset += count;
    }
    return output;
}

static void Near(const std::vector<float>& a, const std::vector<float>& b, float tolerance)
{
    Require(a.size() == b.size(), "Output length mismatch");
    float peakError = 0;
    for (size_t i = 0; i < a.size(); ++i)
    {
        Require(std::isfinite(a[i]) && std::isfinite(b[i]), "Non-finite model audio");
        peakError = std::max(peakError, std::abs(a[i] - b[i]));
    }
    if (peakError > tolerance)
    {
        std::cerr << "Peak error " << peakError << " (allowed " << tolerance << ")\n";
        throw std::runtime_error("Audio mismatch");
    }
}

static void TestLinearAndSequential()
{
    NeuralModelLoader loader;
    loader.SetDefaultMaxAudioBufferSize(128);
    // Long, sparse IR crosses the first FFT partition and the later nonuniform stage.
    std::vector<float> taps(4097, 0), input(12288, 0), expected(input.size(), 0);
    taps[0] = 0.8f; taps[33] = -0.3f; taps[1024] = 0.2f; taps[4096] = 0.1f;
    input[0] = 1; input[127] = -0.5f; input[577] = 0.7f;
    for (size_t i = 0; i < input.size(); ++i)
        if (input[i] != 0)
            for (size_t j = 0; j < taps.size() && i + j < expected.size(); ++j)
                expected[i + j] += taps[j] * input[i];

    auto linear = Load(loader, Linear(taps));
    Require(linear->GetLoadMode() == EModelLoadMode::Internal, "Linear didn't use internal convolver");
    Require(linear->GetReceptiveFieldSize() == 4096, "Unexpected Linear receptive field");
    Near(Process(*linear, input), expected, 2e-5f);
    linear->Prewarm();
    Near(Process(*linear, input, true), expected, 2e-5f);

    loader.SetExternalSampleRate(96000);
    auto oversampled = Load(loader, Linear({0.7f, -0.2f, 0.1f}));
    Require(oversampled->GetReceptiveFieldSize() == 4, "Linear dilation not scaled");
    std::vector<float> impulse(256), expected2(256);
    impulse[0] = 1; expected2[0] = .7f; expected2[2] = -.2f; expected2[4] = .1f;
    Near(Process(*oversampled, impulse), expected2, 2e-5f);
    loader.SetExternalSampleRate(48000);

    const Json seq = {{"version", "0.7.0"}, {"architecture", "Sequential"}, {"sample_rate", 48000},
                      {"config", {{"models", Json::array({Linear(taps), Linear({2.0f})})}}},
                      {"weights", Json::array()}};
    auto chain = Load(loader, seq);
    for (auto& sample : expected) sample *= 2;
    Near(Process(*chain, input, true), expected, 4e-5f);
    Require(chain->GetReceptiveFieldSize() == 4096, "Unexpected Sequential receptive field");

    const Json biased = {{"version", "0.7.0"}, {"architecture", "Sequential"}, {"sample_rate", 48000},
                         {"config", {{"models", Json::array({Linear({1.0f}, .2f), Linear({2.0f}, .1f)})}}},
                         {"weights", Json::array()}};
    auto raw = Load(loader, biased), filtered = Load(loader, biased, true);
    std::vector<float> silence(48000);
    auto rawOutput = Process(*raw, silence);
    auto filteredOutput = Process(*filtered, silence);
    Require(std::abs(rawOutput.back() - .5f) < 1e-5f, "Sequential raw bias lost");
    Require(std::abs(filteredOutput.back()) < 1e-5f, "Sequential DC blocker failed");
    auto standalone = Load(loader, Linear({1.0f}, .5f), true);
    Near(Process(*standalone, silence), filteredOutput, 1e-5f);
}

static void TestWaveNet(const std::filesystem::path& fixture)
{
    std::ifstream file(fixture);
    const auto source = Json::parse(file);
    NeuralModelLoader loader;
    loader.SetDefaultMaxAudioBufferSize(128);
    Require(loader.SetWaveNetLoadMode(EModelLoadMode::Internal), "Internal selection failed");
    std::vector<float> input(16000);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = .20f * std::sin(i * .023) + .11f * std::sin(i * .213);

    for (const auto& entry : source.at("config").at("submodels"))
    {
        auto standard = entry.at("model");
#ifdef TEST_DEFAULT_STANDARD_A2_NAMCORE
        NeuralModelLoader defaultLoader;
        auto defaultModel = Load(defaultLoader, standard);
        Require(defaultModel->GetLoadMode() == EModelLoadMode::NAMCore,
                "Default A2 must preserve the shared Core backend");
#endif
        auto dynamic = standard;
        dynamic["config"]["layers"][0]["dilations"][0] = 2;

        auto internalDynamic = Load(loader, dynamic);
        Require(internalDynamic->GetLoadMode() == EModelLoadMode::Internal && !internalDynamic->IsStatic(),
                "Nonstandard A2 did not use internal dynamic engine");

#ifdef TEST_NATIVE_STATIC_A2
        auto internal = Load(loader, standard);
        Require(internal->GetLoadMode() == EModelLoadMode::Internal && internal->IsStatic(),
                "Standard A2 did not use internal static engine");

        // At the normal sample rate, the optimized static engine and dynamic
        // engine should agree with a common reference. Core uses a separate kernel.
#ifdef TEST_NAMCORE
        NeuralModelLoader coreLoader;
        coreLoader.SetDefaultMaxAudioBufferSize(128);
        Require(coreLoader.SetWaveNetLoadMode(EModelLoadMode::NAMCore), "NAM Core unavailable");
        auto core = Load(coreLoader, standard);
        Require(core->GetLoadMode() == EModelLoadMode::NAMCore, "Core selection failed");
        Near(Process(*internal, input), Process(*core, input), 2e-3f);
#endif
        auto tanh = standard;
        for (auto& activation : tanh["config"]["layers"][0]["activation"])
            activation = Json{{"type", "Fasttanh"}};
        auto tanhModel = Load(loader, tanh);
        Require(tanhModel->GetLoadMode() == EModelLoadMode::Internal && tanhModel->IsStatic(),
                "Fasttanh A2 did not use static engine");
        // Mixed activations take the dynamic path even for the otherwise standard shape.
        tanh["config"]["layers"][0]["activation"][0] = Json{{"type", "LeakyReLU"}, {"negative_slope", .01}};
        auto mixed = Load(loader, tanh);
        Require(!mixed->IsStatic() && mixed->GetLoadMode() == EModelLoadMode::Internal,
                "Mixed activations did not use dynamic engine");
        auto output = Process(*tanhModel, input);
        Near(output, output, 0);
#endif

#ifdef TEST_NAMCORE
        NeuralModelLoader dynamicCoreLoader;
        dynamicCoreLoader.SetDefaultMaxAudioBufferSize(128);
        dynamicCoreLoader.SetWaveNetLoadMode(EModelLoadMode::NAMCore);
        auto reference = Load(dynamicCoreLoader, dynamic);
        Near(Process(*internalDynamic, input), Process(*reference, input), 2e-3f);
#endif
    }
}

int main(int argc, char** argv)
{
    try
    {
        Require(std::string(GetVersion()) == EXPECTED_NEURALAUDIO_VERSION, "C++ version API mismatch");
        Require(argc == 2, "Expected A2 model fixture");
        TestLinearAndSequential();
        TestWaveNet(argv[1]);
        std::cout << "Linear, Sequential and upstream WaveNet regressions passed\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
