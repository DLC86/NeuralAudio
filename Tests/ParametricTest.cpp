#include "NeuralAudio/ParametricModel.h"
#include <cmath>
#include <fstream>
#include <iostream>
#include "NeuralAudio/NeuralModelImpl.h"
#include <stdexcept>

using NeuralAudio::OutputMode;
using NeuralAudio::ParametricModel;
void Check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
nlohmann::json Read(const std::filesystem::path& path) {
    std::ifstream file(path);
    return nlohmann::json::parse(file);
}
std::unique_ptr<ParametricModel> Load(nlohmann::json source, NeuralAudio::NeuralModelLoader& loader) {
    std::unique_ptr<NeuralAudio::NeuralModel> model(loader.CreateFromJson(source, ".pnam"));
    auto* p = dynamic_cast<ParametricModel*>(model.get());
    Check(p != nullptr, "PNAM loader did not create a parametric model");
    p->SetDCBlockerEnabled(false);
    model.release();
    return std::unique_ptr<ParametricModel>(p);
}


void TestFaveroPNAM(NeuralAudio::NeuralModelLoader& loader) {
    const auto source = nlohmann::json::parse(R"PNAM({"format":"pnam","version":1,"amplifier":"Synthetic FiLM","controls":[{"id":"gain","label":"Gain","min":0,"max":10,"default":5,"model_min":0,"model_max":1,"capture_step":0.2}],"base_nam":{"version":"0.7.0","architecture":"WaveNet","sample_rate":48000,"metadata":{},"config":{"layers":[{"input_size":1,"condition_size":1,"head":{"out_channels":1,"kernel_size":1,"bias":true},"channels":1,"kernel_sizes":[1],"dilations":[1],"activation":[{"type":"Tanh"}],"bottleneck":1,"head1x1":{"active":false,"out_channels":1,"groups":1},"layer1x1":{"active":true,"groups":1},"groups_input":1,"groups_input_mixin":1,"conv_pre_film":{"active":false,"shift":true,"groups":1},"conv_post_film":{"active":false,"shift":true,"groups":1},"input_mixin_pre_film":{"active":false,"shift":true,"groups":1},"input_mixin_post_film":{"active":false,"shift":true,"groups":1},"activation_pre_film":{"active":false,"shift":true,"groups":1},"activation_post_film":{"active":false,"shift":true,"groups":1},"layer1x1_post_film":{"active":false,"shift":true,"groups":1},"head1x1_post_film":{"active":false,"shift":true,"groups":1},"gating_mode":["none"],"secondary_activation":[null],"slimmable":null}],"head":null,"head_scale":1},"weights":[1,1,0,0,1,0,1,0,1]},"film_linear":[{"scale":[[0.5]],"shift":[[0.25]],"bias":[0.1]}],"output_trim_db":6})PNAM");
    {
        auto playbackSource = source;
        std::unique_ptr<NeuralAudio::NeuralModel> playback(
            loader.CreateFromJson(playbackSource, ".pnam"));
        Check(playback && playback->GetDCBlockerEnabled(), "DC blocker must default on");
        std::vector<float> silence(128, 0.0f), output(128);
        for (int block = 0; block < 375; ++block)
            playback->Process(silence.data(), output.data(), silence.size());
        Check(std::abs(output.back()) < 1e-6f, "DC blocker must remove the model bias");
        playback->SetDCBlockerEnabled(false);
        playback->Process(silence.data(), output.data(), silence.size());
        Check(!playback->GetDCBlockerEnabled() && std::abs(output.back()) > 0.1f,
              "Opting out must restore the model bias");
    }
    auto model = Load(source, loader);
    const auto& specs = model->GetControls();
    Check(specs.size() == 1 && specs[0].name == "Gain" && specs[0].minimum == 0 &&
          specs[0].maximum == 10 && model->GetControlValues()[0] == 5,
          "Favero PNAM control metadata mismatch");
    Check(!model->HasQualityScaling(), "Favero PNAM must have one fixed size");
    Check(std::abs(model->GetOutputGainDB() - 6) < 1e-6f, "Favero default trim");
    for (auto mode : {OutputMode::Raw, OutputMode::Auto}) {
        model->SetOutputMode(mode);
        for (const float dial : {5.f, 0.f, 10.f, 2.5f}) {
            model->SetControlValues(std::vector<float>{dial});
            std::vector<float> in(64, .2f), out(64);
            model->Process(in.data(), out.data(), in.size());
            const float g = dial / 10;
            const float trim = mode == OutputMode::Auto ? 6.f : 0.f;
            Check(model->GetRecommendedOutputDBAdjustment() == trim, "Favero host trim");
            const float expected = std::tanh((1 + .5f*g)*.2f + .25f*g + .1f);
            for (float v : out)
                Check(std::isfinite(v) && std::abs(v - expected) < 4e-4f,
                      "Favero Process must not apply output trim");
        }
    }
    bool rejected = false;
    try { model->SetControlValues(std::vector<float>{11}); } catch (...) { rejected = true; }
    Check(rejected && model->GetControlValues()[0] == 2.5f, "Favero invalid control accepted");
    auto bad = source; bad["film_linear"][0]["scale"] = nlohmann::json::array();
    rejected = false;
    try { auto invalid = Load(bad, loader); } catch (...) { rejected = true; }
    Check(rejected, "Favero malformed FiLM matrix accepted");
    bad = source; bad["base_nam"]["weights"].erase(bad["base_nam"]["weights"].begin());
    rejected = false;
    try { auto invalid = Load(bad, loader); } catch (...) { rejected = true; }
    Check(rejected, "Favero truncated WaveNet weights accepted");
}

void TestOutputVolume(const nlohmann::json& base, NeuralAudio::NeuralModelLoader& loader) {
    auto source=base;
    const nlohmann::json curve={{"schema_version",1},{"name","Volume"},{"index",1},
        {"min",0.},{"max",10.},{"default",5.},{"interpolation","pchip"},
        {"points",{{0.,0.},{10.,1.}}},
        {"segments",{{{"left",0.},{"right",10.},{"coefficients",{0.,0.,.1,0.}}}}}};
    const auto oldWrapped = [&] {
        auto wrapped = base;
        wrapped["architecture"]="ParametricOutputGain";
        wrapped["config"]={{"base_architecture",base["architecture"]},
            {"base_config",base["config"]},{"output_gain",curve}};
        return wrapped;
    }();
    const auto newExtended = [&] {
        auto extended = base;
        extended["architecture"]="ParametricSlimmableContainer";
        extended["extensions"]["linear_volume"]=curve;
        return extended;
    }();
    for (const auto& encoded : {oldWrapped, newExtended}) {
      for (float quality : {1.f,0.f}) {
        auto model=Load(encoded,loader), reference=Load(base,loader);
        model->SetQualityScaleFactor(quality); reference->SetQualityScaleFactor(quality);
        model->SetOutputMode(OutputMode::Raw); reference->SetOutputMode(OutputMode::Raw);
        Check(model->GetControls().size()==3 && model->GetControls()[1].name=="Volume","Volume UI order");
        model->SetControlValues(std::vector<float>{2,5,0});
        reference->SetControlValues(std::vector<float>{2,0});
        model->Prewarm(); reference->Prewarm();
        std::vector<float> input(4096,.1f), actual(4096), expected(4096);
        model->Process(input.data(),actual.data(),4096);
        reference->Process(input.data(),expected.data(),4096);
        for (size_t i=0;i<actual.size();++i)
            Check(std::abs(actual[i]-.5f*expected[i])<2e-5,"Volume must scale output after neural processing");
        model->SetControlValues(std::vector<float>{2,0,0});
        model->Process(input.data(),actual.data(),4096);
        Check(std::abs(actual.back())<1e-7,"Smoothed volume must reach mute");
        bool rejected=false;
        try { model->SetControlValues(std::vector<float>{2,11,0}); } catch (...) {rejected=true;}
        Check(rejected && model->GetControlValues()[1]==0,"Invalid volume changed controls");
      }
    }

    // UI indices are independent of the hypernetwork's fixed positional encoding.
    // Position 0 is the second neural control, position 1 is Volume, position 2
    // is the first neural control. Exercise both quality branches and API mapping.
    auto indexed = newExtended;
    indexed["config"]["params"][0]["index"] = 2;
    indexed["config"]["params"][1]["index"] = 0;
    for (auto& child : indexed["config"]["submodels"])
        child["config"]["params"] = indexed["config"]["params"];
    for (float quality : {1.f, 0.f}) {
        auto sorted = Load(indexed, loader), reference = Load(base, loader);
        sorted->SetQualityScaleFactor(quality);
        reference->SetQualityScaleFactor(quality);
        sorted->SetOutputMode(OutputMode::Raw);
        reference->SetOutputMode(OutputMode::Raw);
        Check(sorted->GetControls()[0].name == base["config"]["params"][1]["name"].get<std::string>() &&
              sorted->GetControls()[1].name == "Volume" &&
              sorted->GetControls()[2].name == base["config"]["params"][0]["name"].get<std::string>(),
              "NeuralAudio did not honor shared visual indices");
        sorted->SetControlValues(std::vector<float>{0, 5, 2});
        reference->SetControlValues(std::vector<float>{2, 0});
        const auto displayed = sorted->GetControlValues();
        Check(displayed.size() == 3 && displayed[0] == 0 && displayed[1] == 5 &&
              displayed[2] == 2, "Displayed control values do not follow indices");
        sorted->Prewarm();
        reference->Prewarm();
        std::vector<float> input(4096, .1f), actual(4096), expected(4096);
        sorted->Process(input.data(), actual.data(), input.size());
        reference->Process(input.data(), expected.data(), input.size());
        for (size_t i = 0; i < actual.size(); ++i)
            Check(std::abs(actual[i] - .5f * expected[i]) < 2e-5,
                  "Control display mapping changed audio");
    }
    auto invalidIndices = indexed;
    invalidIndices["config"]["params"][0]["index"] = 0;  // duplicate
    bool invalidRejected = false;
    try { auto ignored = Load(invalidIndices, loader); } catch (...) { invalidRejected = true; }
    Check(invalidRejected, "Duplicate display indices were accepted");


    // The optional order works equally well without a volume extension.
    auto neuralOnly = base;
    neuralOnly["architecture"] = "ParametricSlimmableContainer";
    neuralOnly["config"]["params"][0]["index"] = 1;
    neuralOnly["config"]["params"][1]["index"] = 0;
    for (auto& child : neuralOnly["config"]["submodels"])
        child["config"]["params"] = neuralOnly["config"]["params"];
    auto orderedNeural = Load(neuralOnly, loader);
    Check(orderedNeural->GetControls()[0].name == base["config"]["params"][1]["name"].get<std::string>() &&
          orderedNeural->GetControls()[1].name == base["config"]["params"][0]["name"].get<std::string>(),
          "Neural-only display order was not applied");
    orderedNeural->SetControlValues(std::vector<float>{0, 2});
    Check(orderedNeural->GetControlValues()[0] == 0 &&
          orderedNeural->GetControlValues()[1] == 2,
          "Neural-only displayed values were not mapped");

    // A container without any extensions must still load and have exactly the
    // same audio and controls as the historical HyperA2 container.
    auto modernBase=base;
    modernBase["architecture"]="ParametricSlimmableContainer";
    auto modern=Load(modernBase,loader), legacy=Load(base,loader);
    Check(modern->GetControls().size()==legacy->GetControls().size(),
          "Renamed container changed neural controls");
    modern->SetOutputMode(OutputMode::Raw);
    legacy->SetOutputMode(OutputMode::Raw);
    modern->Prewarm(); legacy->Prewarm();
    std::vector<float> input(4096,.1f), actual(4096), expected(4096);
    modern->Process(input.data(),actual.data(),4096);
    legacy->Process(input.data(),expected.data(),4096);
    for (size_t i=0;i<actual.size();++i)
        Check(std::abs(actual[i]-expected[i])<2e-5,
              "Renamed container must preserve HyperA2 neural audio");
}

void TestLinearKernelWeightSmoothing(const std::filesystem::path& dir,
                                     NeuralAudio::NeuralModelLoader& loader) {
    const auto source = Read(dir / "hyper_a2_low_rank.nam");
    auto smooth = Load(source, loader);
    auto chunked = Load(source, loader);
    auto immediate = Load(source, loader);
    for (auto* p : {smooth.get(), chunked.get(), immediate.get()}) {
        p->SetOutputMode(OutputMode::Raw);
        p->SetWeightUpdateIntervalMs(0); // isolate the interpolation itself
    }
    smooth->SetWeightSmoothingMs(100);
    chunked->SetWeightSmoothingMs(100);
    immediate->SetWeightSmoothingMs(0);
    smooth->Prewarm(); chunked->Prewarm(); immediate->Prewarm();
    std::vector<float> knobs(smooth->GetControlValues().begin(), smooth->GetControlValues().end());
    bool changed = false;
    for (size_t i=0; i<knobs.size(); ++i) {
        const auto& spec = smooth->GetControls()[i];
        if (!spec.IsSwitch()) {
            knobs[i] = std::abs(knobs[i] - spec.minimum) > 0.01f
                ? spec.minimum : spec.maximum;
            changed = true;
            break;
        }
    }
    Check(changed, "Smoothing fixture must contain a continuous knob");
    for (auto* p : {smooth.get(), chunked.get(), immediate.get()})
        p->SetControlValues(knobs);
    const size_t n = 24000;
    std::vector<float> input(n), smoothed(n), segmented(n), direct(n);
    for (size_t i=0; i<n; ++i)
        input[i] = 0.16f * std::sin(static_cast<float>(i) * 0.023f);
    smooth->Process(input.data(), smoothed.data(), n);
    immediate->Process(input.data(), direct.data(), n);
    size_t offset = 0;
    while (offset < n) {
        const size_t count = std::min(n-offset, static_cast<size_t>(17 + (offset % 251)));
        chunked->Process(input.data()+offset, segmented.data()+offset, count);
        offset += count;
    }
    float earlyDelta=0, lateDelta=0, blockDelta=0;
    for (size_t i=0; i<n; ++i) {
        Check(std::isfinite(smoothed[i]) && std::isfinite(direct[i]) &&
              std::isfinite(segmented[i]), "Smoothing emitted nonfinite audio");
        blockDelta=std::max(blockDelta, std::abs(smoothed[i]-segmented[i]));
        if (i < 4800) earlyDelta=std::max(earlyDelta,std::abs(smoothed[i]-direct[i]));
        if (i >= n-1000) lateDelta=std::max(lateDelta,std::abs(smoothed[i]-direct[i]));
    }
    Check(earlyDelta > 1e-7f, "Linear ramp did not change audio during movement");
    Check(blockDelta < 2e-5f, "Linear ramp depends on host block partitioning");
    Check(lateDelta < 2e-5f, "Linear ramp did not converge to exact conditioned weights");
}

void TestAutoOutputModeAllModels() {
    struct StaticProbe : NeuralAudio::NeuralModelImpl {
        using NeuralAudio::NeuralModelImpl::ReadNAMConfig;
        using NeuralAudio::NeuralModelImpl::ReadKerasConfig;
    };
    StaticProbe amp;
    amp.ReadNAMConfig(nlohmann::json{{"version","0.9.0"},
        {"metadata",{{"gear_type","amp"},{"loudness",-14.0f},{"output_level_dbu",6.0f}}}});
    Check(amp.GetOutputMode() == OutputMode::Auto &&
          amp.GetEffectiveOutputMode() == OutputMode::Normalized &&
          std::abs(amp.GetRecommendedOutputDBAdjustment() + 4.f) < 1e-6f,
          "Static AMP Auto normalization");
    amp.SetOutputMode(OutputMode::Calibrated);
    Check(std::abs(amp.GetRecommendedOutputDBAdjustment() + 6.f) < 1e-6f,
          "Explicit Calibrated output");
    amp.SetAudioInputLevelDBu(24.f);
    Check(std::abs(amp.GetRecommendedOutputDBAdjustment() + 6.f) < 1e-6f,
          "Static input calibration must not modify output trim");
    amp.SetOutputMode(OutputMode::Raw);
    amp.SetOutputMode(OutputMode::Calibrated);
    Check(std::abs(amp.GetRecommendedOutputDBAdjustment() + 6.f) < 1e-6f,
          "Static output mode change recalculated from modified input calibration");
    amp.SetOutputMode(OutputMode::Auto);
    Check(std::abs(amp.GetRecommendedOutputDBAdjustment() + 4.f) < 1e-6f,
          "Static Auto level changed after input calibration");
    StaticProbe pedal;
    pedal.ReadNAMConfig(nlohmann::json{{"version","0.9.0"},
        {"metadata",{{"gear_type","pedal"},{"output_level_dbu",15.f}}}});
    Check(pedal.GetOutputMode() == OutputMode::Auto &&
          pedal.GetEffectiveOutputMode() == OutputMode::Calibrated &&
          std::abs(pedal.GetRecommendedOutputDBAdjustment() - 3.f) < 1e-6f,
          "Static pedal Auto calibration");
    StaticProbe missing;
    missing.ReadNAMConfig(nlohmann::json{{"version","0.9.0"}});
    Check(missing.GetEffectiveOutputMode() == OutputMode::Raw &&
          missing.GetRecommendedOutputDBAdjustment() == 0.f,
          "Missing calibration metadata falls back to Raw");
    StaticProbe keras;
    keras.ReadKerasConfig(nlohmann::json{{"out_gain",3.5f}});
    Check(keras.GetOutputMode() == OutputMode::Auto &&
          keras.GetEffectiveOutputMode() == OutputMode::Normalized &&
          std::abs(keras.GetRecommendedOutputDBAdjustment() - 3.5f) < 1e-6f,
          "Keras out_gain Auto compatibility");
}

void TestSwitchOptionIndices(const std::filesystem::path& dir,
                             NeuralAudio::NeuralModelLoader& loader) {
    auto old=Read(dir/"switch_hyper.nam");
    auto modern=old;
    auto& sw=modern["config"]["params"][0];
    sw["options"]=nlohmann::json::array({
        {{"name","Clean"},{"value",0},{"index_sw",2}},
        {{"name","Crunch"},{"value",1},{"index_sw",0}},
        {{"name","Lead"},{"value",2},{"index_sw",1}},
    });
    sw.erase("enum_names");
    auto original=Load(old, loader), converted=Load(modern, loader);
    const auto& control=converted->GetControls()[0];
    Check(control.positions==std::vector<std::string>({"Crunch","Lead","Clean"}),
          "Switch display positions must follow index_sw");
    Check(control.positionValues==std::vector<int>({1,2,0}),
          "Switch display-to-neural mapping must preserve original values");
    converted->SetOutputMode(OutputMode::Raw);
    original->SetOutputMode(OutputMode::Raw);
    auto values=std::vector<float>(original->GetControlValues().begin(),
                                  original->GetControlValues().end());
    values[0]=1;
    original->SetControlValues(values);
    converted->SetControlValues(values);
    original->Prewarm(); converted->Prewarm();
    std::vector<float> input(8192,0.1f), a(8192), b(8192);
    original->Process(input.data(),a.data(),a.size());
    converted->Process(input.data(),b.data(),b.size());
    for (size_t i=0;i<a.size();++i)
        Check(std::abs(a[i]-b[i])<2e-5f,"Switch metadata changed neural audio");
    auto invalid=modern;
    invalid["config"]["params"][0]["options"][0]["index_sw"]=0;
    bool rejected=false;
    try { auto model=Load(invalid,loader); } catch (...) {rejected=true;}
    Check(rejected,"Duplicate switch index_sw was accepted");
}

#if defined(PNAM_PRECOMPUTED_CONDITIONING)
#include <cstdint>
#include <atomic>
#include <thread>
#include <exception>
#include "PreparedAllocationProbe.h"

// A FiLMA2 model with arbitrary small weights (deterministic), for the FiLM side of
// PrepareControlValues: two controls, Gain (continuous) and Mode (two-position switch).
nlohmann::json SyntheticFilmA2(int channels, bool neural) {
    constexpr int layers = 23, encoded = 3; // A2's layer count; Gain + one-hot of two positions
    const int width = 2 * layers * channels; // [layer][channel][gamma_delta, beta]
    const size_t base = channels == 3 ? 1871 : 12146;
    const int in = neural ? 16 : encoded;
    // Hypernetwork::SerializedStateCount: trunk, final layer, then a zero anchor of `width`.
    const size_t state = (neural ? 16 * encoded + 16 : 0) + width * in + width + width;
    std::vector<float> weights(base + state, 0.f);
    uint32_t seed = 12345u + static_cast<uint32_t>(channels) * 7u + (neural ? 1u : 0u);
    auto next = [&seed] { seed = seed * 1664525u + 1013904223u; return (seed >> 8) / 8388608.f - 1.f; };
    for (size_t i = 0; i < base; ++i) weights[i] = .05f * next();
    for (size_t i = base; i < weights.size() - static_cast<size_t>(width); ++i) weights[i] = .1f * next();
    const nlohmann::json layer = {
        {"input_size", 1}, {"condition_size", 1}, {"channels", channels}, {"bottleneck", channels},
        // A2's fixed topology (nam::wavenet::a2_fast::kKernelSizes / kDilations)
        {"kernel_sizes", {6,6,6,6,6,6,6,6,6,6,6,6,6,6,15,15,6,6,6,6,6,6,6}},
        {"dilations", {1,3,7,17,41,101,239,1,3,7,17,41,101,239,1,13,1,3,7,17,41,101,239}},
        {"activation", std::vector<nlohmann::json>(layers, {{"type", "LeakyReLU"}, {"negative_slope", .01}})},
        {"gating_mode", std::vector<std::string>(layers, "none")},
        {"head", {{"out_channels", 1}, {"kernel_size", 16}, {"bias", true}}},
        {"layer1x1", {{"active", true}, {"groups", 1}}}};
    const auto params = nlohmann::json::array({
        {{"name", "Gain"}, {"min", 0}, {"max", 10}, {"default", 5}, {"type", "continuous"}},
        {{"name", "Mode"}, {"min", 0}, {"max", 1}, {"default", 0}, {"type", "switch"}, {"enum_names", {"A", "B"}}}});
    return {{"architecture", "FiLMA2"}, {"version", "1.0.0"}, {"sample_rate", 48000},
            {"metadata", nlohmann::json::object()},
            {"config", {{"head_scale", 1}, {"layers", nlohmann::json::array({layer})}, {"params", params},
                        {"film", {{"conditioning", neural ? "neural" : "linear"}}}}},
            {"weights", weights}};
}

// PrepareControlValues + CommitPrepared must play exactly what SetControlValues plays, on the
// model that prepared the values and on a second copy that only takes the commit (2x oversampling).
void TestPreparedControls(const std::filesystem::path& dir, NeuralAudio::NeuralModelLoader& loader) {
    std::vector<std::pair<std::string, nlohmann::json>> sources;
    for (const char* file : {"hyper_a2_low_rank.nam", "hyper_a2_full.nam", "switch_a2.nam", "switch_concat.nam"})
        sources.emplace_back(file, Read(dir / file));
    for (int channels : {3, 8})
        for (bool neural : {false, true})
            sources.emplace_back(std::string("FiLMA2 ") + std::to_string(channels) + (neural ? " neural" : " linear"),
                                 SyntheticFilmA2(channels, neural));
    auto indexed = Read(dir / "hyper_a2_low_rank.nam");
    indexed["architecture"] = "ParametricSlimmableContainer";
    indexed["extensions"]["linear_volume"] = {
        {"schema_version",1},{"name","Volume"},{"index",1},
        {"min",0.},{"max",10.},{"default",5.},{"interpolation","pchip"},
        {"points",{{0.,0.},{10.,1.}}},
        {"segments",{{{"left",0.},{"right",10.},{"coefficients",{0.,0.,.1,0.}}}}}};
    auto& params = indexed["config"]["params"];
    params[0]["index"] = 2;
    params[1]["index"] = 0;
    params[1]["options"] = nlohmann::json::array({
        {{"name","Off"},{"value",0},{"index_sw",1}},
        {{"name","On"},{"value",1},{"index_sw",0}}});
    for (auto& child : indexed["config"]["submodels"])
        child["config"]["params"] = params;
    sources.emplace_back("Indexed controls and Linear Volume", indexed);
    for (const auto& [name, source] : sources) {
        for (bool lite : {false, true}) {
            auto direct = Load(source, loader);
            auto prepared = Load(source, loader);
            auto twin = Load(source, loader);
            for (auto* p : {direct.get(), prepared.get(), twin.get()}) {
                p->SetOutputMode(OutputMode::Raw);
                p->SetQualityScaleFactor(lite ? 0.0f : 1.0f);
                if (p->HasQualityScaling())
                    Check(p->IsQualityChangeRealtimeSafe(lite ? 0.0f : 1.0f) &&
                          !p->IsQualityChangeRealtimeSafe(lite ? 1.0f : 0.0f),
                          "Prepared controls test did not select the intended quality");
                p->Prewarm();
            }
            const auto& specs = direct->GetControls();
            auto staging = prepared->MakePreparedControls();
            std::vector<float> values(direct->GetControlValues().begin(), direct->GetControlValues().end());
            const size_t n = 48000, block = 64;
            std::vector<float> input(n), a(n), b(n), c(n);
            for (size_t i = 0; i < n; ++i)
                input[i] = 0.2f * std::sin(static_cast<float>(i) * 0.031f);
            size_t changes = 0;
            for (size_t pos = 0, step = 0; pos < n; pos += block, ++step) {
                if (step % 37 == 5) { // changes every ~50 ms: inside ramps and update windows
                    const size_t k = (step / 37) % values.size();
                    const auto& s = specs[k];
                    values[k] = s.IsSwitch() ? static_cast<float>(s.positionValues[(step / 37) % s.positionValues.size()])
                                             : (values[k] == s.maximum ? s.minimum : s.maximum);
                    direct->SetControlValues(values);
                    prepared->PrepareControlValues(values, staging);
                    {
                        PreparedAllocationProbe probe;
                        const bool taken = prepared->CommitPrepared(staging);
                        const bool twinTaken = twin->CommitPrepared(staging);
                        Check(probe.finish() == 0, "CommitPrepared performed a C++ heap allocation");
                        Check(taken && twinTaken, "CommitPrepared refused a valid preparation");
                    }
                    ++changes;
                }
                const size_t count = std::min(block, n - pos);
                direct->Process(input.data() + pos, a.data() + pos, count);
                {
                    PreparedAllocationProbe probe;
                    prepared->Process(input.data() + pos, b.data() + pos, count);
                    twin->Process(input.data() + pos, c.data() + pos, count);
                    Check(probe.finish() == 0, "Prepared audio path performed a C++ heap allocation");
                }
            }
            bool moving = false;
            for (size_t i = 0; i < n; ++i) {
                Check(std::isfinite(a[i]), "Prepared controls test model produced a non-finite sample");
                if (a[i] != b[i] || a[i] != c[i]) {
                    std::cerr << name << (lite ? " (lite)" : "") << ": sample " << i << " " << a[i] << " "
                              << b[i] << " " << c[i] << "\n";
                    Check(false, "Prepared controls differ from SetControlValues");
                }
                moving |= a[i] != a[0];
            }
            Check(changes > 20 && moving, "Prepared controls test played nothing");
            Check(std::equal(values.begin(), values.end(), prepared->GetControlValues().begin()),
                  "Prepared controls not reported by GetControlValues");
        }
    }
}

void TestPreparedContracts(const std::filesystem::path& dir, NeuralAudio::NeuralModelLoader& loader) {
    auto source = Read(dir / "hyper_a2_low_rank.nam");
    auto direct = Load(source, loader), prepared = Load(source, loader);
    for (auto* p : {direct.get(), prepared.get()}) {
        p->SetOutputMode(OutputMode::Raw);
        p->SetQualityScaleFactor(1.f);
        p->Prewarm();
    }
    auto staging = prepared->MakePreparedControls();
    std::vector<float> values(prepared->GetControlValues().begin(), prepared->GetControlValues().end());
    values[0] = prepared->GetControls()[0].maximum;
    // A rejection returns false (CommitPrepared runs on the audio thread: it never throws).
    Check(!prepared->CommitPrepared(staging), "Unprepared object was accepted");
    prepared->PrepareControlValues(values, staging);
    auto different = source;
    different["weights"][0] = different["weights"][0].get<float>() + .1f;
    auto wrong = Load(different, loader);
    const std::vector<float> before(wrong->GetControlValues().begin(), wrong->GetControlValues().end());
    Check(!wrong->CommitPrepared(staging), "Different model accepted prepared weights");
    Check(std::equal(before.begin(), before.end(), wrong->GetControlValues().begin()),
          "A rejected commit changed the controls");
    direct->SetControlValues(values);
    Check(prepared->CommitPrepared(staging), "Prepared Full commit refused");
    std::vector<float> in(512, .1f), a(512), b(512);
    direct->Process(in.data(), a.data(), in.size());
    prepared->Process(in.data(), b.data(), in.size());
    Check(a == b, "Prepared Full audio differs");
    // The Lite branch is still pending, but the shared controls have not changed.
    direct->SetQualityScaleFactor(0.f);
    prepared->SetQualityScaleFactor(0.f);
    Check(!prepared->CommitPrepared(staging), "Wrong-quality preparation was accepted");
    prepared->PrepareControlValues(values, staging);
    Check(prepared->CommitPrepared(staging), "Prepared Lite commit refused");
    direct->Process(in.data(), a.data(), in.size());
    prepared->Process(in.data(), b.data(), in.size());
    Check(a == b, "Prepared Lite after quality switch differs");

    // Prepare repeatedly on a real control thread while audio runs. No staging
    // publication until join, so the audio must remain identical to the reference.
    std::atomic<bool> start{false};
    std::exception_ptr error;
    // Apple libc++ in the macOS CI does not expose std::jthread.
    // Use std::thread and explicitly join even if the render throws.
    std::thread worker([&]{
        try {
            while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
            auto next = values;
            for (int i = 0; i < 128; ++i) {
                next[0] = i % 2 ? prepared->GetControls()[0].minimum : prepared->GetControls()[0].maximum;
                prepared->PrepareControlValues(next, staging);
            }
        } catch (...) { error = std::current_exception(); }
    });
    start.store(true, std::memory_order_release);
    bool equal = true;
    try {
        for (int i=0; i<128; ++i) {
            direct->Process(in.data(), a.data(), in.size());
            prepared->Process(in.data(), b.data(), in.size());
            equal &= a == b;
        }
    } catch (...) {
        worker.join();
        throw;
    }
    worker.join();
    if (error) std::rethrow_exception(error);
    Check(equal, "Concurrent preparation altered audio before commit");
    values[0] = prepared->GetControls()[0].minimum;
    direct->SetControlValues(values);
    Check(prepared->CommitPrepared(staging), "Concurrent preparation commit refused");
    for (int i=0; i<12; ++i) {
        direct->Process(in.data(), a.data(), in.size());
        prepared->Process(in.data(), b.data(), in.size());
        Check(a == b, "Concurrent preparation produced different committed audio");
    }
}
#endif
int main(int argc, char** argv) {
    try {
        Check(argc == 2, "Usage: pnam_test <fixtures>");
        const std::filesystem::path dir(argv[1]);
        const auto manifest = Read(dir / "manifest.json");
        const auto input = manifest.at("input").get<std::vector<float>>();
        TestAutoOutputModeAllModels();
        NeuralAudio::NeuralModelLoader loader;
        TestFaveroPNAM(loader);
        TestSwitchOptionIndices(dir, loader);
        TestLinearKernelWeightSmoothing(dir, loader);
#if defined(PNAM_PRECOMPUTED_CONDITIONING)
        TestPreparedControls(dir, loader);
        TestPreparedContracts(dir, loader);
#endif
        loader.SetDefaultMaxAudioBufferSize(257);
        TestOutputVolume(Read(dir/"hyper_a2_low_rank.nam"),loader);
        {
            auto model = Load(Read(dir/"hyper_a2_low_rank.nam"), loader);
            Check(model->GetOutputMode() == OutputMode::Auto,
                  "PNAM default requested output mode must be Auto");
            Check(model->GetWeightUpdateIntervalMs() == 100.0f &&
                  model->GetWeightSmoothingMs() == 100.0f,
                  "PNAM update interval and weight ramp must default to 100/100 ms");
            model->SetWeightUpdateIntervalMs(50);
            model->SetWeightSmoothingMs(75);
            Check(model->GetWeightUpdateIntervalMs() == 50.0f &&
                  model->GetWeightSmoothingMs() == 75.0f,
                  "PNAM update and smoothing intervals must be independent");
            model->SetWeightUpdateIntervalMs(100);
            model->SetWeightSmoothingMs(100);
        }
        double maximum = 0;
        for (const auto& test : manifest.at("cases")) {
            const auto source = Read(dir / test.at("model").get<std::string>());
            auto model = Load(source, loader);
            Check(model->GetQualityScaleFactor() == 1, "Full must be the default");
            Check(model->GetControls().size() == 2 && model->GetControls()[1].IsSwitch(), "Control specs");
            model->SetOutputMode(OutputMode::Raw);
            for (bool lite : {false, true}) {
                model->SetQualityScaleFactor(lite ? 0.0f : 1.0f);
                for (int index = 0; index < 2; ++index) {
                    const auto values = manifest.at("params")[index].get<std::vector<float>>();
                    model->SetControlValues(values);
                    model->Prewarm();
                    const auto expected = test.at("expected").at(lite ? "lite" : "full")[index]
                                              .get<std::vector<float>>();
                    std::vector<float> output(input.size());
                    model->Process(input.data(), output.data(), output.size()); // internally chunks safely
                    for (size_t i = 0; i < output.size(); ++i) {
                        Check(std::isfinite(output[i]), "Nonfinite audio");
                        maximum = std::max(maximum, std::abs(static_cast<double>(output[i]) - expected[i]));
                    }
                }
            }
            const auto before = std::vector<float>(model->GetControlValues().begin(), model->GetControlValues().end());
            auto invalid = before; invalid[1] = 0.5f;
            bool rejected = false;
            try { model->SetControlValues(invalid); } catch (const std::invalid_argument&) { rejected = true; }
            Check(rejected && std::equal(before.begin(), before.end(), model->GetControlValues().begin()),
                  "Invalid switch changed control values");
        }
        Check(maximum < 2e-5, "PNAM disagrees with PyTorch");

        const auto combinations = Read(dir / "switch_combinations.json");
        const auto switchInput = combinations.at("input").get<std::vector<float>>();
        size_t renders = 0;
        for (const auto& test : combinations.at("cases")) {
            auto model = Load(Read(dir / test.at("model").get<std::string>()), loader);
            model->SetOutputMode(OutputMode::Raw);
            Check(model->GetControls().size() == 5 && model->GetControls()[0].positions.size() == 3 &&
                  model->GetControls()[2].positions.size() == 2 && model->GetControls()[4].positions.size() == 5,
                  "Mixed control definitions");
            for (bool lite : {false, true}) {
                if (lite && !test.at("dual_size").get<bool>()) continue;
                model->SetQualityScaleFactor(lite ? 0.0f : 1.0f);
                for (size_t i = 0; i < combinations.at("settings").size(); ++i) {
                    const auto values = combinations.at("settings")[i].get<std::vector<float>>();
                    model->SetControlValues(values);
                    model->Prewarm();
                    std::vector<float> output(switchInput.size());
                    model->Process(switchInput.data(), output.data(), output.size());
                    const auto expected = test.at("expected").at(lite ? "lite" : "full")[i].get<std::vector<float>>();
                    double difference = 0;
                    for (size_t j = 0; j < output.size(); ++j) {
                        Check(std::isfinite(output[j]), "Nonfinite switch audio");
                        difference = std::max(difference, std::abs(static_cast<double>(output[j]) - expected[j]));
                    }
                    if (difference >= 2e-5)
                        throw std::runtime_error("Switch parity " + test.at("model").get<std::string>() +
                            " lite=" + std::to_string(lite) + " row=" + std::to_string(i) +
                            " max_error=" + std::to_string(difference));
                    ++renders;
                }
            }
        }
        Check(renders == 120, "Not all 3 x 2 x 5 switch combinations rendered");

        auto source = Read(dir / "hyper_a2_low_rank.nam");
        for (const char* gear : {"amp", "PEDAL_AMP", "amp_cab", "amp_pedal_cab", "pedal", "preamp", "studio", "unknown", ""}) {
            source["metadata"] = {{"input_level_dbu", 18}, {"output_level_dbu", 6}, {"loudness", -24},
                                  {"gear_type", gear}, {"custom", {{"esr", {0.01, 0.02}}}}};
            auto model = Load(source, loader);
            Check(model->GetMetadataJson() == source.at("metadata"), "Metadata was lost");
            model->SetAudioInputLevelDBu(12);
            model->SetOutputMode(OutputMode::Calibrated);
            Check(model->GetOutputGainDB() == -6, "Calibration sign");
            model->SetOutputMode(OutputMode::Normalized);
            Check(model->GetOutputGainDB() == 6, "Normalization gain");
            model->SetAudioInputLevelDBu(24);
            Check(model->GetRecommendedInputDBAdjustment() == 6,
                  "PNAM input calibration failed to change drive");
            model->SetOutputMode(OutputMode::Calibrated);
            Check(model->GetOutputGainDB() == -6,
                  "PNAM output gain changed with input calibration");
            model->SetOutputMode(OutputMode::Raw);
            model->SetOutputMode(OutputMode::Calibrated);
            Check(model->GetOutputGainDB() == -6,
                  "PNAM mode switching used the modified input calibration");
            model->SetOutputMode(OutputMode::Normalized);
            Check(model->GetOutputGainDB() == 6,
                  "PNAM normalization drifted after input calibration");
            // All architectures expose the output trim to the host. Process()
            // must render identical samples for all modes with the same input.
            const bool amp = std::string(gear) == "amp" || std::string(gear) == "PEDAL_AMP" ||
                std::string(gear) == "amp_cab" || std::string(gear) == "amp_pedal_cab";
            NeuralAudio::NeuralModel* generic = model.get();
            generic->SetOutputMode(OutputMode::Raw);
            model->Prewarm();
            std::vector<float> raw(input.size()), rendered(input.size());
            generic->Process(input.data(), raw.data(), raw.size());
            for (auto mode : {OutputMode::Raw, OutputMode::Normalized, OutputMode::Calibrated, OutputMode::Auto}) {
                generic->SetOutputMode(mode);
                const float expectedDb = mode == OutputMode::Raw ? 0.f :
                    (mode == OutputMode::Normalized || (mode == OutputMode::Auto && amp)) ? 6.f : -6.f;
                const float recommendedDb = generic->GetRecommendedOutputDBAdjustment();
                Check(recommendedDb == expectedDb && recommendedDb == model->GetOutputGainDB(),
                      "Generic output API does not expose PNAM host trim");
                model->Prewarm();
                generic->Process(input.data(), rendered.data(), rendered.size());
                const float gain = std::pow(10.f, recommendedDb / 20.f);
                const float expectedGain = std::pow(10.f, expectedDb / 20.f);
                for (size_t i = 0; i < raw.size(); ++i) {
                    Check(std::abs(rendered[i] - raw[i]) < 2e-5,
                          "Process unexpectedly applied output gain");
                    rendered[i] *= gain;
                    Check(std::abs(rendered[i] - raw[i] * expectedGain) < 2e-5,
                          "Host output gain mismatch");
                }
            }
            Check(model->GetEffectiveOutputMode() == (amp ? OutputMode::Normalized : OutputMode::Calibrated), "Auto gear rule");
            for (const char* missing : {"output_level_dbu", "loudness"}) {
                auto legacy = source;
                legacy["metadata"].erase(missing);
                auto old = Load(legacy, loader);
                const auto mode = std::string(missing) == "loudness" ? OutputMode::Normalized : OutputMode::Calibrated;
                old->SetOutputMode(mode);
                Check(old->GetEffectiveOutputMode() == OutputMode::Raw && old->GetOutputGainDB() == 0,
                      "Legacy model did not fall back to Raw");
                Check(old->GetOutputMode() == mode, "Requested mode was lost");
                old->SetOutputMode(OutputMode::Auto);
                if ((amp && std::string(missing) == "loudness") || (!amp && std::string(missing) == "output_level_dbu"))
                    Check(old->GetEffectiveOutputMode() == OutputMode::Raw, "Auto missing metadata fallback");
            }
        }
        {
            NeuralAudio::NeuralModelLoader calibratedLoader;
            calibratedLoader.SetAudioInputLevelDBu(18);
            source["metadata"] = {{"input_level_dbu",18},{"output_level_dbu",6},{"loudness",-24}};
            auto model = Load(source, calibratedLoader);
            model->SetOutputMode(OutputMode::Calibrated);
            Check(model->GetOutputGainDB() == -12,
                  "PNAM did not capture non-default loader calibration");
            model->SetAudioInputLevelDBu(24);
            Check(model->GetOutputGainDB() == -12,
                  "PNAM changed load-time calibration after input adjustment");
        }
        {
            // Real-world layout: shared calibration on the outer model, but
            // separate loudness for Lite and Full, with outer fallback.
            auto split = Read(dir / "hyper_a2_low_rank.nam");
            split["metadata"] = {{"input_level_dbu",18},{"output_level_dbu",6},
                                 {"loudness",-20},{"gear_type","amp"}};
            split["config"]["submodels"][0]["metadata"] = {{"loudness",-24}};
            split["config"]["submodels"][1]["metadata"] = {{"loudness",-22}};
            auto model = Load(split, loader);
            model->SetOutputMode(OutputMode::Normalized);
            Check(std::abs(model->GetRecommendedOutputDBAdjustment() - 4) < 1e-5f,
                  "PNAM Full child loudness ignored by host API");
            Check(model->IsQualityChangeRealtimeSafe(0.5f), "Boundary remains Full");
            Check(!model->IsQualityChangeRealtimeSafe(std::nextafter(0.5f, 0.f)), "Below boundary changes size");
            model->SetQualityScaleFactor(0.5f);
            Check(model->GetQualityScaleFactor() == 0.5f &&
                  std::abs(model->GetOutputGainDB() - 4) < 1e-5f, "Exact boundary must select Full");
            const float below = std::nextafter(0.5f, 0.f);
            model->SetQualityScaleFactor(below);
            Check(model->GetQualityScaleFactor() == below &&
                  model->IsQualityChangeRealtimeSafe(0.f) &&
                  !model->IsQualityChangeRealtimeSafe(0.5f), "Lite factor and realtime query must agree");
            Check(std::abs(model->GetRecommendedOutputDBAdjustment() - 6) < 1e-5f,
                  "PNAM Lite child loudness ignored by host API after quality switch");
            model->SetAudioInputLevelDBu(24);
            Check(std::abs(model->GetRecommendedInputDBAdjustment() - 6) < 1e-5f,
                  "PNAM input calibration did not use outer metadata");
            model->SetOutputMode(OutputMode::Calibrated);
            Check(std::abs(model->GetOutputGainDB() + 6) < 1e-5f,
                  "PNAM output calibration did not use outer metadata");
            for (const bool invalid : {false,true}) {
                auto fallback = split;
                if (invalid) fallback["config"]["submodels"][0]["metadata"]["loudness"] = nullptr;
                else fallback["config"]["submodels"][0]["metadata"].erase("loudness");
                auto fallbackModel = Load(fallback, loader);
                fallbackModel->SetQualityScaleFactor(0.f);
                fallbackModel->SetOutputMode(OutputMode::Normalized);
                Check(std::abs(fallbackModel->GetOutputGainDB() - 2) < 1e-5f,
                      "PNAM child loudness missing/invalid did not use outer fallback");
            }
        }
        for (auto invalid : {nlohmann::json(), nlohmann::json("bad"), nlohmann::json(1e300)}) {
            source["metadata"] = {{"output_level_dbu", invalid}, {"loudness", invalid}};
            auto model = Load(source, loader);
            for (auto mode : {OutputMode::Calibrated, OutputMode::Normalized}) {
                model->SetOutputMode(mode);
                Check(model->GetEffectiveOutputMode() == OutputMode::Raw, "Invalid level fallback");
            }
        }

        std::cout << "PNAM C++ controls, output modes, legacy fallback and PyTorch parity passed; max_error=" << maximum << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; return 1;
    }
}
