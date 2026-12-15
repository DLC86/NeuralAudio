#include "ParametricModel.h"

#include <algorithm>
#include <array>
#include <numeric>
#include <optional>
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <NAM/dsp.h>
#include <NAM/get_dsp.h>
#include <NAM/favero_pnam.h>
#include <NAM/parametric_control.h>
#include <NAM/wavenet/hyper_a2.h>
#include <NAM/kernel_weight_smoothing.h>
#include "OutputGainCurve.h"

namespace NeuralAudio
{
namespace {
// Convert the new display-oriented "options" metadata to the pinned NAM core's
// legacy enum_names. This changes metadata only: one-hot neural value order and
// serialized weight tensors are NEVER reordered.
void NormalizeSwitchOptions(nlohmann::json& config)
{
    if (!config.is_object()) return;
    if (config.contains("params") && config["params"].is_array()) {
        for (auto& param : config["params"]) {
            if (!param.is_object() || !param.contains("options")) continue;
            if (param.value("type", "") != "switch")
                throw std::runtime_error("Only switches may specify options");
            const auto& options=param.at("options");
            if (!options.is_array() || options.size()<2)
                throw std::runtime_error("Switch options must contain at least two entries");
            std::vector<std::string> names(options.size());
            std::vector<bool> values(options.size(),false),positions(options.size(),false);
            for (const auto& option:options) {
                if (!option.is_object() || !option.contains("name") ||
                    !option["name"].is_string() || !option.contains("value") ||
                    !option["value"].is_number_integer() || !option.contains("index_sw") ||
                    !option["index_sw"].is_number_integer())
                    throw std::runtime_error("Switch option needs name, value and index_sw");
                const int v=option["value"].get<int>(), idx=option["index_sw"].get<int>();
                if (v<0 || idx<0 || static_cast<size_t>(v)>=options.size() ||
                    static_cast<size_t>(idx)>=options.size() ||
                    values[static_cast<size_t>(v)] || positions[static_cast<size_t>(idx)])
                    throw std::runtime_error("Switch value/index_sw must be unique 0..N-1 permutations");
                names[static_cast<size_t>(v)]=option["name"].get<std::string>();
                values[static_cast<size_t>(v)]=positions[static_cast<size_t>(idx)]=true;
            }
            if (param.contains("enum_names") && !param["enum_names"].is_null() &&
                param.at("enum_names") != names)
                throw std::runtime_error("Switch options disagree with enum_names");
            param["enum_names"]=names;
            param.erase("options");
        }
    }
    if (config.contains("submodels") && config["submodels"].is_array())
        for (auto& branch:config["submodels"])
            if (branch.is_object() && branch.contains("config"))
                NormalizeSwitchOptions(branch["config"]);
    if (config.contains("base_config"))
        NormalizeSwitchOptions(config["base_config"]);
}
#if defined(PNAM_PRECOMPUTED_CONDITIONING)
// Canonical model-content fingerprint, computed once offline at load. Same JSON
// in independently loaded instances has the same signature; no large comparisons
// or hashing on the audio thread. This is an accidental-mismatch guard, not a
// cryptographic authentication mechanism.
std::uint64_t PreparedModelSignature(const nlohmann::json& document)
{
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (unsigned char c : document.dump())
        hash = (hash ^ c) * UINT64_C(1099511628211);
    return hash;
}
#endif
} // namespace

struct ParametricModel::Impl
{
    std::vector<std::unique_ptr<nam::DSP>> models;
    std::vector<nam::IParametricControl*> controls;
    std::vector<nam::kernel_weight_smoothing::WeightSmoothingControl*> smoothers;
    std::vector<bool> controlPending, smoothingConfigPending;
#if defined(PNAM_PRECOMPUTED_CONDITIONING)
    // CommitPrepared: the hypernetwork output for neuralValues, per branch, until Process installs it.
    std::vector<std::vector<float>> preparedWeights;
    std::vector<bool> preparedValid;
    std::uint64_t modelSignature = 0;
#endif
    std::vector<int> updateCooldown;
    float weightUpdateIntervalMs = 100.0f;
    float weightSmoothingMs = 100.0f;

    int SamplesForMs(size_t branch, float ms) const
    {
        const double rate = models.at(branch)->GetExpectedSampleRate();
        return std::max(0, static_cast<int>(std::lround(rate * ms / 1000.0)));
    }

    void ConfigureSmoothing(size_t branch)
    {
        auto* smoothing = smoothers.at(branch);
        if (!smoothing || !smoothingConfigPending[branch] ||
            smoothing->HasActiveWeightSmoothing()) return;
        smoothing->ConfigureKernelSmoothing(SamplesForMs(branch, weightSmoothingMs), 2);
        smoothingConfigPending[branch] = false;
    }
    std::vector<ControlSpec> specs;
    pnam::OutputGainCurve volume;
    std::vector<float> values, neuralValues;
    // Optional display-order mapping. Neural weights always use original indices.
    std::vector<size_t> displayToNative;
    std::vector<float> displayValues;
    double volumeTarget=1,volumeCurrent=1,volumeAlpha=1;
    nlohmann::json metadata = nlohmann::json::object();
    std::vector<std::optional<float>> branchLoudness;
    size_t active = 0;
    float qualityFactor = 1.0f;
    int blockSize = 128;
    float outputReferenceLevel = 12, recommendedOutputGainDb = 0;
    std::optional<float> faveroTrimDb;
    OutputMode requested = OutputMode::Auto;
    OutputMode effective = OutputMode::Raw;

    bool HasNumber(const char* key) const
    {
        auto it = metadata.find(key);
        return it != metadata.end() && it->is_number() &&
               std::isfinite(it->get<double>()) && std::isfinite(it->get<float>());
    }
    bool HasLoudness() const
    {
        return (active < branchLoudness.size() && branchLoudness[active].has_value())
            || HasNumber("loudness");
    }
    float Loudness() const
    {
        if (active < branchLoudness.size() && branchLoudness[active])
            return *branchLoudness[active];
        return metadata.at("loudness").get<float>();
    }
    float GainDB() const
    {
        if (requested == OutputMode::Auto && faveroTrimDb) return *faveroTrimDb;
        if (effective == OutputMode::Calibrated)
            return metadata.at("output_level_dbu").get<float>() - outputReferenceLevel;
        if (effective == OutputMode::Normalized)
            return -18.0f - Loudness();
        return 0;
    }
    void UpdateGain()
    {
        effective = requested;
        if (requested == OutputMode::Auto && faveroTrimDb)
        {
            // No calibration/normalization: Auto uses the file playback trim.
            effective = OutputMode::Raw;
        }
        else if (requested == OutputMode::Auto)
        {
            std::string gear;
            auto it = metadata.find("gear_type");
            if (it != metadata.end() && it->is_string()) gear = it->get<std::string>();
            std::transform(gear.begin(), gear.end(), gear.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            effective = (gear == "amp" || gear == "pedal_amp" || gear == "amp_cab" ||
                         gear == "amp_pedal_cab") ? OutputMode::Normalized : OutputMode::Calibrated;
        }
        if ((effective == OutputMode::Calibrated && !HasNumber("output_level_dbu")) ||
            (effective == OutputMode::Normalized && !HasLoudness()))
            effective = OutputMode::Raw;
        recommendedOutputGainDb = GainDB();
        if (!std::isfinite(recommendedOutputGainDb) ||
            !std::isfinite(std::pow(10.0f, recommendedOutputGainDb / 20.0f))) {
            effective = OutputMode::Raw;
            recommendedOutputGainDb = 0;
        }
    }
};

ParametricModel::ParametricModel() : impl(std::make_unique<Impl>()) { loader = nullptr; }
ParametricModel::~ParametricModel() = default;

void ParametricModel::LoadFromJson(const nlohmann::json& document)
{
    const bool favero = nam::IsFaveroPNAM(document);
    const auto source = favero ? nam::FaveroPNAMHostView(document) : document;
    auto next = std::make_unique<Impl>();
    next->requested = impl->requested;
    // Capture the interface reference for this model load; subsequent input
    // calibration changes affect drive only.
    next->outputReferenceLevel = audioInputLevelDBu;
    next->weightUpdateIntervalMs = impl->weightUpdateIntervalMs;
    next->weightSmoothingMs = impl->weightSmoothingMs;
    if (favero && document.contains("output_trim_db"))
        next->faveroTrimDb = document.at("output_trim_db").get<float>();
    const auto* gainConfig = pnam::OutputGainCurve::FindConfig(source);
    const auto originalBase=pnam::OutputGainCurve::NeuralSource(source);
    auto base=originalBase;
    NormalizeSwitchOptions(base["config"]);
    const auto architecture = base.at("architecture").get<std::string>();
    const bool a2 = architecture == "HyperA2" ||
                    architecture == "ParametricSlimmableContainer";
    nam::ScopedPrewarmOnResetDefault noPrewarm(false);
    next->branchLoudness.resize(a2 ? 2 : 1);
    for (int i = 0; i < (a2 ? 2 : 1); ++i)
    {
        if (a2) {
            const auto& entry = base.at("config").at("submodels").at(i);
            const auto& branchMetadata = entry.contains("model") && entry["model"].is_object()
                ? entry["model"].value("metadata", nlohmann::json::object())
                : entry.value("metadata", nlohmann::json::object());
            if (branchMetadata.is_object() && branchMetadata.contains("loudness") &&
                branchMetadata["loudness"].is_number()) {
                const double value = branchMetadata["loudness"].get<double>();
                if (std::isfinite(value) && std::isfinite(static_cast<float>(value)))
                    next->branchLoudness[i] = static_cast<float>(value);
            }
        }
        auto child = a2 ? nam::wavenet::SelectHyperA2Branch(base, i == 0) : base;
        // Preserve the source metadata verbatim for the host, but do not pass
        // invalid optional level fields to NAM Core's numeric metadata parser.
        if (child.contains("metadata") && !child["metadata"].is_object())
            child["metadata"] = nlohmann::json::object();
        for (const char* key : {"input_level_dbu", "output_level_dbu", "loudness"})
            if (child.contains("metadata") && child["metadata"].contains(key)) {
                const auto& v = child["metadata"][key];
                if (!v.is_number() || !std::isfinite(v.get<double>()) || !std::isfinite(v.get<float>()))
                    child["metadata"].erase(key);
            }
        auto model = favero ? nam::LoadFaveroPNAM(document) : nam::get_dsp(child);
        auto* control = dynamic_cast<nam::IParametricControl*>(model.get());
        if (!control || model->NumInputChannels() != 1 || model->NumOutputChannels() != 1)
            throw std::runtime_error("PNAM requires a mono parametric model");
        next->controls.push_back(control);
        next->models.push_back(std::move(model));
    }
    next->active = next->models.size() - 1; // Full is the default, independent of export preference.
    next->smoothers.resize(next->models.size(), nullptr);
    next->controlPending.resize(next->models.size(), false);
    next->smoothingConfigPending.resize(next->models.size(), true);
    next->updateCooldown.resize(next->models.size(), 0);
#if defined(PNAM_PRECOMPUTED_CONDITIONING)
    next->modelSignature = PreparedModelSignature(document);
    next->preparedWeights.resize(next->models.size());
    next->preparedValid.resize(next->models.size(), false);
    for (size_t i = 0; i < next->models.size(); ++i)
        if (auto* p = dynamic_cast<nam::IPrecomputedConditioning*>(next->models[i].get()))
            next->preparedWeights[i].resize(p->ConditionedSize());
#endif
    for (size_t i = 0; i < next->models.size(); ++i) {
        next->smoothers[i] =
            dynamic_cast<nam::kernel_weight_smoothing::WeightSmoothingControl*>(next->models[i].get());
        next->ConfigureSmoothing(i);
    }
    const auto& rawSpecs = originalBase.at("config").at("params");
    for (const auto& spec : next->controls.front()->GetParamSpecs())
        next->specs.push_back({spec.name, spec.min, spec.max, spec.defaultValue, spec.enum_names});
    for (size_t i=0;i<next->specs.size();++i) {
        auto& spec=next->specs[i];
        if (!spec.IsSwitch()) continue;
        spec.positionValues.resize(spec.positions.size());
        std::iota(spec.positionValues.begin(), spec.positionValues.end(), 0);
        if (!rawSpecs.at(i).contains("options")) continue;
        const auto names=spec.positions; // names still in original neural order
        for (const auto& entry:rawSpecs.at(i).at("options")) {
            const int value=entry.at("value").get<int>();
            const int display=entry.at("index_sw").get<int>();
            spec.positions.at(static_cast<size_t>(display))=names.at(static_cast<size_t>(value));
            spec.positionValues.at(static_cast<size_t>(display))=value;
        }
    }
    const auto initial = next->controls.front()->GetParams();
    next->neuralValues.assign(initial.begin(), initial.end());
    next->values = next->neuralValues;
    if (gainConfig) {
        next->volume.Load(*gainConfig,next->specs.size());
        for (const auto& s:next->specs) if (s.name==next->volume.name)
            throw std::runtime_error("Output volume is already a neural control");
        next->values.insert(next->values.begin()+static_cast<std::ptrdiff_t>(next->volume.index),next->volume.defaultValue);
        next->specs.insert(next->specs.begin()+static_cast<std::ptrdiff_t>(next->volume.index),ControlSpec{
            next->volume.name,static_cast<float>(next->volume.minimum),static_cast<float>(next->volume.maximum),static_cast<float>(next->volume.defaultValue),{}});
        next->volumeTarget=next->volumeCurrent=next->volume.Evaluate(next->volume.defaultValue);
        const double rate=next->models.front()->GetExpectedSampleRate();
        next->volumeAlpha=1-std::exp(-1/(.005*(rate>0 ? rate : 48000)));
    }
    // New files can assign a single presentation index across neural controls
    // and Linear Volume. Older files without neural indices remain unchanged.
    const auto& stored = originalBase.at("config").at("params");
    const bool indexed = std::any_of(stored.begin(), stored.end(),
        [](const nlohmann::json& entry) { return entry.contains("index"); });
    if (indexed) {
        const size_t count = next->specs.size();
        if (stored.size() + (next->volume.enabled ? 1u : 0u) != count)
            throw std::runtime_error("PNAM display control count mismatch");
        next->displayToNative.resize(count);
        std::vector<bool> seen(count, false);
        size_t neural = 0;
        for (size_t native = 0; native < count; ++native) {
            size_t display = native;
            if (!next->volume.enabled || native != next->volume.index) {
                const auto& entry = stored.at(neural++);
                if (!entry.contains("index") || !entry.at("index").is_number_integer())
                    throw std::runtime_error("PNAM requires all neural display indices");
                const int pos = entry.at("index").get<int>();
                if (pos < 0 || static_cast<size_t>(pos) >= count)
                    throw std::runtime_error("PNAM display index outside range");
                display = static_cast<size_t>(pos);
            }
            if (seen[display]) throw std::runtime_error("Duplicate PNAM display index");
            seen[display] = true;
            next->displayToNative[display] = native;
        }
        const auto nativeSpecs = next->specs;
        const auto rawValues = next->volume.enabled
            ? std::span<const float>(next->values)
            : next->controls.front()->GetParams();
        next->displayValues.resize(count);
        for (size_t display = 0; display < count; ++display) {
            const size_t native = next->displayToNative[display];
            next->specs[display] = nativeSpecs[native];
            next->displayValues[display] = rawValues[native];
        }
    }
    next->metadata = source.value("metadata", nlohmann::json::object());
    if (!next->metadata.is_object()) next->metadata = nlohmann::json::object();
    next->UpdateGain();
    impl = std::move(next);
    metadata.clear();
    modelInputLevelDBu = 12;
    modelOutputLevelDBu = 12;
    modelLoudnessDB = -18;
    ReadNAMConfig(source);
    SetMaxAudioBufferSize(loader ? loader->GetDefaultMaxAudioBufferSize() : 128);
    SetQualityScaleFactor(loader ? loader->GetDefaultQualityScaleFactor() : 1.0f);
}

const std::vector<ControlSpec>& ParametricModel::GetControls() const { return impl->specs; }
std::span<const float> ParametricModel::GetControlValues() const
{
    if (!impl->displayToNative.empty()) return impl->displayValues;
    return impl->values;
}
void ParametricModel::SetControlValues(std::span<const float> values)
{
    // Validate once, before committing either variant. Both branches share identical specs.
    if (values.size() != impl->specs.size()) throw std::invalid_argument("PNAM control count");
    for (size_t i = 0; i < values.size(); ++i)
    {
        const auto& s = impl->specs[i];
        const float v = values[i];
        if (!std::isfinite(v) || v < s.minimum || v > s.maximum ||
            (s.IsSwitch() && (v != std::floor(v) || v < 0 || v >= s.positions.size())))
            throw std::invalid_argument("PNAM control value outside its range");
    }
    std::vector<float> reordered;
    std::span<const float> nativeValues = values;
    if (!impl->displayToNative.empty()) {
        reordered.resize(values.size());
        for (size_t display = 0; display < values.size(); ++display)
            reordered[impl->displayToNative[display]] = values[display];
        nativeValues = reordered;
    }
    if (impl->volume.enabled) {
        bool changed=false;
        size_t n=0;
        for (size_t i=0;i<nativeValues.size();++i) if (i!=impl->volume.index) {
            changed |= impl->neuralValues[n]!=nativeValues[i];
            impl->neuralValues[n++]=nativeValues[i];
        }
        if (changed) {
#if defined(PNAM_PRECOMPUTED_CONDITIONING)
            std::fill(impl->preparedValid.begin(), impl->preparedValid.end(), false);
#endif
            for (size_t i=0;i<impl->controls.size();++i) {
                if (impl->smoothers[i]) impl->controlPending[i] = true;
                else impl->controls[i]->SetParams(impl->neuralValues);
            }
        }
        std::copy(nativeValues.begin(),nativeValues.end(),impl->values.begin());
        impl->volumeTarget=impl->volume.Evaluate(nativeValues[impl->volume.index]);
    } else {
        const bool changed = !std::equal(nativeValues.begin(), nativeValues.end(),
                                         impl->neuralValues.begin());
        if (changed) {
#if defined(PNAM_PRECOMPUTED_CONDITIONING)
            std::fill(impl->preparedValid.begin(), impl->preparedValid.end(), false);
#endif
            impl->neuralValues.assign(nativeValues.begin(), nativeValues.end());
            impl->values = impl->neuralValues;
            for (size_t i=0;i<impl->controls.size();++i) {
                if (impl->smoothers[i]) impl->controlPending[i] = true;
                else impl->controls[i]->SetParams(nativeValues);
            }
        }
    }
    if (!impl->displayToNative.empty())
        impl->displayValues.assign(values.begin(), values.end());
}
#if defined(PNAM_PRECOMPUTED_CONDITIONING)
PreparedControls ParametricModel::MakePreparedControls() const
{
    PreparedControls p;
    p.display.resize(impl->specs.size());
    p.native.resize(impl->specs.size());
    p.neural.resize(impl->neuralValues.size());
    size_t most = 0;
    for (const auto& w : impl->preparedWeights) most = std::max(most, w.size());
    p.weights.reserve(most);
    return p;
}

void ParametricModel::PrepareControlValues(std::span<const float> values, PreparedControls& out) const
{
    // Invalidate a staging object until a complete preparation succeeds.
    out.ready = false;
    // The same checks and mapping as SetControlValues, into out.
    if (values.size() != impl->specs.size()) throw std::invalid_argument("PNAM control count");
    for (size_t i = 0; i < values.size(); ++i)
    {
        const auto& s = impl->specs[i];
        const float v = values[i];
        if (!std::isfinite(v) || v < s.minimum || v > s.maximum ||
            (s.IsSwitch() && (v != std::floor(v) || v < 0 || v >= s.positions.size())))
            throw std::invalid_argument("PNAM control value outside its range");
    }
    out.display.assign(values.begin(), values.end());
    out.native.resize(values.size());
    if (!impl->displayToNative.empty())
        for (size_t display = 0; display < values.size(); ++display)
            out.native[impl->displayToNative[display]] = values[display];
    else
        std::copy(values.begin(), values.end(), out.native.begin());
    out.neural.clear();
    for (size_t i = 0; i < out.native.size(); ++i)
        if (!impl->volume.enabled || i != impl->volume.index)
            out.neural.push_back(out.native[i]);
    out.volumeTarget = impl->volume.enabled ? impl->volume.Evaluate(out.native[impl->volume.index]) : 1.0;
    out.branch = impl->active;
    auto* pre = dynamic_cast<const nam::IPrecomputedConditioning*>(impl->models.at(impl->active).get());
    out.conditioned = pre != nullptr;
    if (pre)
        pre->ComputeConditioned(out.neural, out.weights);
    else
        out.weights.clear();
    out.modelSignature = impl->modelSignature;
    out.ready = true;
}

bool ParametricModel::CommitPrepared(const PreparedControls& p) noexcept
{
    // SetControlValues' effect, with the hypernetwork output carried along: no allocation
    // (same sizes), no hypernetwork on this thread. Every check comes before any change, and
    // a rejection returns false instead of throwing: this runs on the audio thread.
    if (!p.ready || p.modelSignature != impl->modelSignature ||
        p.display.size() != impl->specs.size() ||
        p.native.size() != impl->values.size() || p.neural.size() != impl->neuralValues.size())
        return false; // another model, or not prepared
    if (p.branch != impl->active)
        return false; // another quality: prepare again
    const auto* pre = dynamic_cast<const nam::IPrecomputedConditioning*>(impl->models[p.branch].get());
    if (p.conditioned != (pre != nullptr) ||
        (pre && p.weights.size() != impl->preparedWeights[p.branch].size()))
        return false; // conditioning layout mismatch

    const bool changed = !std::equal(p.neural.begin(), p.neural.end(), impl->neuralValues.begin());
    if (changed)
    {
        std::copy(p.neural.begin(), p.neural.end(), impl->neuralValues.begin());
        std::fill(impl->preparedValid.begin(), impl->preparedValid.end(), false);
        for (size_t i = 0; i < impl->controls.size(); ++i)
        {
            const bool ours = p.conditioned && i == p.branch;
            if (ours) {
                std::copy(p.weights.begin(), p.weights.end(), impl->preparedWeights[i].begin());
                impl->preparedValid[i] = true;
            }
            if (impl->smoothers[i]) impl->controlPending[i] = true;
            else if (ours)
                dynamic_cast<nam::IPrecomputedConditioning*>(impl->models[i].get())
                    ->SetParamsConditioned(impl->neuralValues, impl->preparedWeights[i]);
            else impl->controls[i]->SetParams(impl->neuralValues);
        }
    }
    else if (p.conditioned && impl->controlPending[p.branch]) {
        // A newly selected Full/Lite branch can still have a pending update
        // for the same shared controls. Refresh its prepared coefficients even
        // though the controls themselves have not changed.
        std::copy(p.weights.begin(), p.weights.end(), impl->preparedWeights[p.branch].begin());
        impl->preparedValid[p.branch] = true;
    }
    std::copy(p.native.begin(), p.native.end(), impl->values.begin());
    if (impl->volume.enabled)
        impl->volumeTarget = p.volumeTarget;
    if (!impl->displayToNative.empty())
        std::copy(p.display.begin(), p.display.end(), impl->displayValues.begin());
    return true;
}
#endif
void ParametricModel::SetWeightUpdateIntervalMs(const float ms)
{
    if (!std::isfinite(ms) || ms < 0 || ms > 10000)
        throw std::invalid_argument("Weight-update interval must be 0..10000 ms");
    impl->weightUpdateIntervalMs = ms;
    for (size_t i=0;i<impl->updateCooldown.size();++i)
        impl->updateCooldown[i] = std::min(impl->updateCooldown[i], impl->SamplesForMs(i, ms));
}
void ParametricModel::SetWeightSmoothingMs(const float ms)
{
    if (!std::isfinite(ms) || ms < 0 || ms > 10000)
        throw std::invalid_argument("Weight smoothing must be 0..10000 ms");
    impl->weightSmoothingMs = ms;
    for (size_t i=0;i<impl->smoothers.size();++i) {
        impl->smoothingConfigPending[i] = true;
        impl->ConfigureSmoothing(i);
    }
}
float ParametricModel::GetWeightUpdateIntervalMs() const { return impl->weightUpdateIntervalMs; }
float ParametricModel::GetWeightSmoothingMs() const { return impl->weightSmoothingMs; }

const nlohmann::json& ParametricModel::GetMetadataJson() const { return impl->metadata; }
bool ParametricModel::HasInputCalibration() const { return impl->HasNumber("input_level_dbu"); }
bool ParametricModel::HasOutputCalibration() const { return impl->HasNumber("output_level_dbu"); }
bool ParametricModel::HasLoudness() const { return impl->HasLoudness(); }
void ParametricModel::SetOutputMode(OutputMode mode)
{
    if (mode != OutputMode::Raw && mode != OutputMode::Calibrated &&
        mode != OutputMode::Normalized && mode != OutputMode::Auto)
        throw std::invalid_argument("Invalid output mode");
    impl->requested = mode;
    impl->UpdateGain();
}
OutputMode ParametricModel::GetOutputMode() const { return impl->requested; }
OutputMode ParametricModel::GetEffectiveOutputMode() const { return impl->effective; }
void ParametricModel::SetAudioInputLevelDBu(float value)
{
    if (!std::isfinite(value)) throw std::invalid_argument("Invalid interface calibration");
    NeuralModel::SetAudioInputLevelDBu(value);
    // Output-mode gain remains referenced to the calibration at model load.
}
float ParametricModel::GetOutputGainDB() const { return impl->recommendedOutputGainDb; }
float ParametricModel::GetRecommendedInputDBAdjustment()
{
    return HasInputCalibration() ? NeuralModel::GetRecommendedInputDBAdjustment() : 0;
}
bool ParametricModel::HasQualityScaling() { return impl->models.size() == 2; }
float ParametricModel::GetQualityScaleFactor() { return HasQualityScaling() ? impl->qualityFactor : 1.0f; }
bool ParametricModel::IsQualityChangeRealtimeSafe(float factor)
{
    return std::isfinite(factor) && (!HasQualityScaling() || (factor < 0.5f ? 0u : 1u) == impl->active);
}
void ParametricModel::SetQualityScaleFactor(float factor)
{
    if (!std::isfinite(factor)) throw std::invalid_argument("Invalid quality factor");
    if (!HasQualityScaling()) return;
    const auto next = factor < 0.5f ? 0u : 1u;
    impl->qualityFactor = factor;
    if (impl->active != next) {
        impl->active = next;
        impl->UpdateGain(); // Loudness belongs to the selected Lite/Full branch.
    }
}
int ParametricModel::GetReceptiveFieldSize() { return impl->models.at(impl->active)->GetPrewarmSamples(); }
void ParametricModel::SetMaxAudioBufferSize(int size)
{
    if (size <= 0) throw std::invalid_argument("PNAM buffer size must be positive");
    impl->blockSize = size;
    for (auto& model : impl->models) model->Reset(model->GetExpectedSampleRate(), size);
}
void ParametricModel::Process(const float* input, float* output, size_t samples)
{
    auto& model = impl->models.at(impl->active);
    while (samples)
    {
        impl->ConfigureSmoothing(impl->active);
        // One hypernetwork evaluation per configured update window. Pending
        // host moves collapse to the latest destination, independently of
        // the kernel ramp. This uses model-sample time, not wall-clock time.
        const size_t branch = impl->active;
        if (impl->smoothers[branch] && impl->controlPending[branch] &&
            impl->updateCooldown[branch] == 0) {
#if defined(PNAM_PRECOMPUTED_CONDITIONING)
            auto* pre = dynamic_cast<nam::IPrecomputedConditioning*>(impl->models[branch].get());
            if (pre && impl->preparedValid[branch])
                pre->SetParamsConditioned(impl->neuralValues, impl->preparedWeights[branch]);
            else
                impl->controls[branch]->SetParams(impl->neuralValues);
            impl->preparedValid[branch] = false;
#else
            impl->controls[branch]->SetParams(impl->neuralValues);
#endif
            impl->controlPending[branch] = false;
            impl->updateCooldown[branch] =
                impl->SamplesForMs(branch, impl->weightUpdateIntervalMs);
        }
        int count = static_cast<int>(std::min(samples, static_cast<size_t>(impl->blockSize)));
        // If another control request is waiting, split exactly at the next
        // permitted model-sample boundary rather than delaying it to the
        // following arbitrary host callback/block size.
        if (impl->smoothers[branch] && impl->controlPending[branch] &&
            impl->updateCooldown[branch] > 0)
            count = std::min(count, impl->updateCooldown[branch]);
        auto* in = const_cast<float*>(input);
        auto* out = output;
        model->process(&in, &out, count);
        if (impl->volume.enabled) {
            for (int i=0;i<count;++i) {
                impl->volumeCurrent += impl->volumeAlpha*(impl->volumeTarget-impl->volumeCurrent);
                if (std::abs(impl->volumeTarget-impl->volumeCurrent)<1e-9) impl->volumeCurrent=impl->volumeTarget;
                output[i] *= static_cast<float>(impl->volumeCurrent);
            }
        }
        if (impl->smoothers[branch])
            impl->updateCooldown[branch] =
                std::max(0, impl->updateCooldown[branch] - count);
        ApplyDCBlocker(output, static_cast<size_t>(count));
        input += count; output += count; samples -= count;
    }
}
void ParametricModel::Prewarm()
{
    for (size_t i=0;i<impl->models.size();++i)
    {
        auto& model = impl->models[i];
        // Prewarm is explicitly offline; commit all pending controls and
        // reset the ramp before generating history for reproducible fixtures.
        impl->controls[i]->SetParams(impl->neuralValues);
        impl->controlPending[i] = false;
#if defined(PNAM_PRECOMPUTED_CONDITIONING)
        impl->preparedValid[i] = false;
#endif
        impl->updateCooldown[i] = 0;
        // Reset commits ConcatWaveNet's control ramps as well as audio history.
        // Prewarm is offline, including after a Full/Lite switch.
        model->Reset(model->GetExpectedSampleRate(), impl->blockSize);
        model->prewarm();
    }
}
} // namespace NeuralAudio
