#pragma once

#include <memory>
#include <span>
#if defined(PNAM_PRECOMPUTED_CONDITIONING)
#include <cstdint>
#endif
#include "NeuralModelImpl.h"

namespace NeuralAudio
{
struct ControlSpec
{
    std::string name;
    float minimum, maximum, defaultValue;
    std::vector<std::string> positions; // display order (index_sw)
    std::vector<int> positionValues; // associated original neural 0..N-1 value
    bool IsSwitch() const { return !positions.empty(); }
};
#if defined(PNAM_PRECOMPUTED_CONDITIONING)

// Control values prepared off the audio thread (ParametricModel::PrepareControlValues): the
// network values, the Linear Volume target and, for the active network when it has a
// hypernetwork, its output. Sized once by MakePreparedControls; reusable.
class PreparedControls
{
public:
    PreparedControls() = default;
private:
    friend class ParametricModel;
    std::vector<float> display, native, neural;
    double volumeTarget = 1;
    size_t branch = 0;
    std::uint64_t modelSignature = 0;
    bool ready = false;
    bool conditioned = false; // weights holds the hypernetwork output for neural
    std::vector<float> weights;
};
#endif

// Mono PNAM runtime, independent of JUCE. Load/prepare/quality changes are
// non-realtime operations. Serialize control updates with Process on the audio thread.
class ParametricModel final : public NeuralModelImpl
{
public:
    ParametricModel();
    ~ParametricModel() override;
    void LoadFromJson(const nlohmann::json& source);
    const std::vector<ControlSpec>& GetControls() const;
    std::span<const float> GetControlValues() const;
    void SetControlValues(std::span<const float> values);
#if defined(PNAM_PRECOMPUTED_CONDITIONING)
    // SetControlValues in two halves (option PNAM_PRECOMPUTED_CONDITIONING). PrepareControlValues
    // validates and runs the hypernetwork of the active network on the calling thread (a control
    // thread; it may overlap Process, not another PrepareControlValues on this model).
    // CommitPrepared hands the result over between Process() calls like SetControlValues, without
    // allocating or running the hypernetwork; a model loaded from the same file (e.g. the second
    // copy of a 2x oversampled network) may take it too, at the same quality.
    // Model loads, quality changes, and MakePreparedControls must not overlap
    // preparation. Prepare again after a quality change. Host owns publication.
    // CommitPrepared never throws (it runs on the audio thread): it returns false, changing
    // nothing, for an object that is not prepared, comes from another model or from another
    // quality; prepare again then.
    PreparedControls MakePreparedControls() const;
    void PrepareControlValues(std::span<const float> values, PreparedControls& out) const;
    [[nodiscard]] bool CommitPrepared(const PreparedControls& prepared) noexcept;
#endif
    // Independent, model-sample-time cadence and ramp (milliseconds). Both
    // default to 100 ms. HyperWaveNet uses linear per-sample coefficient ramps.
    // Call these setters between Process() calls, not concurrently with audio.
    void SetWeightUpdateIntervalMs(float ms);
    void SetWeightSmoothingMs(float ms);
    [[nodiscard]] float GetWeightUpdateIntervalMs() const;
    [[nodiscard]] float GetWeightSmoothingMs() const;
    const nlohmann::json& GetMetadataJson() const;
    bool HasInputCalibration() const;
    bool HasOutputCalibration() const;
    bool HasLoudness() const;

    void SetOutputMode(OutputMode mode) override;
    OutputMode GetOutputMode() const override;
    OutputMode GetEffectiveOutputMode() const override;
    void SetAudioInputLevelDBu(float level) override;
    float GetOutputGainDB() const;
    float GetRecommendedInputDBAdjustment() override;
    // As with static models, the host applies this trim after Process().
    float GetRecommendedOutputDBAdjustment() override { return GetOutputGainDB(); }

    EModelLoadMode GetLoadMode() override { return EModelLoadMode::NAMCore; }
    bool HasQualityScaling() override;
    float GetQualityScaleFactor() override;
    bool IsQualityChangeRealtimeSafe(float factor) override;
    void SetQualityScaleFactor(float factor) override;
    int GetReceptiveFieldSize() override;
    void SetMaxAudioBufferSize(int size) override;
    void Process(const float* input, float* output, size_t samples) override;
    void Prewarm() override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace NeuralAudio
