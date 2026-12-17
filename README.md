# NeuralAudio PNAM

This is [DLC86's fork](https://github.com/DLC86/NeuralAudio) of
[Mike Oliphant's NeuralAudio](https://github.com/mikeoliphant/NeuralAudio).
The upstream project is a fast, portable C++ library for neural amp models,
including static NAM WaveNet/A1/A2, LSTM, and RTNeural models. **Those original
capabilities are retained**; the changes below are specific to this fork.

The main addition is a portable **parametric NAM (.pnam) inference runtime**,
designed for desktop and embedded Linux hosts that need to expose and change
knobs, switches, model quality, and playback calibration without flattening
the neural model to a fixed setting.

For a complete comparison with upstream, see the
[upstream → fork diff](https://github.com/mikeoliphant/NeuralAudio/compare/main...DLC86:NeuralAudio:main).
For implementation details, see the [PNAM integration guide](PNAM.md) and
[standalone C example](Examples/PnamRender.c).

## A2 backend comparison (0.1.8 draft)

The new upstream tiled internal WaveNet engine is available for static and
compatible non-standard A2 models. The shared NAM Core still serves parametric
models and unsupported configurations. Standard A2 uses the shared Core by
default pending hardware benchmarks; choose `SetWaveNetLoadMode(EModelLoadMode::Internal)`
explicitly to test the internal engine, or `EModelLoadMode::NAMCore` for the shared
Core. Configure `DEFAULT_STANDARD_A2_NAMCORE=OFF` for upstream-style automatic
internal engine preference.
Set `NAM_DISABLE_A2_PLANAR=1` before model creation to compare the previous
shared-Core layout. The internal engine does not replace the parametric
weight-ramping kernels. See [draft release notes](docs/release-0.1.8.md).

## What this fork adds or changes compared with upstream

### 1. Parametric model loading and backwards-compatible formats

- Loads **HyperWaveNet** (full and low-rank hypernetworks),
  **ConcatWaveNet**, and the original nested **HyperA2** Full/Lite format.
- Loads the newer **`ParametricSlimmableContainer`** name while retaining
  support for existing `HyperA2` exports. Both container names use the
  existing Full/Lite neural architecture internally; there is no retraining or
  weight conversion just to change the top-level name.
- Supports legacy **`ParametricOutputGain`** wrappers and the new optional
  **`extensions.linear_volume`** in a root-level `.pnam` object. Neural
  `config.params` and the network weights remain unchanged by this extension.
- Models without a volume extension continue to behave as before. Updated
  runtimes read old formats, but an older player that knows only `HyperA2`
  will **not** recognize `ParametricSlimmableContainer` automatically.

### 2. Runtime knobs, switches and Linear Volume DSP

- Enumerates continuous knobs and any number of categorical switches, with
  name, limits, default value, number of positions and position labels.
  Switches accept legacy `enum_names` and new `options` objects with
  `name`, original neural `value` and visual `index_sw`; reordered labels
  never change the switch's one-hot neural state.
- Allows validated parameter changes **without recreating the neural network**;
  the parametric NAM Core updates conditioned weights and retains the running
  convolution history. Rejects invalid counts, out-of-range knob values and
  invalid switch positions rather than applying a partial update.
- Hypernetwork weight updates are rate-limited by model-sample time and
  **interpolated linearly at every sample directly inside the convolution kernels**
  while the knobs move, with just one active audio network. Developers configure
  the two intervals independently using `SetWeightUpdateIntervalMs()` and
  `SetWeightSmoothingMs()`, both defaulting to **100 ms**. The C API exposes
  `PnamSetWeightUpdateIntervalMs` and `PnamSetWeightSmoothingMs`.
  When controls are stationary, the optimized steady-state kernels remain in use.
  Full and Lite maintain independent update clocks.
- A measured **Linear Volume** control may be exposed beside the neural
  controls. Its monotonic PCHIP curve is applied **after** the network as a
  separate output-gain stage, with smoothed changes to avoid clicks. It does
  not modify hypernetwork input dimensions or weights.
- This is a **mono neural inference path**. Host-side audio I/O, external
  resampling and host automation synchronization remain the host's
  responsibility.

### 3. Full/Lite selection and the parametric fast path

- Supports native Faverooo ParametricNAM v1 A1 FiLM files (fixed size; see [PNAM.md](PNAM.md)).
- Supports Full (default) and Lite variants of nested parametric models
  through the quality-scaling interface. Both use the same visible controls.
- Uses the pinned parametric NAM Core fork with A2-specialized kernels and
  small-block, multi-frame weight reuse when the model topology supports it;
  otherwise it falls back to the general parametric backend.
- Prepares and processes **only the active size**, rather than running two
  networks at once. Switching Full/Lite and calling `Prewarm()` are
  **not real-time-safe** operations; perform these outside the audio callback.
- Audio runs on arbitrary block sizes up to the prepared maximum, with
  internal splitting for larger requests and no additional block accumulation.

### 4. Metadata, calibration and output loudness

- Adds `Raw`, `Calibrated`, `Normalized` and `Auto` output modes for
  **all NeuralAudio models**, with **Auto as the default**. For static and
  parametric models alike, the host applies the gain returned by
  `GetRecommendedOutputDBAdjustment()` after `Process()`. Re-query it
  after changing the output mode or Full/Lite selection.
  **Migration:** previous versions applied PNAM output-mode gain inside
  `Process()`; hosts relying on that behavior must now apply the returned
  trim themselves, as they do for static models. Linear Volume remains
  part of the model's internal processing.
- Calibrated uses exported interface/output dBu metadata. Its output reference
  is captured when the model is loaded: changing the input calibration later
  adjusts drive, not output trim, even after switching output modes.
  Normalized targets **−18 dB** based on exported loudness. Auto chooses the
  appropriate mode using the model's `gear_type`; missing/nonfinite metadata
  safely falls back to Raw without inventing calibration values.
- Exposes requested versus effective output modes, calibration input level,
  and the full original metadata JSON, including custom and nested fields
  such as per-size training/validation statistics.

### 5. Expanded C API for portable/embedded hosts

The existing `NeuralAudioCAPI` gains:
`SetModelOutputMode`, `GetModelOutputMode`,
`GetModelEffectiveOutputMode` for all model types, and
`PnamSetWeightUpdateIntervalMs`, `PnamSetWeightSmoothingMs` for
parametric timing control, alongside
`CreateModelFromFileUtf8`, `IsParametric`, `PnamGetControlCount`,
`PnamGetControlName`, `PnamGetControlRange`, `PnamGetPositionCount`,
`PnamGetPositionName`, `PnamGetPositionValue`, `PnamSetControls`, `PnamSetOutputMode`,
`PnamGetOutputMode`, `PnamGetEffectiveOutputMode`,
`PnamSetCalibrationLevelDBu`, `PnamHasLite`, `PnamSetLite` and
`PnamGetMetadataJson`.

The C header is usable from C and C++ and is designed for hardware hosts.
The new setters report success/failure; metadata queries support a
length-first buffer protocol and never write a truncated JSON result.
`Examples/PnamRender.c` demonstrates the complete C workflow.

### 6. Build, dependencies and regression coverage

- Adds `BUILD_PNAM` and `BUILD_PNAM_TESTS` CMake options, building the PNAM
  C++ runtime, C API and test/example executables without requiring JUCE,
  CUDA or training libraries. **Python 3 is required at CMake configure time**
  to apply the idempotent pinned-core interpolation patches; Python is not
  required at runtime. PNAM requires `BUILD_NAMCORE=ON` and
  `NAM_ENABLE_A2_FAST=ON`. The C++ runtime requires **C++20**.
- Pins a parametric NAM Core submodule rather than using upstream NeuralAudio's
  original NAM Core revision. The upstream dependencies and their licenses
  remain credited; always clone **recursively**.
- Adds checked-in synthetic Full/Lite and switch-coverage fixtures, C++ and C
  integration tests, plus CI for **Windows x64, Linux x64, macOS, and Linux
  ARM64**. CI verifies output calibration, audio against golden references,
  Full/Lite selection, switch combinations, metadata, and new/legacy Linear
  Volume layouts. These tests do **not** assert a device-specific real-time
  CPU benchmark.
- Includes portable PNAM-specific workflows and an optional output-gain
  preview packaging workflow. The main build workflow continues to exercise
  the original project; the PNAM workflow runs its own cross-platform suite.

### Build and integration quick start

```sh
git clone --recursive https://github.com/DLC86/NeuralAudio.git
cd NeuralAudio
cmake -S . -B build/pnam -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_RTNEURAL=OFF -DBUILD_INTERNAL_STATIC_WAVENET=OFF \
  -DBUILD_STATIC_INTERNAL_NAMA2=OFF -DBUILD_PNAM_TESTS=ON
cmake --build build/pnam --config Release --parallel 2
ctest --test-dir build/pnam -C Release --output-on-failure
```

This fork is a **runtime library**, not a VST3 plugin, standalone amp-sim
application, model trainer or complete hardware firmware. For plugin binaries,
see the separate [NAM Parametric Plugin](https://github.com/DLC86/NamParametricPlugin).
For detailed host integration, control/threading contracts, output modes,
performance scope and C API usage, consult [PNAM.md](PNAM.md).

## Contributors and acknowledgements

- **[@IllusionFpv](https://github.com/IllusionFpv)** — A2/HyperWaveNet GEMM-based
  weight-ramp smoothing optimization and Raspberry Pi 5 benchmarks
  ([PR #1](https://github.com/DLC86/NeuralAudio/pull/1)).
  The separate off-audio-thread conditioning proposal in that PR is not
  part of the current fork.

For upstream contributors, dependency acknowledgements and details, see
[CREDITS.md](CREDITS.md).

---

## Original NeuralAudio documentation

The following sections describe Mike Oliphant's original APIs and behavior,
which remain available in this fork. Parametric model behavior specific to
this fork is documented above and in PNAM.md.

NeuralAudio is a C++ library designed to make it easy to use neural network machine learning models (ie: guitar amplifier captures/profiles) in real-time audio applications.

Priorities are a simple, but powerful API, a clean, maintainable codebase, and highly optimized performance across platforms.

# License

This repository is licensed under the [MIT license](https://github.com/mikeoliphant/NeuralAudio/blob/main/LICENSE). It is a liberal license, but please make sure that you comply with the terms - as well as the terms of [this project's dependencies](https://github.com/mikeoliphant/NeuralAudio/blob/main/CREDITS.md). I would also appreciate it if you would let me know if you are using this library.

# Supported Models and Underlying Libraries

NeuralAudio currently supports the following model types:

- [Neural Amp Modeler](https://github.com/sdatkinson/neural-amp-modeler) (NAM) WaveNet and LSTM models, A1 and A2 support
- [RTNeural](https://github.com/jatinchowdhury18/RTNeural) keras models (LSTM, GRU)

For WaveNet, the internal implementation supports optimized static implementations of the official NAM A1 and A2 network architectures:  A1 "Standard", "Lite", "Feather", "Nano" and A2 "Lite" and "Full" (with LeakyReLU, or Tanh/Fasttanh for every layer).

For LSTM, the internal implementation supports optimized static models architectures for 1x8, 1x12, 1x16, 1x24, 2x8, 2x12, and 2x16 models.

NAM files with WaveNet and LSTM architectures not supported statically will fall back on a dynamic implementation.

For A2, the dynamic WaveNet supports any number of layer arrays, channels, kernel sizes, dilations and head sizes, with Tanh or LeakyReLU (0.01 slope) activations. A2 models that use other features (such as gating, FiLM, bottlenecks or other activations) use the NAM Core implementation, and consequently require building with NAM Core enabled.

NAM "Linear" models (a mono impulse response) are supported, using FFT convolution from [AudioDsp](https://github.com/mikeoliphant/AudioDsp), so long impulse responses are efficient. "Sequential" models (a chain of models, each processing the output of the previous one, such as an A2 model followed by an impulse response) are supported as long as each model in the chain is.

All keras models not supported internally will fall back to the RTNeural implementation.

# API overview

Models are loaded with a model loader:

```
NeuralModelLoader loader;

NeuralModel* model = loader.CreateFromFile("<path to model file>");
```

To process a model:

```
model->Process(pointerToFloatInputData, pointerToFloatOutputData, int numSamples);
```

## Setting maximum buffer size

Some models need to allocate memory based on the size of the audio buffers being used. You need to make sure that processing does not exceed the specified maximum buffer size.

The default maximum size is 128 samples. To change it, change the default size on the model loader:

```
loader.SetDefaultMaxAudioBufferSize(maxSize);
```

if you want to change the maximum buffer size of an already created model, do:

```
model->SetMaxAudioBufferSize(int maxSize);
```

***Note: this is not real-time safe, and should not be done on a real-time audio thread.***

## Input/Output calibration

Use ```model->GetRecommendedInputDBAdjustment()``` and ```model->GetRecommendedOutputDBAdjustment()``` to obtain the ideal input and output volume level adjustments in dB.

To set a known audio input level (ie: from an audio interface), use ```loader.SetAudioInputLevelDBu(float audioDBu)```. This is set at 12DBu by default.

## Model load behavior

By default, models are loaded using the internal NeuralAudio implementation (if possible). If you would like to force the use of the NAM Core or RTNeural implementations, you can use:

```
loader.SetWaveNetLoadMode(loadMode);
```

and

```
loader.SetLSTMLoadMode(loadMode);
```

where "loadMode" is one of:

```
NeuralAudio::EModelLoadMode::Internal
NeuralAudio::EModelLoadMode::NAMCore
NeuralAudio::EModelLoadMode::RTNeural  (only supported for LSTM)
```

You can check which implementation was actually used to load the model with ```model->GetLoadMode()```.

**NOTE:** Because of compile time and executable size considerations, only the internal, NAM Core and dynamic RTNeural implementations are built by default. If you want to use RTNeural for LSTM models, it is recommended that you add ```-DBUILD_STATIC_RTNEURAL=ON``` to your cmake commandline. This will create static model implementations for the same set of LSTM models as the internal implementation, and results in increased performance. Interal static LSTM model support is also off by default - to turn it on use ```-DBUILD_INTERNAL_STATIC_LSTM=ON```.

### Composite model load behavior

Some models (notably NAM A2 models) are comprised of multiple sub-models. By default, all sub-models will be fully loaded and initialized when the model is loaded.

If you wish to avoid the overhead of initializing unused models and only initialize the active model on load, you can do:

```
loader->SetCompositeModelLoadMode(ECompositeModelLoadMode::OnDemand);
```

Note that this means that switching to a different model for the first time via quality scaling will ***not be realtime safe***.

## Setting model quality scaling factor

Some models (notably, slimmable NAM A2 models) support quality scaling - trading off quality for performance.

Quality scaling is a floating point range from 0.0 (highest performance) to 1.0 (highest quality). For both static and parametric Full/Lite containers, the upper threshold is exclusive: below 0.5 selects Lite; 0.5 and above selects Full. Use 0.0 to explicitly select Lite. `GetQualityScaleFactor()` returns the requested factor for dual-size PNAM models.

To set the default quality scaling factor, set it on the loader:

```
loader.SetDefaultQualityScaleFactor(scaleFactor);
```

To check if a model supports quality scaling, do:

```
if (model->HasQualityScaling()) ...
```

To set the quality scaling factor for a loaded model, do:

```
model->SetQualityScaleFactor(scaleFactor);
```

***Note: This operation is not real-time safe if the quality scale factor results in switching to an uninitialized model.*** If you are using the default composite model loading behavior, setting the quality scale factor is always real-time safe. If you are using "OnDemand" composite model loading, you can check whether a quality scale change is real-time safe by doing:

```
if (!model->IsQualityChangeRealtimeSafe(newScaleFactor)
{
  (call SetQualityScaleFactor(), but ensure it is not done in a real-time context)
}
```

To get the current quality scaling factor for a model, do:

```
float scaleFactor = model->GetQualityScaleFactor();
```

## Model oversampling

WaveNet models are altered (via scaling the convolution dilation sizes) to produce the correct output when the external sample rate is an even multiple of the model sample rate.

By default, the external sample rate is set to 48kHz. To change it, do:

```
loader.SetExternalSampleRate(sampleRate);
```

Note that ***models are only altered on load***. If you change the external sample rate you will need to reload any existing models where you want the change to take effect.

## Getting model metadata

To retrieve arbitrary metadata fields from models that contain them, do:

```
std::string fieldName = "this_is_a_field_name";

std::string metadataValue = model->GetMetadata(fieldName);

if (!metadataValue.empty())
{
  // do something
}
```
Results are always returned a strings. Field names are case sensitive.

To get the model version string, do:

```
std::string version = model->GetModelVersion()
```

The string will be empty if no version information exists.

## Getting the model receptive field size

WaveNet models have a fixed receptive field size (ie: size of the input that the output depends on).

To get this value, do:

```
int receptiveFieldSamples = model->GetReceptiveFieldSize();
```

Note that this can return -1, which means that the receptive field size is unknown, or not fixed (ie: LSTM models technically have an infinite tail because of their internal feedback loop).

This method is only supported for "internal" and NAM Core models. For RTNeural it will always return -1.

# Building

First clone the repository:
```bash
git clone --recurse-submodules https://github.com/DLC86/NeuralAudio.git
cd NeuralAudio/build
```

Then compile the library using:

**Linux/MacOS**
```bash
cmake .. -DCMAKE_BUILD_TYPE="Release"
make -j4
```

**Windows**
```bash
cmake.exe -G "Visual Studio 17 2022" -A x64 ..
cmake --build . --config=release -j4
```

Note - you'll have to change the Visual Studio version if you are using a different one.

## Performance considerations

Optimization for this library is highly dependent on the details of the compiler you are using and the architecture of the system you intend to run on. In particular, getting the best performance relies on critical paths in the code being vectorized efficiently by the compiler for the target CPU.

The CMake setup for the library *does not* specify any optimization compiler flags - you are responsible for doing that yourself. Specifically, that means doing the highest possible compiler optimization (ie: "-O3")
and making sure that the compiler is targeting your CPU properly (ie: "-march=native" for GCC/Clang, "/arch:AVX2" for MSVC).

One more specific note - WaveNet convolutions are calculated for several frames at once, and the ```MULTIFRAME_8X8_CONVOLUTION``` option described in the next section sets how many. In general, "4" is best for systems with 128bit intrinsics (ie: Raspberry Pi 4)
and "8" for systems with 256bit intrinsics (ie: most x64 PCs) and the Raspberry Pi 5. The CMake config for this library does its best to default to the correct setting based on architecture and compiler, but the best way to know what works in your scenario is to test it.

The "ModelTest" application binaries provided in the [Releases section](https://github.com/mikeoliphant/NeuralAudio/releases) have been optimized for various specific platforms and can be used as a basis for comparison.

## CMake Options

```-DBUILD_INTERNAL_STATIC_WAVENET=ON|OFF```: Build internal static WaveNet model architectures (faster internal WaveNet, but slower compile, larger size).

```-DBUILD_INTERNAL_STATIC_LSTM=ON|OFF```: Build internal static LSTM model architectures (faster internal LSTM, but slower compile, larger size).

```-DBUILD_STATIC_INTERNAL_NAMA2=ON|OFF```: Build internal static A2 implementation.

```-DMULTIFRAME_8X8_CONVOLUTION=0|4|8```: Number of frames to calculate at once in WaveNet convolutions (16 channel layers use half as many). "0" is automatic: "8" if compiling for AVX, otherwise "4". The default depends on architecture and compiler.

```-DDEFAULT_QUALITY_SCALE="X.X"```: Default model quality scale factor (0.0 to 1.0). Be sure to use quotes around value. Defaults to "1.0".

```-DDEFAULT_INPUT_DBU="XX"```: Default dBu level for model input calibration. Be sure to use quotes around floating point values. Defaults to "12.0".

```-DWAVENET_FRAMES=XXX```: Sample buffer size for the internal WaveNet implementation. Defaults to **64**. If you know you are going to be using a fixed sample buffer smaller or larger than this, use that instead. Note that the model will still be able to process any buffer size - it is just optimized for this size.

```-DBUFFER_PADDING=XXX```: Amount of padding to convolution layer buffers. This allows ring buffer resets to be staggered across layers to improve performance. It also uses a significant amount of memory. It is set to **24** by default. It can be set all the way down to 0 to reduce memory usage.

```-DWAVENET_MATH=XXX```
```-DLSTM_MATH=XXX```: Which math approximations (tanh and sigmoid) to use for WaveNet and LSTM models. Options are:

  - ```FastMath``` (the default): Use the same approximations as NAM Core.
  - ```EigenMath```: Use Eigen's builtin tanh approximation. Somewhat slower, but more accurate.
  - ```StdMath```: Use standard math functions. No approximation used - much slower.

```-DBUILD_UTILS=ON|OFF```: Build performance/accuracy testing tools (located in the "Utils" folder).

```-DBUILD_NAMCORE=ON|OFF```: Support loading models using the NAM Core implementations.

```-DNAM_USE_INLINE_GEMM=ON|OFF```: Enable use of inline matrix multiplication in NAM Core.

```-DNAM_ENABLE_A2_FAST=ON|OFF```: Enable use of A2 fast path wavenet in NAM Core.

```-DNAM_A2_RING_MODE=0|1```: Ring-buffer strategy for A2 FAST. Defaults to "1"

  - ```0```: linear memmove-rewind (variable worst-case latency, sporadic spikes)
  - ```1```(the default): pow2 + tail mirror (constant per-block work, branchless reads)

```-DBUILD_STATIC_RTNEURAL=ON|OFF```: Build static RTNeural model architectures (slower compile, larger size - only use if you plan on forcing RTNeural model loading).

# Software/Hardware Using NeuralAudio

The following applications and devices are using the NeuralAudio library for model processing:

- [neural-amp-modeler-lv2](https://github.com/mikeoliphant/neural-amp-modeler-lv2): LV2 plugin for using neural network machine learning amp models.
- [stompbox](https://github.com/mikeoliphant/stompbox): Guitar amplification and effects pedalboard simulation.
- [nam-cpu-trainer](https://github.com/mikeoliphant/nam-cpu-trainer): Neural Amp Modeler trainer designed for high performance on CPUs.
- [NeuralRack](https://github.com/brummer10/NeuralRack): Neural Model and Impulse Response File loader for Linux/Windows.
- [Darkglass Anagram](https://www.darkglass.com/creation/anagram): Bass guitar effects unit.
- [neural_tilde](https://github.com/apresta/neural_tilde): Max/MSP external for running neural amplifier captures.
- [Pi Pedal](https://github.com/rerdavies/pipedal): Guitar Effect Pedal for Raspberry Pi.
- [Casette](https://github.com/pawelKapl/Casette): Raspberry Pie guitar processor.
