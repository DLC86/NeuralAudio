# NeuralAudio PNAM 0.2.0 — draft preview

- Align with upstream NeuralAudio 0.2.0 (commit 5ccca52): expose the
  compiled library version through C++, the C API and the C# binding;
  scope the RTNeural CMake compatibility workaround to that dependency.
- Merge all 17 earlier upstream NeuralAudio commits through 986820d (December 17,
  2026), including the shared tiled SIMD WaveNet convolution engine, optimized
  dynamic A2 configurations, and static A2 Full/Lite Tanh/Fasttanh support.
- Native Linear (AudioDsp zero-latency partitioned FFT convolution) and
  Sequential NAM models; keep a single optional default-on DC blocker at the
  output of the enclosing model.
- Independent pinned Eigen 5.0 and JSON 3.12.0 dependencies; Clang LeakyReLU
  vectorization fix.
- Keep the custom shared NAM Core at e1378ef45458aba1f1df73357fee8df2be9e198f,
  preserving PNAM controls, smoothing, Linear Volume, calibration and planar
  SIMD kernels. No upstream NAM Core submodule replacement.

The draft builds both engines, retaining the shared Core as the default for
standard static A2 pending target-hardware benchmarks. Explicitly select
SetWaveNetLoadMode(EModelLoadMode::Internal) to use the new static engine, or
EModelLoadMode::NAMCore to select the shared Core. Set DEFAULT_STANDARD_A2_NAMCORE=OFF
at configure time for upstream-style automatic internal preference.
For shared-Core comparisons set NAM_DISABLE_A2_PLANAR=1 before model creation;
NAM_A2_PLANAR_ISA=neon, a72 or a76 selects AArch64 kernels for diagnostics.
ModelTest compares internal vs Core on supported static models. Parametric
models continue to use the custom Core, not the upstream static engine.
No performance advantage on physical Raspberry Pi hardware is claimed until
measured with the same model, block size and hardware.

The draft targets Windows x64, macOS ARM64/x64, Linux x64 and ARM64, plus
Raspberry Pi 4 and 5 AArch64 cross builds. Native jobs run regression tests;
cross-compilation does not establish on-device speed or latency. Packages
contain the C API library/header, ModelTest, PNAM render example and licenses.
Linux and macOS may need LD_LIBRARY_PATH or DYLD_LIBRARY_PATH respectively,
pointing to the extracted bin directory.
