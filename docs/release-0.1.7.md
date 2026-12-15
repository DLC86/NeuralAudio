# NeuralAudio PNAM 0.1.7 — draft preview

Experimental shared planar A2 backend for static and parametric Full/Lite
models, with AVX2/FMA, AVX, SSE2, AArch64 NEON and scalar fallback.
The existing sample-wise weight ramp, zero-delta skip, optional off-audio-thread
conditioning and linear-volume handling are retained.

Standard static A2 models use the shared NAM Core by default when its A2 fast
path is enabled. Set BUILD_STATIC_INTERNAL_NAMA2=ON to keep the separate
original NeuralAudio internal static path. Set NAM_DISABLE_A2_PLANAR=1 before
model creation for comparison with the previous shared-core path.

Draft packages target Windows x64, macOS ARM64/x64, Linux x64 and Linux ARM64,
including separate Raspberry Pi 4 and Pi 5 cross-compiled archives. The
archives contain NeuralAudio C API, its public header, ModelTest and PNAM render
example. Linux users may set LD_LIBRARY_PATH to the extracted bin directory
when running pnam_render. The macOS example may need DYLD_LIBRARY_PATH similarly.

Core: 19df4d0067407d2ab6664fab169b8db00a841122. Planar tiling and explicit accumulator unrolling adapted
from TONE3000 nam-a2-engine (MIT).

Unpublished experimental draft. Native CI checks ABI and audio parity; cross
compilation is not an on-device Raspberry Pi benchmark. No performance gain
is asserted until a same-model comparison is measured on real hardware.
