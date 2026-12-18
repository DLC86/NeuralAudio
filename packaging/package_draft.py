#!/usr/bin/env python3
"""Stage a native/cross-built draft archive without silently omitting binaries."""
import argparse
import pathlib
import shutil
import zipfile

p = argparse.ArgumentParser()
p.add_argument("build")
p.add_argument("platform")
args = p.parse_args()
root = pathlib.Path(__file__).resolve().parents[1]
build = (root / args.build).resolve()
out = root / "dist"
stage = out / ("NeuralAudio-0.2.0-" + args.platform)
bin_dir = stage / "bin"
bin_dir.mkdir(parents=True, exist_ok=True)
windows = args.platform.startswith("windows")
mac = args.platform.startswith("macos")
exe = ".exe" if windows else ""
library = "NeuralAudioCAPI.dll" if windows else (
    "libNeuralAudioCAPI.dylib" if mac else "libNeuralAudioCAPI.so"
)
def one(name, directory=build):
    candidates = [x for x in directory.rglob(name) if x.is_file()]
    if len(candidates) != 1:
        raise RuntimeError(f"Expected exactly one {name} under {directory}: {candidates}")
    return candidates[0]
for name in ("ModelTest" + exe, "pnam_render" + exe):
    shutil.copy2(one(name), bin_dir / name)
# The Windows render target also stages a copy of the DLL beside its exe.
# Package the actual C API target, rather than treating that copy as ambiguous.
capi = build / "NeuralAudioCAPI"
shutil.copy2(one(library, capi), bin_dir / library)
if windows:
    shutil.copy2(one("NeuralAudioCAPI.lib", capi), bin_dir / "NeuralAudioCAPI.lib")
include = stage / "include" / "NeuralAudioCAPI"
include.mkdir(parents=True, exist_ok=True)
shutil.copy2(root / "NeuralAudioCAPI/NeuralAudioCApi.h", include)
for name in ("README.md", "CREDITS.md", "LICENSE", "PNAM.md", "THIRD-PARTY-NOTICES.txt"):
    shutil.copy2(root / name, stage)
shutil.copytree(root / "THIRD_PARTY", stage / "THIRD_PARTY", dirs_exist_ok=True)
shutil.copytree(root / "Utils/Models", stage / "Models", dirs_exist_ok=True)
shutil.copy2(root / "docs/release-0.2.0.md", stage / "RELEASE.md")
if windows:
    path = shutil.make_archive(str(stage), "zip", out, stage.name)
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
else:
    path = shutil.make_archive(str(stage), "gztar", out, stage.name)
print(path)
