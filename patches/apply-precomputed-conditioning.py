#!/usr/bin/env python3
"""Optional: let a host run the A2 hypernetwork off the audio thread.

Applied only with -DPNAM_PRECOMPUTED_CONDITIONING=ON (off by default), after
apply-neuralaudio-fast-smoothing.py. Adds nam::IPrecomputedConditioning
(NAM/parametric_control.h) and implements it in FastHyperWaveNet (HyperA2 and FiLMA2):
ComputeConditioned() evaluates the hypernetwork, and for FiLMA2 folds its coefficients into
the base weights, on any thread with a hypernetwork instance of its own (the original keeps
scratch buffers); SetParamsConditioned() hands the result over, so process() only installs
it. ParametricModel::PrepareControlValues/CommitPrepared use it.

Everything added sits in #if defined(PNAM_PRECOMPUTED_CONDITIONING): a core patched by an
earlier configure with the option on still compiles as before once it is turned off.
Without the new calls nothing changes either: SetParams() still evaluates in process().
"""
from pathlib import Path
import sys

core = Path(sys.argv[1] if len(sys.argv) > 1 else "deps/NeuralAmpModelerCore") / "NAM"
marker = "class IPrecomputedConditioning"
if marker in (core / "parametric_control.h").read_text():
    print("Precomputed hypernetwork conditioning already installed")
    sys.exit(0)

GUARD = "#if defined(PNAM_PRECOMPUTED_CONDITIONING)"


def replace(path, before, after):
    p = core / path
    content = p.read_text()
    count = content.count(before)
    if count != 1:
        raise RuntimeError(f"{path}: expected one match for {before[:80]!r}, got {count}")
    p.write_text(content.replace(before, after))


replace("parametric_control.h",
        """  virtual const std::vector<ParamSpec>& GetParamSpecs() const = 0;
};
""",
        f"""  virtual const std::vector<ParamSpec>& GetParamSpecs() const = 0;
}};
{GUARD}

/// Optional, for models whose controls reach the audio through a hypernetwork: lets the host
/// run the hypernetwork on another thread (a control thread) and hand the result to the audio
/// thread, which then only installs it. Query via dynamic_cast<IPrecomputedConditioning*>.
///
/// Contract:
/// - ComputeConditioned() may run on any thread, concurrently with process()/SetParams() on the
///   audio thread: it uses a hypernetwork instance of its own. Calls to ComputeConditioned()
///   on one object must not overlap each other.
/// - SetParamsConditioned() follows SetParams()'s contract (serialized with process()) and is
///   allocation-free; `conditioned` must come from ComputeConditioned() with the same params.
class IPrecomputedConditioning
{{
public:
  virtual ~IPrecomputedConditioning() = default;

  /// Number of floats ComputeConditioned() writes.
  virtual size_t ConditionedSize() const = 0;

  /// Runs the hypernetwork for `params` into `out` (resized to ConditionedSize(); no
  /// allocation once it has that size). \\throws std::invalid_argument on invalid params.
  virtual void ComputeConditioned(std::span<const float> params, std::vector<float>& out) const = 0;

  /// SetParams(params) with the hypernetwork output already computed: the next process()
  /// installs it (ramping as SetParams would) without evaluating the hypernetwork.
  virtual void SetParamsConditioned(std::span<const float> params, std::span<const float> conditioned) = 0;
}};
#endif
""")

replace("wavenet/hyperwavenet.cpp",
        """class FastHyperWaveNet final : public nam::DSP, public nam::IParametricControl,
                               public nam::kernel_weight_smoothing::WeightSmoothingControl
{""",
        f"""class FastHyperWaveNet final : public nam::DSP, public nam::IParametricControl,
                               public nam::kernel_weight_smoothing::WeightSmoothingControl
{GUARD}
                             , public nam::IPrecomputedConditioning
#endif
{{""")

replace("wavenet/hyperwavenet.cpp",
        """  , _filmCoefficients(_filmBase)
  {""",
        f"""  , _filmCoefficients(_filmBase)
{GUARD}
  , _external_hypernet(_hypernet)
  , _external_film(_filmBase)
  , _precomputed(_base.size())
#endif
  {{""")

replace("wavenet/hyperwavenet.cpp",
        """    _hypernet.ValidateParams(values);
    if (!std::equal(values.begin(), values.end(), _params.begin()))
    {
      std::copy(values.begin(), values.end(), _params.begin());
      _dirty = true;
    }
  }""",
        f"""    _hypernet.ValidateParams(values);
    if (!std::equal(values.begin(), values.end(), _params.begin()))
    {{
      std::copy(values.begin(), values.end(), _params.begin());
{GUARD}
      _have_precomputed = false;
#endif
      _dirty = true;
    }}
  }}""")

replace("wavenet/hyperwavenet.cpp",
        """  std::span<const float> GetParams() const override
  {
    nam::DebugParamApiGuard guard(_debug_param_api_active);
    return _params;
  }
""",
        f"""  std::span<const float> GetParams() const override
  {{
    nam::DebugParamApiGuard guard(_debug_param_api_active);
    return _params;
  }}
{GUARD}
  size_t ConditionedSize() const override {{ return _base.size(); }}
  void ComputeConditioned(std::span<const float> values, std::vector<float>& out) const override
  {{
    // The same conditioning process() does, with this thread's own hypernetwork copy
    // (the hypernetwork keeps scratch buffers) and FiLM scratch.
    _external_hypernet.ValidateParams(values);
    if (_filmChannels) {{
      _external_hypernet.ApplyConditioning(_filmBase, values, _external_film);
      out.resize(_base.size());
      nam::wavenet::FoldFilmA2Weights(_base, _external_film, _filmChannels, out);
    }} else {{
      _external_hypernet.ApplyConditioning(_base, values, out);
    }}
  }}
  void SetParamsConditioned(std::span<const float> values, std::span<const float> conditioned) override
  {{
    nam::DebugParamApiGuard guard(_debug_param_api_active);
    if (values.size() != _params.size() || conditioned.size() != _precomputed.size())
      throw std::invalid_argument("FastHyperWaveNet: precomputed conditioning of the wrong size");
    if (std::equal(values.begin(), values.end(), _params.begin()))
      return;
    std::copy(values.begin(), values.end(), _params.begin());
    std::copy(conditioned.begin(), conditioned.end(), _precomputed.begin());
    _have_precomputed = true;
    _dirty = true;
  }}
#endif
""")

replace("wavenet/hyperwavenet.cpp",
        """      if (_filmChannels) {
        _hypernet.ApplyConditioning(_filmBase, _params, _filmCoefficients);
        nam::wavenet::FoldFilmA2Weights(_base,_filmCoefficients,_filmChannels,_conditioned);
      } else {
        _hypernet.ApplyConditioning(_base, _params, _conditioned);
      }
""",
        f"""{GUARD}
      if (_have_precomputed)
        std::copy(_precomputed.begin(), _precomputed.end(), _conditioned.begin());
      else
#endif
      if (_filmChannels) {{
        _hypernet.ApplyConditioning(_filmBase, _params, _filmCoefficients);
        nam::wavenet::FoldFilmA2Weights(_base,_filmCoefficients,_filmChannels,_conditioned);
      }} else {{
        _hypernet.ApplyConditioning(_base, _params, _conditioned);
      }}
{GUARD}
      _have_precomputed = false;
#endif
""")

replace("wavenet/hyperwavenet.cpp",
        """  std::vector<float> _filmBase,_filmCoefficients;
""",
        f"""  std::vector<float> _filmBase,_filmCoefficients;
{GUARD}
  nam::Hypernetwork _external_hypernet; // ComputeConditioned() only (another thread)
  mutable std::vector<float> _external_film; // its FiLM coefficients
  std::vector<float> _precomputed; // from SetParamsConditioned(), installed by process()
  bool _have_precomputed = false;
#endif
""")

print("Precomputed hypernetwork conditioning installed", core)
