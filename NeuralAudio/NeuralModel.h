#pragma once

#include <filesystem>
#include <istream>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cctype>
#include <stdexcept>
#include <string>
#include <vector>
#include "json.hpp"

#ifndef DEFAULT_QUALITY_SCALE
#define DEFAULT_QUALITY_SCALE 1.0
#endif

#ifndef DEFAULT_INPUT_DBU
#define DEFAULT_INPUT_DBU 12
#endif

namespace NeuralAudio
{
	// The NeuralAudio version the library was built as ("major.minor.patch")
	const char* GetVersion();

	enum class OutputMode { Raw, Calibrated, Normalized, Auto };

	enum EModelLoadMode
	{
		Internal,
		RTNeural,
		NAMCore
	};

	enum ECompositeModelLoadMode
	{
		LoadAll,
		OnDemand
	};

	class NeuralModel
	{
	public:
		virtual ~NeuralModel()
		{
		}

		virtual EModelLoadMode GetLoadMode()
		{
			return EModelLoadMode::Internal;
		}

		virtual bool HasQualityScaling()
		{
			return false;
		}

		virtual float GetQualityScaleFactor()
		{
			return 1.0f;
		}

		virtual bool IsQualityChangeRealtimeSafe(float newScaleFactor)
		{
			(void)newScaleFactor;

			return true;
		}

		virtual void SetQualityScaleFactor(float scaleFactor)
		{
			(void)scaleFactor;
		}

		virtual bool IsStatic()
		{
			return false;
		}

		virtual void SetMaxAudioBufferSize(const int maxSize)
		{
			(void)maxSize;
		}

		virtual void SetAudioInputLevelDBu(float audioDBu)
		{
			audioInputLevelDBu = audioDBu;
		}

		virtual float GetAudioInputLevelDBu()
		{
			return audioInputLevelDBu;
		}

		virtual float GetRecommendedInputDBAdjustment()
		{
			return audioInputLevelDBu - modelInputLevelDBu;
		}

		virtual void SetOutputMode(OutputMode mode)
		{
			if (mode != OutputMode::Raw && mode != OutputMode::Calibrated &&
			    mode != OutputMode::Normalized && mode != OutputMode::Auto)
				throw std::invalid_argument("Invalid output mode");
			outputMode = mode;
		}

		virtual OutputMode GetOutputMode() const { return outputMode; }

		virtual OutputMode GetEffectiveOutputMode() const
		{
			auto effective = outputMode;
			if (effective == OutputMode::Auto) {
				if (kerasModel)
					effective = OutputMode::Normalized; // preserve Keras out_gain
				else {
					std::string gear;
					auto it = std::find_if(metadata.begin(), metadata.end(),
						[](const auto& item) { return item.first == "gear_type"; });
					if (it != metadata.end()) {
						gear = it->second;
						if (gear.size() >= 2 && gear.front() == '"' && gear.back() == '"')
							gear = gear.substr(1, gear.size() - 2);
						std::transform(gear.begin(), gear.end(), gear.begin(),
							[](unsigned char c) { return static_cast<char>(std::tolower(c)); });
					}
					effective = (gear == "amp" || gear == "pedal_amp" ||
					             gear == "amp_cab" || gear == "amp_pedal_cab")
						? OutputMode::Normalized : OutputMode::Calibrated;
				}
			}
			if ((effective == OutputMode::Normalized && !hasLoudness) ||
			    (effective == OutputMode::Calibrated && !hasOutputCalibration))
				return OutputMode::Raw;
			return effective;
		}

		// The host applies this trim for all model architectures after Process().
		virtual float GetRecommendedOutputDBAdjustment()
		{
			switch (GetEffectiveOutputMode()) {
				case OutputMode::Calibrated: return modelOutputLevelDBu - outputCalibrationReferenceDBu;
				case OutputMode::Normalized: return -18.0f - modelLoudnessDB;
				default: return 0;
			}
		}

		virtual float GetSampleRate()
		{
			return sampleRate;
		}

		virtual int GetReceptiveFieldSize()
		{
			return -1;	// No fixed receptive field size (ie: for LSTM)
		}

		virtual std::string GetModelVersion()
		{
			return modelVersion;
		}

		virtual std::string GetMetadata(const std::string& fieldName)
		{
			auto it = std::find_if(metadata.begin(), metadata.end(), [&](const auto& pair)
			{
				return pair.first == fieldName;
			});

			if (it != metadata.end())
			{
				return it->second;
			}

			return "";
		}

		virtual void Process(const float* input, float* output, size_t numSamples)
		{
			(void)input;
			(void)output;
			(void)numSamples;
		}

		// Disable for callers that require the unfiltered model response.
		void SetDCBlockerEnabled(bool enabled)
		{
			dcBlockerEnabled.store(enabled, std::memory_order_relaxed);
		}

		bool GetDCBlockerEnabled() const
		{
			return dcBlockerEnabled.load(std::memory_order_relaxed);
		}

		virtual void Prewarm()
		{
		}

	protected:
		void ApplyDCBlocker(float* output, size_t count)
		{
			if (!GetDCBlockerEnabled())
			{
				dcPreviousInput = dcPreviousOutput = 0.0;
				return;
			}

			const float modelRate = GetSampleRate();
			const float rate = std::isfinite(modelRate) && modelRate > 0.0f ? modelRate : 48000.0f;
			if (rate != dcSampleRate)
			{
				constexpr double twoPi = 6.283185307179586;
				constexpr double cutoffHz = 5.0;
				dcSampleRate = rate;
				dcPole = std::exp(-twoPi * cutoffHz / rate);
				dcPreviousInput = dcPreviousOutput = 0.0;
			}

			const double gain = (1.0 + dcPole) * 0.5;
			for (size_t i = 0; i < count; ++i)
			{
				const double input = output[i];
				if (!std::isfinite(input))
				{
					dcPreviousInput = dcPreviousOutput = 0.0;
					continue;
				}
				dcPreviousOutput = gain * (input - dcPreviousInput) + dcPole * dcPreviousOutput;
				dcPreviousInput = input;
				output[i] = static_cast<float>(dcPreviousOutput);
			}
			if (std::abs(dcPreviousOutput) < 1e-30)
				dcPreviousOutput = 0.0;
		}

		float audioInputLevelDBu = (float)DEFAULT_INPUT_DBU;
		// Snapshotted on load: changing input drive never retunes output.
		float outputCalibrationReferenceDBu = (float)DEFAULT_INPUT_DBU;
		float modelInputLevelDBu = 12;
		float modelOutputLevelDBu = 12;
		float modelLoudnessDB = -18;
		OutputMode outputMode = OutputMode::Auto;
		bool hasLoudness = false, hasOutputCalibration = false, kerasModel = false;
		float sampleRate = 48000;
		std::string modelVersion = "";
		std::vector<std::pair<std::string, std::string>> metadata;

	private:
		std::atomic<bool> dcBlockerEnabled{true};
		float dcSampleRate = 0.0f;
		double dcPole = 0.0;
		double dcPreviousInput = 0.0;
		double dcPreviousOutput = 0.0;
	};

	class NeuralModelLoader
	{
		public:
			NeuralModel* CreateFromFile(const std::filesystem::path& modelPath, bool doPrewarm = true);
			NeuralModel* CreateFromStream(std::basic_istream<char>& stream, const std::filesystem::path& extension, bool doPrewarm = true);
			NeuralModel* CreateFromJson(nlohmann::json& modelJson, const std::filesystem::path& extension, bool doPrewarm = true);

			bool SetLSTMLoadMode(EModelLoadMode val)
			{
				if (!SupportsLSTMLoadMode(val))
					return false;

				lstmLoadMode = val;

				return true;
			}

			bool SetWaveNetLoadMode(EModelLoadMode val)
			{
				if (!SupportsWaveNetLoadMode(val))
					return false;

				wavenetLoadMode = val;
				wavenetLoadModeExplicit = true;

				return true;
			}

			ECompositeModelLoadMode GetCompositeModelLoadMode()
			{
				return compositeLoadMode;
			}

			void SetCompositeModelLoadMode(ECompositeModelLoadMode loadMode)
			{
				compositeLoadMode = loadMode;
			}

			bool SupportsWaveNetLoadMode(EModelLoadMode mode);
			bool SupportsLSTMLoadMode(EModelLoadMode mode);

			void SetAudioInputLevelDBu(float audioDBu)
			{
				audioInputLevelDBu = audioDBu;
			}

			float GetAudioInputLevelDBu()
			{
				return audioInputLevelDBu;
			}

			void SetDefaultMaxAudioBufferSize(int maxSize)
			{
				defaultMaxAudioBufferSize = maxSize;
			}

			int GetDefaultMaxAudioBufferSize()
			{
				return defaultMaxAudioBufferSize;
			}

			void SetDefaultQualityScaleFactor(float scaleFactor)
			{
				defaultQualityScaleFactor = scaleFactor;
			}

			float GetDefaultQualityScaleFactor()
			{
				return defaultQualityScaleFactor;
			}

			void SetExternalSampleRate(int sampleRate)
			{
				this->externalSampleRate = sampleRate;
			}

		protected:
			EModelLoadMode lstmLoadMode = EModelLoadMode::Internal;
			EModelLoadMode wavenetLoadMode = EModelLoadMode::Internal;
			bool wavenetLoadModeExplicit = false;
			ECompositeModelLoadMode compositeLoadMode = ECompositeModelLoadMode::LoadAll;
			float audioInputLevelDBu = (float)DEFAULT_INPUT_DBU;
			int defaultMaxAudioBufferSize = 128;
			float defaultQualityScaleFactor = (float)DEFAULT_QUALITY_SCALE;
			int externalSampleRate = 48000;
	};

}