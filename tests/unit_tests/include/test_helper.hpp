#include "thread_pool.hpp"
#include "reference.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <string>
#include "print_types.hpp"
#include <gtest/gtest.h>
#include <iostream>
#include <cmath>
#include <vector>

#define ANSI_TXT_GRN "\033[0;32m"
#define ANSI_TXT_RED "\033[0;31m"
#define ANSI_TXT_MGT "\033[0;35m" //Magenta
#define ANSI_TXT_DFT "\033[0;0m" //Console default

#define GTEST_BOX      "[Parameters] "
#define GTEST_BOX_TIME "[Time      ] "
#define GTEST_BOX_FAST "[Faster    ] "
#define GTEST_BOX_SLOW "[Slower    ] "

#define COUT_GTEST ANSI_TXT_GRN << GTEST_BOX 
#define COUT_GTEST_TIME ANSI_TXT_GRN << GTEST_BOX_TIME
#define COUT_GTEST_FAST ANSI_TXT_GRN << GTEST_BOX_FAST 
#define COUT_GTEST_SLOW ANSI_TXT_GRN << GTEST_BOX_SLOW 

#define COUT_GTEST_MGT COUT_GTEST << ANSI_TXT_MGT
#define COUT_GTEST_MGT_TIME COUT_GTEST_TIME << ANSI_TXT_MGT
#define COUT_GTEST_GRN_FAST COUT_GTEST_FAST << ANSI_TXT_GRN
#define COUT_GTEST_RED_SLOW COUT_GTEST_SLOW << ANSI_TXT_RED

namespace test
{
	// float to int
	inline void Float2Int(qlm::Vector<qlm::MemType::UM>& in)
	{
		for (int i = 0; i < in.Length(); i++)
		{
			float element = static_cast<float>(static_cast<int>(in.Get(i)));
			in.Set(i, element);
		}
	}

	// print
	template<typename T>
	inline void PrintParameter(T parameter, const std::string& para_name)
	{
		std::cout << COUT_GTEST_MGT << para_name 
			                        << " = " 
			                        << parameter 
			                        << ANSI_TXT_DFT << std::endl;
	}

	inline void PrintTime(const qlm::Timer<qlm::usec>& cpu, const qlm::Timer<qlm::usec>& gpu)
	{
		std::cout << COUT_GTEST_MGT_TIME << "gpu time"
			                             << " = "
			                             << gpu.ElapsedString()
		                                 << ANSI_TXT_DFT << std::endl;

		std::cout << COUT_GTEST_MGT_TIME << "cpu time"
			                             << " = "
			                             << cpu.ElapsedString()
			                             << ANSI_TXT_DFT << std::endl;

		if (gpu.Elapsed() < cpu.Elapsed())
		{
			std::cout << COUT_GTEST_GRN_FAST << "faster by "
				                             << " = "
				                             << ((cpu.Elapsed() - gpu.Elapsed()) / gpu.Elapsed()) * 100
				                             << " %"
				                             << ANSI_TXT_DFT << std::endl;
		}
		else
		{
			std::cout << COUT_GTEST_RED_SLOW << "slower by "
				                             << " = "
				                             << ((gpu.Elapsed() - cpu.Elapsed()) / cpu.Elapsed()) * 100
				                             << " %"
				                             << ANSI_TXT_DFT << std::endl;
		}


	}

	// check random values distribution and ordering
	inline bool CheckRandom(const float* v, const std::size_t count,
	                        const float min_value, const float max_value, const double threshold)
	{
		constexpr int BINS = 10;
		if (v == nullptr || count < 3 || max_value <= min_value)
		{
			return false;
		}

		const double range = static_cast<double>(max_value) - static_cast<double>(min_value);
		std::array<double, BINS> bin_counts{};
		double mean = 0.0;

		for (std::size_t i = 0; i < count; i++)
		{
			const float x = v[i];
			if (!(x >= min_value && x <= max_value))
			{
				return false;
			}

			const int bin = static_cast<int>((static_cast<double>(x) - min_value) / range * BINS);
			bin_counts[std::min(bin, BINS - 1)]++;
			mean += static_cast<double>(x);
		}
		mean /= static_cast<double>(count);

		const double expected = static_cast<double>(count) / BINS;
		double spread_error = 0.0;
		for (const double c : bin_counts)
		{
			spread_error = std::max(spread_error, std::abs(c - expected) / expected);
		}

		double variance = 0.0;
		double covariance = 0.0;
		for (std::size_t i = 0; i < count; i++)
		{
			const double centered = static_cast<double>(v[i]) - mean;
			variance += centered * centered;
			if (i + 1 < count)
			{
				covariance += centered * (static_cast<double>(v[i + 1]) - mean);
			}
		}
		variance /= static_cast<double>(count);
		covariance /= static_cast<double>(count - 1);

		if (variance == 0.0)
		{
			return false;
		}

		const double correlation = std::abs(covariance / variance);
		return spread_error <= threshold && correlation <= threshold;
	}

	inline bool CheckRandom(const std::vector<float>& v,
	                        const float min_value, const float max_value, const double threshold)
	{
		return CheckRandom(v.data(), v.size(), min_value, max_value, threshold);
	}

	// compare
	inline bool TestCompare(const qlm::Matrix<qlm::MemType::UM>& mat1, const qlm::Matrix<qlm::MemType::UM>& mat2, const float threshold)
	{
		for (int r = 0; r < mat1.Rows(); r++)
		{
			for (int c = 0; c < mat1.Columns(); c++)
			{
				if (std::abs(mat1.Get(r, c) - mat2.Get(r, c)) > threshold)
				{
					return false;
				}
			}
		}

		return true;
	}

	inline bool TestCompare(const qlm::Vector<qlm::MemType::UM>& vec1, const qlm::Vector<qlm::MemType::UM>& vec2, const float threshold)
	{
		for (int i = 0; i < vec1.Length(); i++)
		{
			if (std::abs(vec1.Get(i) - vec2.Get(i)) > threshold)
			{
				return false;
			}
		}

		return true;
	}

	inline bool TestCompare(const float& src1, const float& src2, const float threshold)
	{
		if (std::abs(src1 - src2) > threshold)
		{
			return false;
		}

		return true;
	}

	inline bool TestCompare_SNR(const qlm::Vector<qlm::MemType::UM>& ref, const qlm::Vector<qlm::MemType::UM>& src, float snr_threshold_db)
	{
		double signal_energy = 0.0;
		double noise_energy = 0.0;

		for (int i = 0; i < ref.Length(); ++i)
		{
			float ref_val = ref.Get(i);
			float src_val = src.Get(i);

			signal_energy += ref_val * ref_val;

			float noise = ref_val - src_val;
			noise_energy += noise * noise;
		}

		// Avoid division by zero
		if (noise_energy == 0.0)
		{
			test::PrintParameter(std::numeric_limits<double>::infinity(), "SNR (dB)");
			return true; // Perfect match
		}

		double snr_db = 10.0 * std::log10(signal_energy / noise_energy);
		test::PrintParameter(snr_db, "SNR (dB)");

		return snr_db >= snr_threshold_db;
	}

	// SNR compare for scalars
	inline bool TestCompare_SNR(float ref, const qlm::Array<1, qlm::MemType::UM>& test, float snr_threshold_db)
	{
		double signal_energy = ref * ref;
		double noise_energy = (ref - test.Get(0)) * (ref - test.Get(0));

		if (noise_energy == 0.0)
		{
			test::PrintParameter(std::numeric_limits<double>::infinity(), "SNR (dB)");
			return true; // Perfect match
		}

		double snr_db = 10.0 * std::log10(signal_energy / noise_energy);
		test::PrintParameter(snr_db, "SNR (dB)");

		return snr_db >= snr_threshold_db;
	}

	// SNR compare for matrices
	inline bool TestCompare_SNR(const qlm::Matrix<qlm::MemType::UM>& ref, const qlm::Matrix<qlm::MemType::UM>& test, float snr_threshold_db)
	{
		double signal_energy = 0.0;
		double noise_energy = 0.0;

		for (int r = 0; r < ref.Rows(); ++r)
		{
			for (int c = 0; c < ref.Columns(); ++c)
			{
				const float ref_val = ref.Get(r, c);
				const float test_val = test.Get(r, c);

				signal_energy += static_cast<double>(ref_val) * static_cast<double>(ref_val);

				const double noise = static_cast<double>(ref_val) - static_cast<double>(test_val);
				noise_energy += noise * noise;
			}
		}

		// Avoid division by zero
		if (noise_energy == 0.0)
		{
			test::PrintParameter(std::numeric_limits<double>::infinity(), "SNR (dB)");
			return true; // Perfect match
		}

		double snr_db = 10.0 * std::log10(signal_energy / noise_energy);
		test::PrintParameter(snr_db, "SNR (dB)");

		return snr_db >= snr_threshold_db;
	}
}