#include "denoise_gpu.h"

#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>

#include "cuda_runtime.h"
#include "bilateral_filter.cuh"
#include "guided_filter.cuh"
#include "matching_pursuit.cuh"
#include "noise_filters.cuh"
#include "total_variation.cuh"

namespace
{
thread_local int activeGPU = -1;

bool validVolume(const float* data, int n1, int n2, int n3)
{
    return data != nullptr && n1 > 0 && n2 > 0 && n3 > 0 &&
        static_cast<std::size_t>(n1) <= std::numeric_limits<std::size_t>::max() /
            static_cast<std::size_t>(n2) / static_cast<std::size_t>(n3);
}

bool validDictionary(const float* data, int n0, int n1, int n2, int n3)
{
    if (data == nullptr || n0 <= 0 || n1 <= 0 || n2 <= 0 || n3 <= 0)
        return false;
    std::size_t count = static_cast<std::size_t>(n0);
    for (int dimension : {n1, n2, n3})
    {
        const std::size_t size = static_cast<std::size_t>(dimension);
        if (count > std::numeric_limits<std::size_t>::max() / size)
            return false;
        count *= size;
    }
    return true;
}

bool selectActiveGPU()
{
    return activeGPU >= 0 && cudaSetDevice(activeGPU) == cudaSuccess;
}
}

bool denoiseSetGPU(int whichGPU)
{
    int numberOfGPUs = 0;
    if (cudaGetDeviceCount(&numberOfGPUs) != cudaSuccess ||
        whichGPU < 0 || whichGPU >= numberOfGPUs ||
        cudaSetDevice(whichGPU) != cudaSuccess)
        return false;
    activeGPU = whichGPU;
    return true;
}

bool BlurFilter(float* f, int n1, int n2, int n3, float fwhm, bool dataOnCpu)
{
    if (!validVolume(f, n1, n2, n3) || !std::isfinite(fwhm) ||
        fwhm <= 0.0f || !selectActiveGPU())
        return false;
    return blurFilter(f, n1, n2, n3, fwhm, 3, 0, dataOnCpu, activeGPU);
}

bool MeanOrVarianceFilter(float* f, int n1, int n2, int n3,
                          int radius, int order, bool dataOnCpu)
{
    if (!validVolume(f, n1, n2, n3) || radius < 0 ||
        (order != 1 && order != 2) || !selectActiveGPU())
        return false;
    return momentFilter(f, n1, n2, n3, radius, order, dataOnCpu, activeGPU);
}

bool BilateralFilter(float* f, int n1, int n2, int n3,
                     float spatialFWHM, float intensityFWHM,
                     float scale, bool dataOnCpu)
{
    if (!validVolume(f, n1, n2, n3) || !std::isfinite(spatialFWHM) ||
        spatialFWHM <= 0.0f || !std::isfinite(intensityFWHM) ||
        intensityFWHM <= 0.0f || !std::isfinite(scale) || scale < 0.0f ||
        !selectActiveGPU())
        return false;
    return scaledBilateralFilter(
        f, n1, n2, n3, spatialFWHM, intensityFWHM, scale, dataOnCpu, activeGPU);
}

bool PriorBilateralFilter(float* f, int n1, int n2, int n3,
                          float spatialFWHM, float intensityFWHM,
                          float* prior, bool dataOnCpu)
{
    if (!validVolume(f, n1, n2, n3) || !validVolume(prior, n1, n2, n3) ||
        !std::isfinite(spatialFWHM) || spatialFWHM <= 0.0f ||
        !std::isfinite(intensityFWHM) || intensityFWHM <= 0.0f ||
        !selectActiveGPU())
        return false;
    return priorBilateralFilter(
        f, n1, n2, n3, spatialFWHM, intensityFWHM, prior, dataOnCpu, activeGPU);
}

bool GuidedFilter(float* f, int n1, int n2, int n3, int radius,
                  float epsilon, int numIter, bool dataOnCpu)
{
    if (!validVolume(f, n1, n2, n3) || radius <= 0 ||
        !std::isfinite(epsilon) || epsilon <= 0.0f || numIter < 1 ||
        !selectActiveGPU())
        return false;
    return guidedFilter(f, n1, n2, n3, radius, epsilon, numIter, dataOnCpu, activeGPU);
}

bool dictionaryDenoising(float* f, int n1, int n2, int n3,
                         float* dictionary, int numElements,
                         int d1, int d2, int d3, float epsilon,
                         int sparsityThreshold, bool dataOnCpu)
{
    if (!validVolume(f, n1, n2, n3) ||
        !validDictionary(dictionary, numElements, d1, d2, d3) ||
        !std::isfinite(epsilon) || epsilon < 0.0f ||
        sparsityThreshold < 1 || sparsityThreshold > numElements ||
        !selectActiveGPU())
        return false;
    return matchingPursuit(f, n1, n2, n3, dictionary, numElements,
        d1, d2, d3, epsilon, sparsityThreshold, dataOnCpu, activeGPU);
}

bool TV_denoise(float* f, int n1, int n2, int n3,
                float delta, float beta, float p, int numIter,
                bool doMean, bool dataOnCpu)
{
    if (!validVolume(f, n1, n2, n3) || !std::isfinite(delta) || delta <= 0.0f ||
        !std::isfinite(beta) || beta < 0.0f || !std::isfinite(p) || p <= 0.0f ||
        numIter < 0 || !selectActiveGPU())
        return false;
    return TVdenoise(f, n1, n2, n3, delta, beta, p, numIter,
                     dataOnCpu, activeGPU, 26, doMean);
}
