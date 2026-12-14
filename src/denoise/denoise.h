#pragma once

#if defined(_WIN32)
#if defined(DENOISE_BUILD)
#define DENOISE_API __declspec(dllexport)
#else
#define DENOISE_API __declspec(dllimport)
#endif
#else
#define DENOISE_API __attribute__((visibility("default")))
#endif

#ifndef __cplusplus
#include <stdbool.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

DENOISE_API bool BlurFilter(float* f, int n1, int n2, int n3, float fwhm, bool dataOnCpu);
DENOISE_API bool MeanOrVarianceFilter(float* f, int n1, int n2, int n3,
                                      int radius, int order, bool dataOnCpu);
DENOISE_API bool BilateralFilter(float* f, int n1, int n2, int n3,
                                 float spatialFWHM, float intensityFWHM,
                                 float scale, bool dataOnCpu);
DENOISE_API bool PriorBilateralFilter(float* f, int n1, int n2, int n3,
                                      float spatialFWHM, float intensityFWHM,
                                      float* prior, bool dataOnCpu);
DENOISE_API bool GuidedFilter(float* f, int n1, int n2, int n3, int radius,
                              float epsilon, int numIter, bool dataOnCpu);
DENOISE_API bool dictionaryDenoising(float* f, int n1, int n2, int n3,
                                     float* dictionary, int numElements,
                                     int d1, int d2, int d3, float epsilon,
                                     int sparsityThreshold, bool dataOnCpu);
DENOISE_API bool TV_denoise(float* f, int n1, int n2, int n3, float delta,
                            float beta, float p, int numIter, bool doMean,
                            bool dataOnCpu);

#ifdef __cplusplus
}
#endif
