#ifndef DENOISE_CUDA_UTILS_H
#define DENOISE_CUDA_UTILS_H

#include "cuda_runtime.h"
#include "denoise_types.h"

dim3 setBlockSize(int3 size);
dim3 setGridSize(int3 size, dim3 block);

float* copy3DdataToGPU(float* source, int3 size, int device);
bool pull3DdataFromGPU(float* destination, int3 size, float* source, int device);

cudaArray* loadTexture(cudaTextureObject_t& texture, float* source, int3 size,
                      bool useExtrapolation, bool useLinearInterpolation,
                      bool swapFirstAndLastDimensions = false);

cudaError_t setToConstant(float* destination, float value, int3 size, int device = 0);
cudaError_t equal(float* destination, const float* source, int3 size, int device = 0);
cudaError_t sub(float* destination, const float* source, int3 size, int device = 0);
cudaError_t scale(float* destination, float value, int3 size, int device = 0);
cudaError_t scalarAdd(float* destination, float value, const float* source,
                      int3 size, int device = 0);
float sum(const float* source, int3 size, int device = 0);
float innerProduct(const float* lhs, const float* rhs, int3 size, int device = 0);

#endif
