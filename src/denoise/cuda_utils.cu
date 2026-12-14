#include "cuda_utils.h"

#include <cstdio>

#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>

namespace
{
constexpr int blockSize = 256;

std::size_t elementCount(int3 size)
{
    return static_cast<std::size_t>(size.x) *
        static_cast<std::size_t>(size.y) *
        static_cast<std::size_t>(size.z);
}

__global__ void setConstantKernel(float* output, float value, std::size_t count)
{
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
        output[index] = value;
}

__global__ void equalKernel(float* output, const float* input, std::size_t count)
{
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
        output[index] = input[index];
}

__global__ void subKernel(float* output, const float* input, std::size_t count)
{
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
        output[index] -= input[index];
}

__global__ void scaleKernel(float* output, float value, std::size_t count)
{
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
        output[index] *= value;
}

__global__ void scalarAddKernel(
    float* output, float value, const float* input, std::size_t count)
{
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
        output[index] += value * input[index];
}

struct Multiply
{
    const float* lhs;
    const float* rhs;

    __host__ __device__ float operator()(std::size_t index) const
    {
        return lhs[index] * rhs[index];
    }
};
}

dim3 setBlockSize(int3)
{
    return dim3(8, 8, 4);
}

dim3 setGridSize(int3 size, dim3 block)
{
    return dim3(
        (size.x + block.x - 1) / block.x,
        (size.y + block.y - 1) / block.y,
        (size.z + block.z - 1) / block.z);
}

float* copy3DdataToGPU(float* source, int3 size, int device)
{
    if (source == nullptr || size.x <= 0 || size.y <= 0 || size.z <= 0 ||
        cudaSetDevice(device) != cudaSuccess)
        return nullptr;

    float* destination = nullptr;
    const std::size_t bytes = elementCount(size) * sizeof(float);
    if (cudaMalloc(reinterpret_cast<void**>(&destination), bytes) != cudaSuccess)
        return nullptr;
    if (cudaMemcpy(destination, source, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
    {
        cudaFree(destination);
        return nullptr;
    }
    return destination;
}

bool pull3DdataFromGPU(float* destination, int3 size, float* source, int device)
{
    if (destination == nullptr || source == nullptr ||
        size.x <= 0 || size.y <= 0 || size.z <= 0 ||
        cudaSetDevice(device) != cudaSuccess)
        return false;
    return cudaMemcpy(destination, source, elementCount(size) * sizeof(float),
                      cudaMemcpyDeviceToHost) == cudaSuccess;
}

cudaArray* loadTexture(cudaTextureObject_t& texture, float* source, int3 size,
                       bool useExtrapolation, bool useLinearInterpolation,
                       bool swapFirstAndLastDimensions)
{
    if (source == nullptr || size.x <= 0 || size.y <= 0 || size.z <= 0)
        return nullptr;
    if (swapFirstAndLastDimensions)
    {
        const int dimension = size.x;
        size.x = size.z;
        size.z = dimension;
    }

    cudaArray* array = nullptr;
    const cudaChannelFormatDesc channel = cudaCreateChannelDesc<float>();
    cudaError_t status = cudaMalloc3DArray(
        &array, &channel, make_cudaExtent(size.z, size.y, size.x));
    if (status != cudaSuccess)
        return nullptr;

    cudaResourceDesc resource = {};
    resource.resType = cudaResourceTypeArray;
    resource.res.array.array = array;

    cudaTextureDesc descriptor = {};
    descriptor.normalizedCoords = false;
    descriptor.readMode = cudaReadModeElementType;
    descriptor.filterMode = useLinearInterpolation ? cudaFilterModeLinear : cudaFilterModePoint;
    const cudaTextureAddressMode addressMode =
        useExtrapolation ? cudaAddressModeClamp : cudaAddressModeBorder;
    descriptor.addressMode[0] = addressMode;
    descriptor.addressMode[1] = addressMode;
    descriptor.addressMode[2] = addressMode;
    status = cudaCreateTextureObject(&texture, &resource, &descriptor, nullptr);
    if (status != cudaSuccess)
    {
        cudaFreeArray(array);
        return nullptr;
    }

    cudaMemcpy3DParms copy = {};
    copy.extent = make_cudaExtent(size.z, size.y, size.x);
    copy.kind = cudaMemcpyDeviceToDevice;
    copy.srcPtr = make_cudaPitchedPtr(source, size.z * sizeof(float), size.z, size.y);
    copy.dstArray = array;
    status = cudaMemcpy3D(&copy);
    if (status != cudaSuccess)
    {
        cudaDestroyTextureObject(texture);
        cudaFreeArray(array);
        return nullptr;
    }
    return array;
}

cudaError_t setToConstant(float* destination, float value, int3 size, int device)
{
    cudaError_t status = cudaSetDevice(device);
    const std::size_t count = elementCount(size);
    if (status != cudaSuccess || destination == nullptr || count == 0)
        return status == cudaSuccess ? cudaErrorInvalidValue : status;
    const int blocks = static_cast<int>((count + blockSize - 1) / blockSize);
    setConstantKernel<<<blocks, blockSize>>>(destination, value, count);
    return cudaGetLastError();
}

cudaError_t equal(float* destination, const float* source, int3 size, int device)
{
    cudaError_t status = cudaSetDevice(device);
    const std::size_t count = elementCount(size);
    if (status != cudaSuccess || destination == nullptr || source == nullptr || count == 0)
        return status == cudaSuccess ? cudaErrorInvalidValue : status;
    const int blocks = static_cast<int>((count + blockSize - 1) / blockSize);
    equalKernel<<<blocks, blockSize>>>(destination, source, count);
    return cudaGetLastError();
}

cudaError_t sub(float* destination, const float* source, int3 size, int device)
{
    cudaError_t status = cudaSetDevice(device);
    const std::size_t count = elementCount(size);
    if (status != cudaSuccess || destination == nullptr || source == nullptr || count == 0)
        return status == cudaSuccess ? cudaErrorInvalidValue : status;
    const int blocks = static_cast<int>((count + blockSize - 1) / blockSize);
    subKernel<<<blocks, blockSize>>>(destination, source, count);
    return cudaGetLastError();
}

cudaError_t scale(float* destination, float value, int3 size, int device)
{
    cudaError_t status = cudaSetDevice(device);
    const std::size_t count = elementCount(size);
    if (status != cudaSuccess || destination == nullptr || count == 0)
        return status == cudaSuccess ? cudaErrorInvalidValue : status;
    const int blocks = static_cast<int>((count + blockSize - 1) / blockSize);
    scaleKernel<<<blocks, blockSize>>>(destination, value, count);
    return cudaGetLastError();
}

cudaError_t scalarAdd(float* destination, float value, const float* source,
                      int3 size, int device)
{
    cudaError_t status = cudaSetDevice(device);
    const std::size_t count = elementCount(size);
    if (status != cudaSuccess || destination == nullptr || source == nullptr || count == 0)
        return status == cudaSuccess ? cudaErrorInvalidValue : status;
    const int blocks = static_cast<int>((count + blockSize - 1) / blockSize);
    scalarAddKernel<<<blocks, blockSize>>>(destination, value, source, count);
    return cudaGetLastError();
}

float sum(const float* source, int3 size, int device)
{
    if (source == nullptr || elementCount(size) == 0 ||
        cudaSetDevice(device) != cudaSuccess)
        return 0.0f;
    const thrust::device_ptr<const float> begin(source);
    return thrust::reduce(thrust::device, begin, begin + elementCount(size), 0.0f);
}

float innerProduct(const float* lhs, const float* rhs, int3 size, int device)
{
    if (lhs == nullptr || rhs == nullptr || elementCount(size) == 0 ||
        cudaSetDevice(device) != cudaSuccess)
        return 0.0f;
    const auto begin = thrust::make_counting_iterator<std::size_t>(0);
    const auto products = thrust::make_transform_iterator(begin, Multiply{lhs, rhs});
    return thrust::reduce(thrust::device, products,
                          products + elementCount(size), 0.0f);
}
