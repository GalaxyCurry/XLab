#include "cpu_utils.h"

#include <cstddef>

namespace
{
std::size_t countElements(int n1, int n2, int n3)
{
    if (n1 <= 0 || n2 <= 0 || n3 <= 0)
        return 0;
    return static_cast<std::size_t>(n1) *
        static_cast<std::size_t>(n2) *
        static_cast<std::size_t>(n3);
}
}

float innerProduct_cpu(float* lhs, float* rhs, int n1, int n2, int n3)
{
    const std::size_t count = countElements(n1, n2, n3);
    if (lhs == nullptr || rhs == nullptr || count == 0)
        return 0.0f;
    float result = 0.0f;
    for (std::size_t i = 0; i < count; ++i)
        result += lhs[i] * rhs[i];
    return result;
}

bool equal_cpu(float* destination, float* source, int n1, int n2, int n3)
{
    const std::size_t count = countElements(n1, n2, n3);
    if (destination == nullptr || source == nullptr || count == 0)
        return false;
    for (std::size_t i = 0; i < count; ++i)
        destination[i] = source[i];
    return true;
}

bool scale_cpu(float* data, float value, int n1, int n2, int n3)
{
    const std::size_t count = countElements(n1, n2, n3);
    if (data == nullptr || count == 0)
        return false;
    for (std::size_t i = 0; i < count; ++i)
        data[i] *= value;
    return true;
}

bool sub_cpu(float* data, float* source, int n1, int n2, int n3)
{
    const std::size_t count = countElements(n1, n2, n3);
    if (data == nullptr || source == nullptr || count == 0)
        return false;
    for (std::size_t i = 0; i < count; ++i)
        data[i] -= source[i];
    return true;
}

bool scalarAdd_cpu(float* data, float value, float* source, int n1, int n2, int n3)
{
    const std::size_t count = countElements(n1, n2, n3);
    if (data == nullptr || source == nullptr || count == 0)
        return false;
    for (std::size_t i = 0; i < count; ++i)
        data[i] += value * source[i];
    return true;
}
