#ifndef DENOISE_CPU_UTILS_H
#define DENOISE_CPU_UTILS_H

float innerProduct_cpu(float* lhs, float* rhs, int n1, int n2, int n3);
bool equal_cpu(float* destination, float* source, int n1, int n2, int n3);
bool scale_cpu(float* data, float value, int n1, int n2, int n3);
bool sub_cpu(float* data, float* source, int n1, int n2, int n3);
bool scalarAdd_cpu(float* data, float value, float* source, int n1, int n2, int n3);

#endif
