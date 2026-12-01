// Define operators for cpu forward pass

#pragma once
#include <cstddef>

void matvec(float* out, const float* W, const float* x, size_t rows, size_t cols);

void rmsnorm(float* out, const float* x, const float* weight, size_t n, float eps);

void rope(float* vec, size_t pos, size_t head_dim, float theta);

void softmax(float* x, size_t n);

void swiglu(float* gate, const float* up, size_t n);
