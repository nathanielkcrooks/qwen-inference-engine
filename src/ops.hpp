// Define operators for cpu forward pass

#pragma once
#include <cstddef>

inline float matvec(float* out, const float* W, const float* x, size_t rows, size_t cols);

inline float rmsnorm(float* out, const float* x, const float* weight, size_t n, flaot eps);

inline float rope(float* vec, size_t pos, size_t head_dim, float theta);

inline float softmax(float* x, size_t n);

inline float swiglu(float* gate, const float* up, size_t n);
