// Include formulas for operations and modify matrices accordingly

#include "ops.hpp"

#include <cstddef>
#include <cmath>

void matvec(float* out, const float* W, const float* x, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; ++r) {
        float sum = 0.0f;
        for (size_t c = 0; c < cols; ++c) sum += W[r * cols + c] * x[c];
        out[r] = sum;
    }
}

void rmsnorm(float* out, const float* x, const float* weight, size_t n, float eps) {
    float sum = 0.0f;
    
    for (size_t i = 0; i < n; ++i) {
        sum += x[i] * x[i];
    }
    float norm = 1 / std::sqrt(sum / n + eps);
    
    for (size_t i = 0; i < n; ++i) {
        out[i] = x[i] * norm * weight[i];
    }
}

void rope(float* vec, size_t pos, size_t head_dim, float theta) {
    const size_t half = head_dim / 2;
    for (size_t i = 0; i < half; ++i) {
        double freq = 1.0 / std::pow(static_cast<double>(theta), 2.0 * i / head_dim);
        double angle = pos * freq;
        float c = static_cast<float>(std::cos(angle));
        float s = static_cast<float>(std::sin(angle));

        float a = vec[i];
        float b = vec[i + half];
        vec[i] = a * c - b * s;
        vec[i + half] = a * s + b * c;
    }
}

void softmax(float* x, size_t n) {
    float max = x[0];
    for (size_t i = 1; i < n; ++i) {
        if (x[i] > max) max = x[i];
    }

    // Subtracting the max keeps exp() from overflowing; the result is unchanged.
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - max);
        sum += x[i];
    }

    for (size_t i = 0; i < n; ++i) {
        x[i] /= sum;
    }
}

void swiglu(float* gate, const float* up, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        gate[i] = gate[i] / (1 + std::exp(-gate[i])) * up[i];
    }
}
