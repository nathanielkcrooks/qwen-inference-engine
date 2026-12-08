// Define forward pass for cpu model

#pragma once

#include <string>
#include <cstddef>
#include <vector>

#include "weights.hpp"

struct KVCache {
    std::vector<float> k;   // [num_layers * max_seq * kv_dim]
    std::vector<float> v;   // [num_layers * max_seq * kv_dim]
};

struct RunState {
    std::vector<float> x;        // [1024]
    std::vector<float> h;        // [1024]
    std::vector<float> q;        // [2048]
    std::vector<float> k, v;     // [1024]
    std::vector<float> att_out;  // [2048]
    std::vector<float> scores;   // [max_seq]
    std::vector<float> gate, up; // [3072]
    std::vector<float> down;     // [1024]
    std::vector<float> att_proj; // [1024]
    std::vector<float> logits;   // [151936]
};

class Model {
    public:
        Model(const std::string& model_dir, size_t max_seq);
        const float* forward(int token, size_t pos);
    private:
        size_t max_seq_;
        Qwen3Config cfg_;
        ModelWeights w_;
        KVCache cache_;
        RunState s_;
        void attention(size_t layer, size_t pos);
        void mlp(size_t layer);
        float* k_at(size_t layer, size_t pos);
        float* v_at(size_t layer, size_t pos);
};
