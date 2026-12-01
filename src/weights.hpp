// Define Qwen3 config and weights from safetensors converted to float32

#pragma once
#include <string>
#include <vector>

#include "bf16.hpp"
#include "safetensors.hpp"

struct Qwen3Config {
    int vocab_size = 0;          // 151936
    int hidden_size = 0;         // 1024
    int intermediate_size = 0;   // 3072
    int num_layers = 0;          // 28
    int num_heads = 0;           // 16
    int num_kv_heads = 0;        // 8
    int head_dim = 0;            // 128
    float rms_norm_eps = 0.0;    // 1e-6
    float rope_theta = 0.0;      // 1e6
};

// One transformer block, matrices are [out_features, in_features].
struct LayerWeights {
    std::vector<float> input_layernorm;           // [1024]
    std::vector<float> q_proj;                    // [2048, 1024]  (16 heads * 128)
    std::vector<float> k_proj;                    // [1024, 1024]  (8 kv heads * 128)
    std::vector<float> v_proj;                    // [1024, 1024]
    std::vector<float> o_proj;                    // [1024, 2048]
    std::vector<float> q_norm;                    // [128]  per-head RMSNorm
    std::vector<float> k_norm;                    // [128]
    std::vector<float> post_attention_layernorm;  // [1024]
    std::vector<float> gate_proj;                 // [3072, 1024]
    std::vector<float> up_proj;                   // [3072, 1024]
    std::vector<float> down_proj;                 // [1024, 3072]
};

struct ModelWeights {
    std::vector<float> embed_tokens;  // [151936, 1024]
    std::vector<LayerWeights> layers; // num_layers of them
    std::vector<float> norm;          // [1024]
    std::vector<float> lm_head;       // [151936, 1024]
};

Qwen3Config load_config(const std::string& path);

std::vector<float> load_f32(const SafetensorsLoader& loader, 
    const std::string& name);

ModelWeights load_weights(const SafetensorsLoader& loader, const Qwen3Config& cfg);
