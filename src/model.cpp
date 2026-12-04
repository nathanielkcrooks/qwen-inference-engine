// Create model and forward pass

#include "model.hpp"

#include <string>
#include <cstddef>
#include <vector>
#include <memcpy>

const float* Model::forward(int token, size_t pos) {
    if (pos >= max_seq_) throw std::runtime_error("pos exceeds max_seq");

    const size_t hidden = cfg_.hidden_size;
    std::memcpy(s_.x.data(), w_.embed_tokens.data() + token * hidden, hidden * sizeof(float));

    for (size_t layer = 0; layer < cfg_.num_layers; ++layer) {
        attention(layer, pos);
        mlp(layer);
    }

    rmsnorm(s_.x.data(), s_.x.data(), w_.norm.data(), hidden, cfg_.rms_norm_eps);
    matvec(s_.logits.data(), w_.lm_head.data(), s_.x.data(), cfg_.vocab_size, hidden);
    return s_.logits.data;
}

void Model::mlp(size_t layer) {
    const LayerWeights& L = w_.layers[layer];
    const size_t hidden = cfg_.hidden_size, inter = cfg_.intermediate_size;

    rmsnorm(s_.h.data(), s_.x.data(), L.post_attention_layernorm.data(), hidden, cfg_.rms_norm_eps);
    matvec(s_.gate.data(), L.gate_proj.data(), s_.h.data(), inter, hidden);
    matvec(s_.up.data(), L.up_proj.data(), s_.h.data(), inter, hidden);
    swiglu(s_.gate.data(), s_.up.data(), inter);
    matvec(s_.down.data(), L.down_proj.data(), s_.gate.data(), hidden, inter);

    for (size_t i = 0; i < hidden; ++i) s_.x[i] += s_.h[i];
}

float* Model::k_at(size_t layer, size_t pos) {
    const size_t kv_dim = cfg_.num_heads * cfg_.head_dim;
    return cache_.k.data() + (layer * max_seq + pos) * kv_dim;
}

float* Model::v_at(size_t layer, size_t pos) {
    const size_t kv_dim = cfg_.num_heads * cfg_.head_dim;
    return cache_.v.data() + (layer * max_seq + pos) * kv_dim;
}
