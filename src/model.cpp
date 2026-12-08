// Create model and forward pass

#include "model.hpp"
#include "ops.hpp"

#include <string>
#include <cstddef>
#include <vector>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <algorithm>

const float* Model::forward(int token, size_t pos) {
    if (pos >= max_seq_) throw std::runtime_error("pos exceeds max_seq");

    const size_t hidden = cfg_.hidden_size;
    std::memcpy(s_.x.data(), w_.embed_tokens.data() + token * hidden, hidden * sizeof(float));

    for (size_t layer = 0; layer < static_cast<size_t>(cfg_.num_layers); ++layer) {
        attention(layer, pos);
        mlp(layer);
    }

    rmsnorm(s_.x.data(), s_.x.data(), w_.norm.data(), hidden, cfg_.rms_norm_eps);
    matvec(s_.logits.data(), w_.lm_head.data(), s_.x.data(), cfg_.vocab_size, hidden);
    return s_.logits.data();
}

void Model::mlp(size_t layer) {
    const LayerWeights& L = w_.layers[layer];
    const size_t hidden = cfg_.hidden_size, inter = cfg_.intermediate_size;

    rmsnorm(s_.h.data(), s_.x.data(), L.post_attention_layernorm.data(), hidden, cfg_.rms_norm_eps);
    matvec(s_.gate.data(), L.gate_proj.data(), s_.h.data(), inter, hidden);
    matvec(s_.up.data(), L.up_proj.data(), s_.h.data(), inter, hidden);
    swiglu(s_.gate.data(), s_.up.data(), inter);
    matvec(s_.down.data(), L.down_proj.data(), s_.gate.data(), hidden, inter);

    for (size_t i = 0; i < hidden; ++i) s_.x[i] += s_.down[i];
}


// Access the K and V for the layer, pos in the cache
float* Model::k_at(size_t layer, size_t pos) {
    const size_t kv_dim = cfg_.num_kv_heads * cfg_.head_dim;
    return cache_.k.data() + (layer * max_seq_ + pos) * kv_dim;
}

float* Model::v_at(size_t layer, size_t pos) {
    const size_t kv_dim = cfg_.num_kv_heads * cfg_.head_dim;
    return cache_.v.data() + (layer * max_seq_ + pos) * kv_dim;
}

void Model::attention(size_t layer, size_t pos) {
    const LayerWeights& L = w_.layers[layer];
    const size_t hidden = cfg_.hidden_size, hd = cfg_.head_dim;
    const size_t n_heads = cfg_.num_heads, n_kv = cfg_.num_kv_heads;
    const size_t q_dim = hd * n_heads, kv_dim = hd * n_kv;
    const size_t group = n_heads / n_kv;
    const float eps = cfg_.rms_norm_eps;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    
    // Project data into current state
    rmsnorm(s_.h.data(), s_.x.data(), L.input_layernorm.data(), hidden, eps);
    matvec(s_.q.data(), L.q_proj.data(), s_.h.data(), q_dim, hidden);
    matvec(s_.k.data(), L.k_proj.data(), s_.h.data(), kv_dim, hidden);
    matvec(s_.v.data(), L.v_proj.data(), s_.h.data(), kv_dim, hidden);

    // QK norm then RoPE for each head
    for (size_t head = 0; head < n_heads; ++head) {
        float* q = s_.q.data() + head * hd;
        rmsnorm(q, q, L.q_norm.data(), hd, eps);
        rope(q, pos, hd, cfg_.rope_theta);
    }
    for (size_t head = 0; head < n_kv; ++head) {
        float* k = s_.k.data() + head * hd;
        rmsnorm(k, k, L.k_norm.data(), hd, eps);
        rope(k, pos, hd, cfg_.rope_theta);
    }

    // Store K, V in cache
    std::memcpy(k_at(layer, pos), s_.k.data(), kv_dim * sizeof(float));
    std::memcpy(v_at(layer, pos), s_.v.data(), kv_dim * sizeof(float));

    // Compute attention from 0 - pos
    for (size_t head = 0; head < n_heads; ++head) {
        const float* q = s_.q.data() + head * hd;
        const size_t kvh = head / group;

        for (size_t t = 0; t <= pos; ++t) {
            const float* k = k_at(layer, t) + kvh * hd;
            float dot = 0.0f;
            for (size_t d = 0; d < hd; ++d) dot += q[d] * k[d];
            s_.scores[t] = dot * scale;
        }
        softmax(s_.scores.data(), pos + 1);

        float* out = s_.att_out.data() + head * hd;
        std::fill(out, out + hd, 0.0f);
        for (size_t t = 0; t <= pos; ++t) {
            const float* v = v_at(layer, t) + kvh * hd;
            for (size_t d = 0; d < hd; ++d) out[d] += s_.scores[t] * v[d];
        }
    }
    matvec(s_.att_proj.data(), L.o_proj.data(), s_.att_out.data(), hidden, q_dim);
    for (size_t i = 0; i < hidden; ++i) s_.x[i] += s_.att_proj[i];
}
