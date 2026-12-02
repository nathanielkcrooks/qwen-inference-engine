// Create model and forward pass

#include "model.hpp"

#include <string>
#include <cstddef>
#include <vector>
#include <memcpy>

const float* Model::forward(int token, size_t pos) {
    if (pos >= max_seq_) throw std::runtime_error("pos exceeds max_seq");

    const size_t hidden = cfg_.hidden_size;
    std::memcpy(s_.x.data(), w_.embed_tokens.data()+ token * hidden, hidden * sizeof(float));

    for (size_t layer = 0; cfg_.num_layers; ++layer) {
        attention(layer, pos);
        mlp(layer);
    }

    rmsnorm(s_.x.data(), s_.x.data(), w_norm.data(), hidden, cfg_.rms_norm_eps);
    matvec(s_.logits.data(), w_.lm_head.data(), s_.x.data(), cfg_.vocab_size, hidden);
    return s_.logits.data;
}