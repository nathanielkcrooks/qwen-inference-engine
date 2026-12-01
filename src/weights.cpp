// Load the weights and config for Qwen3

#include "weights.hpp"

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

Qwen3Config load_config(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Failed to open " + path);
    json j = json::parse(f);

    Qwen3Config c;
    c.vocab_size        = j["vocab_size"];
    c.hidden_size       = j["hidden_size"];
    c.intermediate_size = j["intermediate_size"];
    c.num_layers        = j["num_hidden_layers"];
    c.num_heads         = j["num_attention_heads"];
    c.num_kv_heads      = j["num_key_value_heads"];
    c.head_dim          = j["head_dim"];
    c.rms_norm_eps      = j["rms_norm_eps"];
    c.rope_theta        = j["rope_theta"];
    return c;
}

std::vector<float> load_f32(const SafetensorsLoader& loader, const std::string& name) {
    TensorView v = loader.get_tensor(name);
    if (v.dtype != "BF16") {
        throw std::runtime_error(name + " is " + v.dtype + ", expected BF16");
    }

    size_t n = v.nbytes / 2;  // 2 bytes per bf16

    size_t expected = 1;
    for (size_t d : v.shape) expected *= d;
    if (expected != n) {
        throw std::runtime_error(name + ": shape doesn't match byte size");
    }

    const auto* src = static_cast<const uint16_t*>(v.data);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = bf16_to_float(src[i]);
    return out;
}

// Load a tensor and check it has the number of elements expected.
static std::vector<float> load_checked(const SafetensorsLoader& loader,
                                       const std::string& name, size_t expected) {
    std::vector<float> t = load_f32(loader, name);
    if (t.size() != expected) {
        throw std::runtime_error(name + ": expected " + std::to_string(expected) +
                                 " elements, got " + std::to_string(t.size()));
    }
    return t;
}

ModelWeights load_weights(const SafetensorsLoader& loader, const Qwen3Config& cfg) {
    const size_t hidden = cfg.hidden_size;
    const size_t inter  = cfg.intermediate_size;
    const size_t vocab  = cfg.vocab_size;
    const size_t q_dim  = static_cast<size_t>(cfg.num_heads) * cfg.head_dim;     // 2048
    const size_t kv_dim = static_cast<size_t>(cfg.num_kv_heads) * cfg.head_dim;  // 1024

    ModelWeights w;
    w.embed_tokens = load_checked(loader, "model.embed_tokens.weight", vocab * hidden);
    w.norm         = load_checked(loader, "model.norm.weight", hidden);
    w.lm_head      = load_checked(loader, "lm_head.weight", vocab * hidden);

    w.layers.resize(cfg.num_layers);
    for (int i = 0; i < cfg.num_layers; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        LayerWeights& L = w.layers[i];

        L.input_layernorm          = load_checked(loader, p + "input_layernorm.weight", hidden);
        L.q_proj                   = load_checked(loader, p + "self_attn.q_proj.weight", q_dim * hidden);
        L.k_proj                   = load_checked(loader, p + "self_attn.k_proj.weight", kv_dim * hidden);
        L.v_proj                   = load_checked(loader, p + "self_attn.v_proj.weight", kv_dim * hidden);
        L.o_proj                   = load_checked(loader, p + "self_attn.o_proj.weight", hidden * q_dim);
        L.q_norm                   = load_checked(loader, p + "self_attn.q_norm.weight", cfg.head_dim);
        L.k_norm                   = load_checked(loader, p + "self_attn.k_norm.weight", cfg.head_dim);
        L.post_attention_layernorm = load_checked(loader, p + "post_attention_layernorm.weight", hidden);
        L.gate_proj                = load_checked(loader, p + "mlp.gate_proj.weight", inter * hidden);
        L.up_proj                  = load_checked(loader, p + "mlp.up_proj.weight", inter * hidden);
        L.down_proj                = load_checked(loader, p + "mlp.down_proj.weight", hidden * inter);
    }
    return w;
}
