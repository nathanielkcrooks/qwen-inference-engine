// Print every tensor's name, dtype, shape, and byte size using SafetensorsLoader.
//
// Used to test if output matches tests/print_metadata.py, so the two outputs can be diffed.

#include "../src/safetensors.hpp"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : "models/qwen3-0.6b/model.safetensors";

    try {
        SafetensorsLoader loader(path);

        std::vector<std::string> names = loader.tensor_names();
        std::sort(names.begin(), names.end());

        std::size_t total_bytes = 0;
        for (const auto& name : names) {
            TensorView view = loader.get_tensor(name);
            total_bytes += view.nbytes;

            std::cout << name << ' ' << view.dtype << " [";
            for (std::size_t i = 0; i < view.shape.size(); ++i) {
                if (i > 0) std::cout << ", ";
                std::cout << view.shape[i];
            }
            std::cout << "] " << view.nbytes << '\n';
        }

        std::cout << "tensors: " << names.size() << '\n';
        std::cout << "total bytes: " << total_bytes << '\n';
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
