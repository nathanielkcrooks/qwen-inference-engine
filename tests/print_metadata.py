"""Print every tensor's name, dtype, shape, and byte size from a .safetensors file.

Used to differentiate the output of safetensors.cpp to the output from the 
standard library.
"""

import json
import struct
import sys

DEFAULT_PATH = "models/qwen3-0.6b/model.safetensors"


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH

    with open(path, "rb") as f:
        (header_size,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_size))

    header.pop("__metadata__", None)

    total_bytes = 0
    for name in sorted(header):
        info = header[name]
        start, end = info["data_offsets"]
        nbytes = end - start
        total_bytes += nbytes
        shape = "[" + ", ".join(str(d) for d in info["shape"]) + "]"
        print(f"{name} {info['dtype']} {shape} {nbytes}")

    print(f"tensors: {len(header)}")
    print(f"total bytes: {total_bytes}")


if __name__ == "__main__":
    main()
