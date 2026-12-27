#!/usr/bin/env python3
"""Write a small random model in the C++ engine's format, using only the standard library."""

import random
import struct
import sys
from array import array

VOCAB, D_MODEL, LAYERS, HEADS, KV_HEADS, HEAD_DIM, HIDDEN, MAX_LEN = 37, 24, 2, 4, 2, 6, 44, 64


def main(path: str) -> None:
    layer = 2 * D_MODEL + 2 * D_MODEL * HEADS * HEAD_DIM + 2 * D_MODEL * KV_HEADS * HEAD_DIM + 3 * D_MODEL * HIDDEN
    count = VOCAB * D_MODEL + LAYERS * layer + D_MODEL  # tied embeddings
    rng = random.Random(0)
    header = struct.pack(
        "<8I2f2I", 0x31425948, VOCAB, D_MODEL, LAYERS, HEADS, KV_HEADS, HEAD_DIM, HIDDEN, 1e6, 1e-6, MAX_LEN, 1
    )
    with open(path, "wb") as f:
        f.write(header)
        f.write(array("f", (rng.gauss(0, 0.1) for _ in range(count))).tobytes())


if __name__ == "__main__":
    main(sys.argv[1])
