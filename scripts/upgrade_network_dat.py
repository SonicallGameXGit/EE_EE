#!/usr/bin/env python3
"""Upgrade a legacy network.dat file with default sigmoid activation types."""

import argparse
import os
from pathlib import Path
import struct
import tempfile


def has_valid_weight_blocks(data: bytes, offset: int, layer_sizes: list[int]) -> bool:
    for source_size, destination_size in zip(layer_sizes, layer_sizes[1:]):
        if offset + 4 > len(data):
            return False
        weight_count = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        expected_count = (source_size + 1) * destination_size
        if weight_count != expected_count:
            return False
        offset += weight_count * 4
        if offset > len(data):
            return False
    return offset == len(data)


def upgrade(data: bytes) -> tuple[bytes, bool]:
    if len(data) < 8:
        raise ValueError("file is too short to contain a network header")

    layer_count, connection_count = struct.unpack_from("<II", data)
    if layer_count < 2 or connection_count != layer_count - 1:
        raise ValueError("invalid network topology")

    sizes_end = 8 + layer_count * 4
    if sizes_end > len(data):
        raise ValueError("file is truncated in the layer sizes")
    layer_sizes = list(struct.unpack_from(f"<{layer_count}I", data, 8))
    if any(size == 0 for size in layer_sizes):
        raise ValueError("layer sizes must be nonzero")
    neuron_count = sum(layer_sizes)

    legacy = has_valid_weight_blocks(data, sizes_end, layer_sizes)
    current = (
        len(data) >= sizes_end + neuron_count
        and all(value <= 1 for value in data[sizes_end : sizes_end + neuron_count])
        and has_valid_weight_blocks(data, sizes_end + neuron_count, layer_sizes)
    )
    if current:
        return data, False
    if not legacy:
        raise ValueError("file is neither a valid legacy nor current network.dat file")

    activation_types = bytes(neuron_count)
    upgraded = data[:sizes_end] + activation_types + data[sizes_end:]
    return upgraded, True


def write_atomically(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(data)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="legacy or current network.dat")
    parser.add_argument(
        "destination",
        type=Path,
        help="output path (may be the same as source)",
    )
    args = parser.parse_args()

    try:
        converted, changed = upgrade(args.source.read_bytes())
        write_atomically(args.destination, converted)
    except (OSError, ValueError, struct.error) as error:
        parser.error(str(error))

    status = "Upgraded" if changed else "Already current"
    print(f"{status}: {args.destination} ({len(converted)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
