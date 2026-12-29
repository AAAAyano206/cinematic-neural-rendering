"""Read complete RGB PNG members from a bounded AutoVI ZIP prefix without extraction."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import zlib

from PIL import Image


HEADER = struct.Struct("<4s5H3I2H")
MAX_PREFIX = 8 * 1024 * 1024
MAX_MEMBER = 16 * 1024 * 1024
RELEASE = "https://zenodo.org/records/10459003"


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def read_members(prefix):
    offset = 0
    while offset + HEADER.size <= len(prefix):
        signature, _, flags, method, _, _, crc, packed, unpacked, name_size, extra_size = HEADER.unpack_from(prefix, offset)
        if signature == b"PK\x01\x02":
            return
        if signature != b"PK\x03\x04" or (flags & 0x9):
            raise ValueError("Unsupported ZIP local header (signature, encryption or data descriptor)")
        name_start = offset + HEADER.size
        data_start = name_start + name_size + extra_size
        end = data_start + packed
        if end > len(prefix):
            return
        name = prefix[name_start:name_start + name_size].decode("utf-8")
        yield name, method, crc, unpacked, prefix[data_start:end]
        offset = end


def verify_sample(method, crc, unpacked, payload):
    if unpacked > MAX_MEMBER:
        raise ValueError("Oversized PNG member")
    if method == 0:
        data = payload
    elif method == 8:
        decoder = zlib.decompressobj(-zlib.MAX_WBITS)
        data = decoder.decompress(payload, unpacked + 1)
        if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError("Invalid deflate stream")
    else:
        raise ValueError(f"Unsupported ZIP compression method: {method}")
    if len(data) != unpacked or zlib.crc32(data) != crc:
        raise ValueError("ZIP member size or CRC mismatch")
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "PNG":
            raise ValueError("Expected PNG format")
        image.load()
        return {
            "bytes": len(data),
            "crc32": f"{crc:08x}",
            "sha256": checksum(data),
            "format": image.format,
            "mode": image.mode,
            "width": image.width,
            "height": image.height,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("headers", type=Path)
    parser.add_argument("license", type=Path)
    parser.add_argument("release_readme", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.prefix.stat().st_size > MAX_PREFIX:
        raise ValueError("Input exceeds the inspection size limit")
    prefix = args.prefix.read_bytes()
    ranges = re.findall(r"^content-range:\s*bytes (\d+)-(\d+)/(\d+)", args.headers.read_text(), re.I | re.M)
    if not ranges:
        raise ValueError("Missing HTTP Content-Range")
    start, end, total = map(int, ranges[-1])
    if start != 0 or end + 1 != len(prefix) or total <= len(prefix):
        raise ValueError("Prefix size does not match HTTP Content-Range")
    photo = re.compile(r"underbody_pipes/test/good/\d+\.png")
    samples = []
    complete_members = 0
    for name, method, crc, unpacked, payload in read_members(prefix):
        complete_members += 1
        if photo.fullmatch(name):
            sample = verify_sample(method, crc, unpacked, payload)
            if sample["mode"] != "RGB":
                raise ValueError(f"Image is not an RGB photo: {name}")
            samples.append({"member": name, **sample})
    if not samples:
        raise ValueError("No complete test RGB photos found")
    result = {
        "release": RELEASE,
        "archive": "underbody_pipes.zip",
        "archive_bytes_from_content_range": total,
        "sample_range_inclusive": [start, end],
        "sample_bytes": len(prefix),
        "sample_sha256": checksum(prefix),
        "complete_local_members_in_prefix": complete_members,
        "license": "CC BY-NC-SA 4.0",
        "license_text_sha256": checksum(args.license.read_bytes()),
        "release_readme_sha256": checksum(args.release_readme.read_bytes()),
        "photos": samples,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
