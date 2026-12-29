"""Verify a sparse selection of the ELCOVISION Auto - BMW example archives."""

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import struct
import subprocess
from zipfile import ZipFile
import zlib

from PIL import Image


BASE = "https://www.elcovision.com/ExamplesHD/"
PHOTO_ORDINALS = (0, 14, 28, 42, 56, 70, 83)
RANGE_HEADER = re.compile(r"^content-range:\s*bytes (\d+)-(\d+)/(\d+)\s*$", re.I | re.M)


def checked_range(directory, key, url, start, end):
    # Archive tails use a negative suffix range. The downloader caps every response.
    path = directory / f"bmw-{key}.part"
    headers = directory / f"bmw-{key}.headers"
    length = -start if end is None else end - start + 1
    spec = str(start) if end is None else f"{start}-{end}"
    if not path.is_file() or not headers.is_file() or path.stat().st_size != length:
        subprocess.run(
            ["curl", "-fsSL", "--retry", "1", "--max-time", "45",
             "--range", spec, "--max-filesize", str(length), "-D", str(headers),
             "-o", str(path), f"{url}?r107={key}"], check=True,
        )
    matches = RANGE_HEADER.findall(headers.read_text())
    if not matches:
        raise ValueError(f"{key}: missing Content-Range")
    first, last, total = map(int, matches[-1])
    expected = (total + start, total - 1) if end is None else (start, end)
    if (first, last) != expected or path.stat().st_size != last - first + 1:
        raise ValueError(f"{key}: content range or byte length mismatch")
    return path.read_bytes(), total


def central_directory(tail, total):
    end = tail.rfind(b"PK\x05\x06")
    if end < 0:
        raise ValueError("ZIP end record not found")
    _, _, on_disk, count, size, offset, comment = struct.unpack_from("<4H2IH", tail, end + 4)
    cursor = offset - (total - len(tail))
    if end + 22 + comment != len(tail) or cursor < 0 or cursor + size != end or on_disk != count:
        raise ValueError("Expected a complete single-volume ZIP directory")
    records = []
    for _ in range(count):
        if tail[cursor:cursor + 4] != b"PK\x01\x02":
            raise ValueError("ZIP central directory entry signature mismatch")
        fields = struct.unpack_from("<6H3I5H2I", tail, cursor + 4)
        length, extra, comment = fields[9:12]
        name = tail[cursor + 46:cursor + 46 + length].decode("ascii")
        records.append({"name": name, "method": fields[3], "crc32": fields[6],
                        "compressed_bytes": fields[7], "bytes": fields[8],
                        "offset": fields[-1]})
        cursor += 46 + length + extra + comment
    return records


def decode_member(chunk, record):
    if chunk[:4] != b"PK\x03\x04":
        raise ValueError("ZIP local member signature mismatch")
    _, flags, method, _, _, crc, compressed, size, name_len, extra = struct.unpack_from(
        "<5H3I2H", chunk, 4
    )
    if flags & (1 | 8) or method != 8 or method != record["method"]:
        raise ValueError("Expected a regular ZIP member compressed with Deflate")
    name = chunk[30:30 + name_len].decode("ascii")
    start = 30 + name_len + extra
    if start + compressed != len(chunk) or (name, crc, compressed, size) != (
        record["name"], record["crc32"], record["compressed_bytes"], record["bytes"]
    ):
        raise ValueError("ZIP local header disagrees with the central directory")
    data = zlib.decompress(chunk[start:], -15)
    if len(data) != size or zlib.crc32(data) != crc:
        raise ValueError("ZIP member checksum or byte length mismatch")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.input_directory.mkdir(parents=True, exist_ok=True)
    result = {}
    for kind in ("PRO", "IMG"):
        url = BASE + f"BMW_{kind}.zip"
        tail, total = checked_range(args.input_directory, f"{kind}-tail", url, -131072, None)
        records = central_directory(tail, total)
        rows = []
        for ordinal in ((0,) if kind == "PRO" else PHOTO_ORDINALS):
            current = records[ordinal]
            last = records[ordinal + 1]["offset"] - 1
            key = "project" if kind == "PRO" else f"{ordinal:02d}"
            chunk, response_total = checked_range(args.input_directory, key, url,
                                                  current["offset"], last)
            if response_total != total:
                raise ValueError("Archive length changed between requests")
            data = decode_member(chunk, current)
            row = dict(current, ordinal=ordinal, last_byte=last,
                       sha256=hashlib.sha256(data).hexdigest())
            if kind == "IMG":
                with Image.open(BytesIO(data)) as photo:
                    photo.load()
                    row.update(format=photo.format, shape_wh=list(photo.size), mode=photo.mode)
            else:
                with ZipFile(BytesIO(data)) as inner:
                    if inner.testzip() is not None:
                        raise ValueError("Nested project ZIP member failed CRC validation")
                    row["inner_member_count"] = len(inner.infolist())
            rows.append(row)
        result[kind] = {
            "source_url": url,
            "archive_bytes": total,
            "tail_sha256": hashlib.sha256(tail).hexdigest(),
            "member_count": len(records),
            "member_extensions": dict(Counter(Path(row["name"]).suffix for row in records)),
            "samples": rows,
        }
        if kind == "PRO":
            result[kind]["inventory_only"] = records[1:]
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
