"""
MIC (Multi-Image Container) v1.0 — Python prototype

Usage:
  # Pack images into a .mic file
  python mic.py pack output.mic image1.png image2.jpg

  # List images in a .mic file
  python mic.py list output.mic

  # Extract images from a .mic file
  python mic.py extract output.mic [output_dir]

  # Extract a single image by index
  python mic.py get output.mic 0 extracted.png
"""

import struct
import zlib
import time
import os
import sys
from pathlib import Path

MAGIC = b"MIC!"
EOF_MARKER = b"ENDMIC!\x00"
IMG_BLOCK_MAGIC = b"IMG!"
VERSION_MAJOR = 1
VERSION_MINOR = 0
HEADER_SIZE = 32
INDEX_ENTRY_SIZE = 64
BLOCK_HEADER_SIZE = 8  # IMG! (4) + index (2) + reserved (2)
ALIGNMENT = 16

CODEC_BY_EXT = {
    ".raw": 0x0000,
    ".png": 0x0001,
    ".jpg": 0x0002, ".jpeg": 0x0002,
    ".jxl": 0x0003,
    ".webp": 0x0004,
    ".avif": 0x0005,
    ".gif": 0x0006,
    ".bmp": 0x0007,
    ".tiff": 0x0008, ".tif": 0x0008,
    ".hdr": 0x0009,
    ".exr": 0x000A,
    ".qoi": 0x000B,
}

CODEC_NAMES = {v: k.lstrip(".").upper() for k, v in CODEC_BY_EXT.items()}
# Deduplicate
CODEC_NAMES[0x0002] = "JPEG"
CODEC_NAMES[0x0008] = "TIFF"

EXT_BY_CODEC = {
    0x0000: ".raw", 0x0001: ".png", 0x0002: ".jpg", 0x0003: ".jxl",
    0x0004: ".webp", 0x0005: ".avif", 0x0006: ".gif", 0x0007: ".bmp",
    0x0008: ".tiff", 0x0009: ".hdr", 0x000A: ".exr", 0x000B: ".qoi",
}


def _pad16(size):
    return (ALIGNMENT - (size % ALIGNMENT)) % ALIGNMENT


def _detect_codec(filepath):
    ext = Path(filepath).suffix.lower()
    return CODEC_BY_EXT.get(ext, 0x0000)


def _detect_image_info(data, codec_id):
    """Try to extract width/height from image data headers."""
    width, height, channels, bit_depth = 0, 0, 0, 8
    try:
        if codec_id == 0x0001 and data[:8] == b"\x89PNG\r\n\x1a\n":
            # PNG IHDR chunk
            width = struct.unpack(">I", data[16:20])[0]
            height = struct.unpack(">I", data[20:24])[0]
            bd = data[24]
            color_type = data[25]
            bit_depth = bd
            channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color_type, 3)
        elif codec_id == 0x0002 and data[:2] == b"\xff\xd8":
            # JPEG — scan for SOF0/SOF2
            i = 2
            while i < len(data) - 9:
                if data[i] != 0xFF:
                    break
                marker = data[i + 1]
                if marker in (0xC0, 0xC2):
                    bit_depth = data[i + 4]
                    height = struct.unpack(">H", data[i + 5:i + 7])[0]
                    width = struct.unpack(">H", data[i + 7:i + 9])[0]
                    channels = data[i + 9]
                    break
                seg_len = struct.unpack(">H", data[i + 2:i + 4])[0]
                i += 2 + seg_len
    except (IndexError, struct.error):
        pass
    return width, height, channels, bit_depth


def write_mic(image_paths, output_path):
    """Pack a list of image file paths into a .mic file."""
    images = []
    for path in image_paths:
        with open(path, "rb") as f:
            data = f.read()
        codec_id = _detect_codec(path)
        w, h, ch, bd = _detect_image_info(data, codec_id)
        label = Path(path).name[:23]
        images.append({
            "data": data,
            "codec_id": codec_id,
            "width": w,
            "height": h,
            "channels": ch or 3,
            "bit_depth": bd or 8,
            "color_space": 0x01,  # assume sRGB
            "label": label,
        })

    n = len(images)
    flags = 0x0000
    # Check if all same format
    if n > 0 and all(img["codec_id"] == images[0]["codec_id"] for img in images):
        flags |= 0x0004

    # Compute data block offsets
    base = HEADER_SIZE + n * INDEX_ENTRY_SIZE
    # Align base to 16 bytes
    base += _pad16(base)
    offsets = []
    cursor = base
    for img in images:
        offsets.append(cursor)
        block_size = BLOCK_HEADER_SIZE + len(img["data"])
        cursor += block_size + _pad16(block_size)

    # Build header (without CRC first)
    ts = int(time.time() * 1_000_000)
    header_pre_crc = struct.pack("<4sBBHH", MAGIC, VERSION_MAJOR, VERSION_MINOR, flags, n)
    header_pre_crc += struct.pack("<Q", ts)
    # CRC is computed over bytes 0x00-0x11 with CRC field zeroed
    crc_input = header_pre_crc + b"\x00\x00\x00\x00"
    header_crc = zlib.crc32(crc_input) & 0xFFFFFFFF
    header = header_pre_crc + struct.pack("<I", header_crc) + b"\x00" * 10

    with open(output_path, "wb") as f:
        # 1. Header (32 bytes)
        f.write(header)
        assert f.tell() == HEADER_SIZE

        # 2. Index table
        for i, img in enumerate(images):
            data_crc = zlib.crc32(img["data"]) & 0xFFFFFFFF
            label_bytes = img["label"].encode("utf-8")[:23].ljust(24, b"\x00")
            has_alpha = 1 if img["channels"] == 4 else 0
            entry = struct.pack("<QQ", offsets[i], len(img["data"]))
            entry += struct.pack("<II", img["width"], img["height"])
            entry += struct.pack("<H", img["codec_id"])
            entry += struct.pack("<B", img["color_space"])
            entry += struct.pack("<B", img["bit_depth"])
            entry += struct.pack("<B", img["channels"])
            entry += struct.pack("<B", has_alpha)  # entry_flags
            entry += struct.pack("<H", 0xFFFF)  # thumb_index (none)
            entry += struct.pack("<I", data_crc)
            entry += label_bytes
            entry += b"\x00" * 4  # reserved
            assert len(entry) == INDEX_ENTRY_SIZE
            f.write(entry)

        # Align to 16 bytes before data blocks
        pad = _pad16(f.tell())
        if pad:
            f.write(b"\x00" * pad)

        # 3. Data blocks
        for i, img in enumerate(images):
            assert f.tell() == offsets[i], f"Expected offset {offsets[i]}, got {f.tell()}"
            f.write(IMG_BLOCK_MAGIC)
            f.write(struct.pack("<H", i))
            f.write(b"\x00\x00")
            f.write(img["data"])
            pad = _pad16(BLOCK_HEADER_SIZE + len(img["data"]))
            if pad:
                f.write(b"\x00" * pad)

        # 4. EOF marker
        f.write(EOF_MARKER)

    print(f"Wrote {output_path} ({n} images, {os.path.getsize(output_path)} bytes)")


def read_mic(filepath):
    """Read and parse a .mic file. Returns header info and index entries."""
    with open(filepath, "rb") as f:
        # 1. Header
        header = f.read(HEADER_SIZE)
        if len(header) < HEADER_SIZE:
            raise ValueError("File too short for MIC header")
        if header[:4] != MAGIC:
            raise ValueError(f"Bad magic: {header[:4]!r}, expected {MAGIC!r}")

        ver_major, ver_minor = header[4], header[5]
        flags = struct.unpack_from("<H", header, 6)[0]
        image_count = struct.unpack_from("<H", header, 8)[0]
        created_at = struct.unpack_from("<Q", header, 0x0A)[0]
        header_crc = struct.unpack_from("<I", header, 0x12)[0]

        # Verify header CRC
        crc_check = header[:0x12] + b"\x00\x00\x00\x00" + header[0x16:]
        expected_crc = zlib.crc32(crc_check[:0x16]) & 0xFFFFFFFF
        if header_crc != expected_crc:
            print(f"Warning: header CRC mismatch (got {header_crc:#x}, expected {expected_crc:#x})")

        # 2. Index table
        entries = []
        for i in range(image_count):
            raw = f.read(INDEX_ENTRY_SIZE)
            if len(raw) < INDEX_ENTRY_SIZE:
                raise ValueError(f"Truncated index entry {i}")
            data_offset = struct.unpack_from("<Q", raw, 0)[0]
            data_size = struct.unpack_from("<Q", raw, 8)[0]
            width = struct.unpack_from("<I", raw, 0x10)[0]
            height = struct.unpack_from("<I", raw, 0x14)[0]
            codec_id = struct.unpack_from("<H", raw, 0x18)[0]
            color_space = raw[0x1A]
            bit_depth = raw[0x1B]
            channel_count = raw[0x1C]
            entry_flags = raw[0x1D]
            thumb_index = struct.unpack_from("<H", raw, 0x1E)[0]
            data_crc32 = struct.unpack_from("<I", raw, 0x20)[0]
            label = raw[0x24:0x3C].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            entries.append({
                "index": i,
                "data_offset": data_offset,
                "data_size": data_size,
                "width": width,
                "height": height,
                "codec_id": codec_id,
                "codec_name": CODEC_NAMES.get(codec_id, f"0x{codec_id:04X}"),
                "color_space": color_space,
                "bit_depth": bit_depth,
                "channel_count": channel_count,
                "entry_flags": entry_flags,
                "thumb_index": thumb_index,
                "data_crc32": data_crc32,
                "label": label,
            })

        # Verify EOF marker
        f.seek(-8, 2)
        eof = f.read(8)
        if eof != EOF_MARKER:
            print(f"Warning: missing EOF marker (got {eof!r})")

    return {
        "version": (ver_major, ver_minor),
        "flags": flags,
        "image_count": image_count,
        "created_at_us": created_at,
        "header_crc32": header_crc,
        "entries": entries,
    }


def extract_image(mic_path, index, output_path=None):
    """Extract a single image by index from a .mic file."""
    info = read_mic(mic_path)
    if index < 0 or index >= len(info["entries"]):
        raise IndexError(f"Image index {index} out of range (0-{len(info['entries'])-1})")
    entry = info["entries"][index]

    with open(mic_path, "rb") as f:
        f.seek(entry["data_offset"])
        block_header = f.read(BLOCK_HEADER_SIZE)
        if block_header[:4] != IMG_BLOCK_MAGIC:
            raise ValueError(f"Bad block magic at offset {entry['data_offset']}")
        data = f.read(entry["data_size"])

    # Verify CRC
    actual_crc = zlib.crc32(data) & 0xFFFFFFFF
    if actual_crc != entry["data_crc32"]:
        print(f"Warning: CRC mismatch for image {index}")

    if output_path is None:
        ext = EXT_BY_CODEC.get(entry["codec_id"], ".bin")
        label = entry["label"] or f"image_{index}"
        output_path = label if "." in label else label + ext

    with open(output_path, "wb") as f:
        f.write(data)
    print(f"Extracted image {index} -> {output_path} ({len(data)} bytes)")
    return data


def extract_all(mic_path, output_dir="."):
    """Extract all images from a .mic file."""
    os.makedirs(output_dir, exist_ok=True)
    info = read_mic(mic_path)
    for entry in info["entries"]:
        ext = EXT_BY_CODEC.get(entry["codec_id"], ".bin")
        label = entry["label"] or f"image_{entry['index']}"
        if "." not in label:
            label += ext
        out = os.path.join(output_dir, label)
        extract_image(mic_path, entry["index"], out)


def list_images(mic_path):
    """Print a summary of images in a .mic file."""
    info = read_mic(mic_path)
    v = info["version"]
    print(f"MIC v{v[0]}.{v[1]} — {info['image_count']} image(s), flags=0x{info['flags']:04X}")
    print(f"{'#':>3}  {'Label':<24} {'Codec':<6} {'WxH':<14} {'Size':>10}  CRC32")
    print("-" * 72)
    for e in info["entries"]:
        dim = f"{e['width']}x{e['height']}" if e["width"] else "?"
        size = f"{e['data_size']:,}"
        print(f"{e['index']:>3}  {e['label']:<24} {e['codec_name']:<6} {dim:<14} {size:>10}  {e['data_crc32']:08X}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "pack":
        if len(sys.argv) < 4:
            print("Usage: python mic.py pack <output.mic> <image1> [image2] ...")
            sys.exit(1)
        write_mic(sys.argv[3:], sys.argv[2])

    elif cmd == "list":
        if len(sys.argv) < 3:
            print("Usage: python mic.py list <file.mic>")
            sys.exit(1)
        list_images(sys.argv[2])

    elif cmd == "extract":
        if len(sys.argv) < 3:
            print("Usage: python mic.py extract <file.mic> [output_dir]")
            sys.exit(1)
        out_dir = sys.argv[3] if len(sys.argv) > 3 else "."
        extract_all(sys.argv[2], out_dir)

    elif cmd == "get":
        if len(sys.argv) < 4:
            print("Usage: python mic.py get <file.mic> <index> [output_path]")
            sys.exit(1)
        idx = int(sys.argv[3])
        out = sys.argv[4] if len(sys.argv) > 4 else None
        extract_image(sys.argv[2], idx, out)

    else:
        print(f"Unknown command: {cmd}")
        print(__doc__)
        sys.exit(1)
