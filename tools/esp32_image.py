"""Byte-level readers/validators for ESP32 application images (.bin).

This module deliberately re-implements the checks that the Xteink OEM
bootloader and CrossPoint's own SD-card flasher apply to ``/update.bin`` so
that an installer can be verified *before* it ever reaches an SD card.

CrossPoint's ``freeink::firmware::validateImageFile()`` (see
``freeink-sdk/libs/hardware/RecoveryBoot/src/FirmwareFlasher.cpp``) requires:

  * ``fileSize >= 64 KiB`` and ``fileSize <= partitionSize``
  * ``header[0] == 0xE9`` (ESP image magic)
  * ``uint16 @ header[12] == running slot chip_id`` (5 == ESP32-C3 for X3)
  * a walkable segment table
  * ``padEnd == (bodyEnd + 16) & ~15``
  * ``fileSize == padEnd + (32 if header[23] else 0)``
  * ``XOR(0xEF, header..pad) == pad[-1]``
  * ``sha256(header..pad) == trailer`` (when ``header[23] != 0``)

Any appended bytes therefore make the image fail with ``BAD_SIZE``.  This is
why an X3 SD installer must be a *byte-exact* app image and cannot carry a
trailer, a banner, or extra files.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field
from typing import List

ESP_IMAGE_MAGIC = 0xE9
ESP_IMAGE_HEADER_LEN = 24
ESP_SEGMENT_HEADER_LEN = 8
ESP_CHECKSUM_SEED = 0xEF
ESP_SHA256_TRAILER_LEN = 32
CHUNK = 64 * 1024

# esp_image_header_t.chip_id values (esptool / IDF esp_image_format.h)
CHIP_IDS = {
    0x0000: "ESP32",
    0x0002: "ESP32-S2",
    0x0005: "ESP32-C3",
    0x0009: "ESP32-S3",
    0x000C: "ESP32-C2",
    0x000D: "ESP32-C6",
    0x0010: "ESP32-H2",
    0x0011: "ESP32-P4",
    0x0012: "ESP32-C5",
    0x0014: "ESP32-C61",
    0x0017: "ESP32-C31",
    0x001A: "ESP32-H4",
}

# Xteink X3 / X4 (CrossPoint layout, platformio ``partitions.csv``)
X3_CHIP_ID = 0x0005
X3_APP_OFFSET = 0x10000
X3_APP_SLOTS = ((0x10000, 0x640000), (0x650000, 0x640000))
X3_OTADATA_OFFSET = 0xE000

# CrossPoint flasher constants
MIN_FIRMWARE_SIZE = 64 * 1024


class ImageError(Exception):
    """Raised when an image is not a flashable ESP32 app image."""


@dataclass
class Segment:
    index: int
    offset: int  # file offset of the 8-byte segment header
    load_addr: int
    length: int

    @property
    def data_offset(self) -> int:
        return self.offset + ESP_SEGMENT_HEADER_LEN


@dataclass
class ImageInfo:
    size: int
    magic: int
    segment_count: int
    chip_id: int
    chip_name: str
    entry_addr: int
    flash_mode: int
    flash_size_freq: int
    hash_appended: bool
    segments: List[Segment] = field(default_factory=list)
    body_end: int = 0
    pad_end: int = 0
    stored_checksum: int = 0
    computed_checksum: int = 0
    sha256: str = ""
    sha256_matches: bool = False

    @property
    def is_esp32c3(self) -> bool:
        return self.chip_id == X3_CHIP_ID

    def describe(self) -> str:
        lines = [
            f"size               : {self.size} bytes ({self.size / 1024 / 1024:.2f} MiB)",
            f"magic              : 0x{self.magic:02X}",
            f"chip_id            : {self.chip_id} ({self.chip_name})",
            f"segments           : {self.segment_count}",
            f"entry              : 0x{self.entry_addr:08X}",
            f"body end           : 0x{self.body_end:X}",
            f"pad end            : 0x{self.pad_end:X}",
            f"checksum           : 0x{self.stored_checksum:02X} "
            f"(computed 0x{self.computed_checksum:02X})",
            f"sha256 trailer     : {'yes' if self.hash_appended else 'no'}"
            + (f" ({'ok' if self.sha256_matches else 'MISMATCH'})" if self.hash_appended else ""),
            f"sha256             : {self.sha256}",
        ]
        for seg in self.segments:
            lines.append(
                f"  seg[{seg.index}] file=0x{seg.offset:06X} addr=0x{seg.load_addr:08X} "
                f"len={seg.length} (0x{seg.length:X})"
            )
        return "\n".join(lines)


def _read_exact(fh, length: int, what: str) -> bytes:
    data = fh.read(length)
    if len(data) != length:
        raise ImageError(f"truncated image: wanted {length} bytes for {what}, got {len(data)}")
    return data


def inspect_image(path: str, verify_sha: bool = True) -> ImageInfo:
    """Parse and fully validate an ESP32 app image, mirroring CrossPoint's checks."""
    with open(path, "rb") as fh:
        size = fh.seek(0, 2)
        fh.seek(0)
        header = _read_exact(fh, ESP_IMAGE_HEADER_LEN, "image header")

        magic, segment_count, flash_mode, flash_size_freq, entry = struct.unpack(
            "<BBBBI", header[0:8]
        )
        (chip_id,) = struct.unpack("<H", header[12:14])
        hash_appended = header[23] != 0

        if magic != ESP_IMAGE_MAGIC:
            raise ImageError(f"bad image magic 0x{magic:02X} (expected 0xE9)")
        if not 1 <= segment_count <= 16:
            raise ImageError(f"implausible segment count {segment_count}")

        sha = hashlib.sha256()
        sha.update(header)
        xor_acc = ESP_CHECKSUM_SEED
        pos = ESP_IMAGE_HEADER_LEN
        segments: List[Segment] = []

        for idx in range(segment_count):
            if pos + ESP_SEGMENT_HEADER_LEN > size:
                raise ImageError(f"segment {idx} header overruns end of file")
            fh.seek(pos)
            seg_hdr = _read_exact(fh, ESP_SEGMENT_HEADER_LEN, f"segment {idx} header")
            sha.update(seg_hdr)
            pos += ESP_SEGMENT_HEADER_LEN
            load_addr, length = struct.unpack("<II", seg_hdr)
            if pos + length > size:
                raise ImageError(
                    f"segment {idx} data overruns end of file "
                    f"({pos} + {length} > {size})"
                )
            remaining = length
            while remaining:
                chunk = _read_exact(fh, min(CHUNK, remaining), f"segment {idx} data")
                sha.update(chunk)
                acc = xor_acc
                for byte in chunk:
                    acc ^= byte
                xor_acc = acc
                remaining -= len(chunk)
            pos += length
            segments.append(
                Segment(index=idx, offset=pos - length - ESP_SEGMENT_HEADER_LEN,
                        load_addr=load_addr, length=length)
            )

        pad_end = (pos + 16) & ~15
        expected_total = pad_end + (ESP_SHA256_TRAILER_LEN if hash_appended else 0)
        if expected_total != size:
            raise ImageError(
                "image size mismatch: aligned body+pad = "
                f"{pad_end} (+{ESP_SHA256_TRAILER_LEN if hash_appended else 0} sha) "
                f"= {expected_total}, file is {size}. "
                "An SD installer must be byte-exact; nothing may be appended."
            )

        fh.seek(pos)
        pad = _read_exact(fh, pad_end - pos, "padding")
        sha.update(pad)
        stored_checksum = pad[-1]
        if (xor_acc & 0xFF) != stored_checksum:
            raise ImageError(
                f"image checksum mismatch: computed 0x{xor_acc & 0xFF:02X}, "
                f"stored 0x{stored_checksum:02X}"
            )

        sha256_hex = hashlib.sha256()
        sha256_matches = False
        if hash_appended:
            stored_sha = _read_exact(fh, ESP_SHA256_TRAILER_LEN, "sha256 trailer")
            digest = sha.digest()
            sha256_matches = digest == stored_sha
            if verify_sha and not sha256_matches:
                raise ImageError(
                    "appended SHA256 trailer does not match image contents "
                    f"(stored {stored_sha.hex()}, computed {digest.hex()})"
                )

        # Whole-file digest (what GitHub publishes as the asset digest).
        fh.seek(0)
        while True:
            chunk = fh.read(CHUNK)
            if not chunk:
                break
            sha256_hex.update(chunk)

    return ImageInfo(
        size=size,
        magic=magic,
        segment_count=segment_count,
        chip_id=chip_id,
        chip_name=CHIP_IDS.get(chip_id, f"unknown/0x{chip_id:04X}"),
        entry_addr=entry,
        flash_mode=flash_mode,
        flash_size_freq=flash_size_freq,
        hash_appended=hash_appended,
        segments=segments,
        body_end=pos,
        pad_end=pad_end,
        stored_checksum=stored_checksum,
        computed_checksum=xor_acc & 0xFF,
        sha256=sha256_hex.hexdigest(),
        sha256_matches=sha256_matches,
    )


def assert_x3_flashable(info: ImageInfo, partition_size: int = X3_APP_SLOTS[0][1]) -> None:
    """Apply the device-side gates for an Xteink X3 (ESP32-C3) SD update."""
    if info.chip_id != X3_CHIP_ID:
        raise ImageError(
            f"image targets {info.chip_name} (chip_id {info.chip_id}), "
            "not the Xteink X3/X4 ESP32-C3 (chip_id 5); the device would reject it as "
            "BAD_CHIP"
        )
    if info.size < MIN_FIRMWARE_SIZE:
        raise ImageError(f"image is {info.size} bytes, below the 64 KiB minimum (TOO_SMALL)")
    if info.size > partition_size:
        raise ImageError(
            f"image is {info.size} bytes, larger than the {partition_size}-byte app slot "
            "(TOO_LARGE)"
        )


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()
