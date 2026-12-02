"""Tests for the X3 SD-installer toolchain.

The real firmware payload cannot be shipped in this repo, so the ESP32-image
tests build synthetic images that follow the same layout the device validates
(24-byte header, 8-byte segment headers, XOR checksum, optional SHA256 trailer).
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from esp32_image import (  # noqa: E402
    ESP_CHECKSUM_SEED,
    ImageError,
    assert_x3_flashable,
    inspect_image,
    sha256_file,
)


def make_image(
    segments=((0x3C000020, b"\x01" * 4096), (0x42000020, b"\x02" * 8192)),
    chip_id=5,
    append_sha=True,
    entry=0x40380000,
    pad_fill=0x00,
):
    """Build a byte-exact ESP32 app image the way esptool's elf2image does."""
    header = bytearray(24)
    header[0] = 0xE9
    header[1] = len(segments)
    header[2] = 0x02  # flash mode: DIO
    header[3] = 0x30  # flash size/freq
    header[4:8] = struct.pack("<I", entry)
    header[8] = 0xEE  # wp_pin disabled
    header[9:12] = bytes([0x00, 0x00, 0x00])  # spi pin drive settings
    header[12:14] = struct.pack("<H", chip_id)
    header[14] = 0x00  # min chip rev
    header[15:23] = b"\x00" * 8
    header[23] = 0x01 if append_sha else 0x00

    body = bytearray(header)
    # Like esptool (and CrossPoint's validator) the XOR checksum covers only the
    # segment payload bytes, never the image or segment headers.
    checksum = ESP_CHECKSUM_SEED
    for load_addr, data in segments:
        seg_hdr = struct.pack("<II", load_addr, len(data))
        body += seg_hdr
        body += data
        for byte in data:
            checksum ^= byte

    pad_end = (len(body) + 16) & ~15
    pad = bytearray([pad_fill] * (pad_end - len(body)))
    pad[-1] = checksum
    image = bytes(body + pad)
    if append_sha:
        image += hashlib.sha256(image).digest()
    return image


def write(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


@pytest.fixture()
def good_image(tmp_path):
    return write(tmp_path, "good.bin", make_image())


def test_inspect_accepts_well_formed_image(good_image):
    info = inspect_image(good_image)
    assert info.magic == 0xE9
    assert info.chip_id == 5
    assert info.chip_name == "ESP32-C3"
    assert info.segment_count == 2
    assert info.hash_appended is True
    assert info.sha256_matches is True
    assert info.stored_checksum == info.computed_checksum
    assert info.size == info.pad_end + 32
    assert len(info.segments) == 2
    assert info.segments[0].length == 4096
    assert info.segments[1].load_addr == 0x42000020


def test_inspect_accepts_image_without_sha_trailer(tmp_path):
    path = write(tmp_path, "nosha.bin", make_image(append_sha=False))
    info = inspect_image(path)
    assert info.hash_appended is False
    assert info.size == info.pad_end


def test_appended_bytes_are_rejected_like_the_device(tmp_path):
    # This is the failure mode that matters: gluing a banner or metadata block
    # onto the image makes CrossPoint's flashFromSdPath fail with BAD_SIZE.
    path = write(tmp_path, "trailing.bin", make_image() + b"\n# installer notes\n")
    with pytest.raises(ImageError, match="byte-exact"):
        inspect_image(path)


def test_bad_magic_rejected(tmp_path):
    data = bytearray(make_image())
    data[0] = 0x00
    with pytest.raises(ImageError, match="magic"):
        inspect_image(write(tmp_path, "magic.bin", bytes(data)))


def test_corrupted_segment_data_fails_checksum(tmp_path):
    data = bytearray(make_image(append_sha=False))
    data[32] ^= 0xFF
    with pytest.raises(ImageError, match="checksum"):
        inspect_image(write(tmp_path, "cksum.bin", bytes(data)))


def test_corrupted_segment_with_sha_fails_sha(tmp_path):
    data = bytearray(make_image(append_sha=True))
    data[32] ^= 0xFF
    with pytest.raises(ImageError, match="SHA256|checksum"):
        inspect_image(write(tmp_path, "sha.bin", bytes(data)))


def test_truncated_image_rejected(tmp_path):
    data = make_image()[:-40]
    with pytest.raises(ImageError):
        inspect_image(write(tmp_path, "trunc.bin", data))


def test_segment_overrun_rejected(tmp_path):
    data = bytearray(make_image())
    # Claim the first segment is far longer than the file.
    struct.pack_into("<I", data, 24 + 4, 0x7FFFFFFF)
    with pytest.raises(ImageError, match="overruns"):
        inspect_image(write(tmp_path, "overrun.bin", bytes(data)))


def test_wrong_chip_is_not_x3_flashable(tmp_path):
    path = write(tmp_path, "s3.bin", make_image(chip_id=0x0009))
    info = inspect_image(path)
    with pytest.raises(ImageError, match="ESP32-C3"):
        assert_x3_flashable(info)


def test_too_large_for_app_slot_rejected():
    class FakeInfo:
        chip_id = 5
        size = 0x640001
        chip_name = "ESP32-C3"

    with pytest.raises(ImageError, match="TOO_LARGE"):
        assert_x3_flashable(FakeInfo())


def test_too_small_rejected():
    class FakeInfo:
        chip_id = 5
        size = 1024
        chip_name = "ESP32-C3"

    with pytest.raises(ImageError, match="TOO_SMALL"):
        assert_x3_flashable(FakeInfo())


def test_manifest_pins_a_plausible_x3_asset():
    with open(os.path.join(ROOT, "manifest.json"), encoding="utf-8") as fh:
        manifest = json.load(fh)
    fw = manifest["firmware"]
    dev = manifest["device"]
    assert fw["version"] == "2.1.0rc"
    assert fw["upstream_asset"] == "crosspoint-2.1.0rc-x3-x4.bin"
    assert fw["upstream_asset"].endswith("-x3-x4.bin")
    assert len(fw["upstream_asset_sha256"]) == 64
    assert int(fw["upstream_asset_bytes"]) > 1024 * 1024
    assert dev["esp_image_chip_id"] == 5
    assert dev["sd_update_filename"] == "update.bin"
    assert int(dev["max_app_image_bytes"]) == 0x640000
    assert fw["upstream_asset_url"].endswith(fw["upstream_asset"])


def test_build_from_local_input_produces_byte_exact_payload(tmp_path, monkeypatch):
    """End-to-end build using a fake upstream payload pinned by a temp manifest."""
    import build_sd_installer as b

    payload = make_image(segments=((0x3C000020, b"\x01" * 70000),))
    src = write(tmp_path, "crosspoint-2.1.0rc-x3-x4.bin", payload)

    with open(os.path.join(ROOT, "manifest.json"), encoding="utf-8") as fh:
        manifest = json.load(fh)
    manifest["firmware"]["upstream_asset_bytes"] = len(payload)
    manifest["firmware"]["upstream_asset_sha256"] = hashlib.sha256(payload).hexdigest()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    outdir = tmp_path / "dist"
    rc = b.main([
        "--input", src,
        "--outdir", str(outdir),
        "--manifest", str(manifest_path),
    ])
    assert rc == 0

    update_bin = outdir / "update.bin"
    assert update_bin.read_bytes() == payload, "installer must be byte-exact"
    assert (outdir / "crosspoint-2.1.0rc-x3-sd-installer.bin").read_bytes() == payload
    assert sha256_file(str(update_bin)) == hashlib.sha256(payload).hexdigest()

    import zipfile

    with zipfile.ZipFile(outdir / "crosspoint-2.1.0rc-x3-sd-installer.zip") as zf:
        assert zf.namelist()[0] == "update.bin"
        assert zf.read("update.bin") == payload

    sums = (outdir / "SHA256SUMS").read_text(encoding="utf-8")
    assert "update.bin" in sums
    build_info = json.loads((outdir / "build-info.json").read_text(encoding="utf-8"))
    assert build_info["update_bin_sha256"] == hashlib.sha256(payload).hexdigest()


def test_build_refuses_digest_mismatch(tmp_path):
    import build_sd_installer as b

    payload = make_image()
    src = write(tmp_path, "bogus.bin", payload + b"\x00")  # wrong bytes/size

    with open(os.path.join(ROOT, "manifest.json"), encoding="utf-8") as fh:
        manifest = json.load(fh)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    outdir = tmp_path / "dist"
    rc = b.main(["--input", src, "--outdir", str(outdir), "--manifest", str(manifest_path)])
    assert rc == 1
    assert not (outdir / "update.bin").exists(), "must not emit a bad installer"


def test_build_refuses_non_c3_image(tmp_path):
    import build_sd_installer as b

    payload = make_image(chip_id=0x0009)  # ESP32-S3 (X4 Pro family)
    src = write(tmp_path, "s3.bin", payload)

    with open(os.path.join(ROOT, "manifest.json"), encoding="utf-8") as fh:
        manifest = json.load(fh)
    manifest["firmware"]["upstream_asset_bytes"] = len(payload)
    manifest["firmware"]["upstream_asset_sha256"] = hashlib.sha256(payload).hexdigest()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    outdir = tmp_path / "dist"
    rc = b.main(["--input", src, "--outdir", str(outdir), "--manifest", str(manifest_path)])
    assert rc == 1
    assert not (outdir / "update.bin").exists()
