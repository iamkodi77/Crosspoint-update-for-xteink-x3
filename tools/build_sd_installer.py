#!/usr/bin/env python3
"""Build the CrossPoint Xteink X3 SD-card installer image.

The installer is deliberately dumb: ``/update.bin`` on an SD card *is* the
CrossPoint application image. Both the Xteink OEM bootloader and CrossPoint's
own "SD Card Firmware Update" path validate that file end-to-end (magic,
chip_id, segment table, XOR checksum, appended SHA256) and refuse anything with
extra bytes, so a correct installer is a byte-for-byte copy of the upstream
``crosspoint-<version>-x3-x4.bin`` release asset.

This script:

  1. fetches that asset from the pinned GitHub release URL (or accepts a local
     copy via ``--input``),
  2. verifies the pinned size and SHA-256,
  3. re-validates the ESP32 image structure exactly the way the device does,
  4. refuses to emit anything unless the chip is ESP32-C3 and it fits the app
     slot, then
  5. writes ``update.bin`` (the SD-card payload) plus ``crosspoint-...bin``
     (a clearly named copy of the same bytes), a ``.zip`` bundle for the card
     root, ``SHA256SUMS``, and a README.

Nothing is ever appended to the image. Exit code is non-zero on any mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from esp32_image import (  # noqa: E402
    ImageError,
    X3_APP_SLOTS,
    assert_x3_flashable,
    inspect_image,
    sha256_file,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MANIFEST = os.path.join(ROOT, "manifest.json")
CHUNK = 1024 * 1024


class BuildError(Exception):
    pass


def log(msg: str) -> None:
    print(f"[sd-installer] {msg}", flush=True)


def load_manifest(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    fw = manifest["firmware"]
    for key in ("upstream_asset_url", "upstream_asset_sha256", "upstream_asset_bytes"):
        if key not in fw:
            raise BuildError(f"manifest is missing firmware.{key}")
    return manifest


def download(url: str, dest: str, expected_bytes: int) -> None:
    """Download ``url`` to ``dest``, streaming and hashing as we go."""
    log(f"downloading {url}")
    request = urllib.request.Request(
        url, headers={"User-Agent": "crosspoint-x3-sd-installer/1.0"}
    )
    digest = hashlib.sha256()
    written = 0
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            total = response.headers.get("Content-Length")
            if total is not None and int(total) != expected_bytes:
                raise BuildError(
                    f"upstream Content-Length {total} != pinned {expected_bytes}"
                )
            with open(dest, "wb") as out:
                while True:
                    chunk = response.read(CHUNK)
                    if not chunk:
                        break
                    out.write(chunk)
                    digest.update(chunk)
                    written += len(chunk)
    except urllib.error.HTTPError as exc:
        raise BuildError(f"download failed: HTTP {exc.code} for {url}") from exc
    except urllib.error.URLError as exc:
        raise BuildError(
            f"download failed: {exc.reason}. The GitHub release CDN "
            "(release-assets.githubusercontent.com) must be reachable. Run this "
            "build in GitHub Actions (Actions -> Build X3 SD installer), or pass "
            "--input with a copy of the release .bin you downloaded yourself."
        ) from exc

    if written != expected_bytes:
        raise BuildError(f"downloaded {written} bytes, expected {expected_bytes}")

    actual = digest.hexdigest()
    log(f"downloaded {written} bytes, sha256 {actual}")


def write_readme(path: str, manifest: dict, info) -> None:
    dev = manifest["device"]
    fw = manifest["firmware"]
    text = f"""CrossPoint {fw['version']} - Xteink X3 SD-card installer
================================================================

This folder installs (or switches to) CrossPoint {fw['version']} on a Xteink X3,
straight from a microSD card. No computer flashing tools and no USB-unlock
needed.

SD card payload
---------------
    update.bin                      <- copy THIS to the root of the card

`update.bin` must sit at the top level of the card (not inside a folder) and
must be named exactly `update.bin`. It is a byte-exact copy of the upstream
CrossPoint {fw['version']} image for Xteink X3/X4; the device validates the
whole file before it writes anything.

Install / update / switch to {fw['version']}
--------------------------------------------
1. Format a microSD card as FAT32 (any size; the card only carries the image).
2. Copy `update.bin` to the root of the card.
3. Insert the card into the X3.
4. Plug USB-C in for power (a charger is fine; a data connection is not
   needed), then hold the Power button and the top-left (Up) button together
   until the device starts.

   The OEM bootloader finds `/update.bin` and flashes CrossPoint into the next
   OTA slot, then boots it. This does not enable or change USB flashing.

From a running CrossPoint / CrossInk build
------------------------------------------
If the device already runs CrossPoint (or a fork with the SD update screen):
copy `update.bin` to the card, open
Settings -> System -> SD Card Firmware Update, pick the file and confirm.
The device restarts when it is done.

What this does and does not do
------------------------------
* Works on locked (USB-flashing-disabled) X3 units, because the OEM bootloader
  performs the flash.
* Keeps your SD card contents: the card is only read.
* Does not change the partition layout. It writes an application image into the
  CrossPoint OTA layout (app0 @ 0x{dev['partition_table']['app0']['offset'][2:]} /
  app1 @ 0x{dev['partition_table']['app1']['offset'][2:]}, {int(dev['max_app_image_bytes']) // 1024} KiB each).
* Does not downgrade the bootloader or touch NVS, so settings stay put.

Going back
----------
Keep a stock Xteink X3 `update.bin` on a card as your rollback: put that file at
the card root and use the same Power + top-left button boot. Once CrossPoint is
installed you can also use Settings -> System -> SD Card Firmware Update with
the stock image.

Verify before you flash
-----------------------
    update.bin  {info.size} bytes
    sha256      {info.sha256}

Check it on your computer:

    Windows : certutil -hashfile update.bin SHA256
    macOS   : shasum -a 256 update.bin
    Linux   : sha256sum -c SHA256SUMS

A mismatch means the copy is corrupt - copy the file again and do not flash it.

Details
-------
    firmware     CrossPoint {fw['version']} ({fw['channel']})
    source       {fw['upstream_asset_url']}
    upstream     {fw['upstream_asset_sha256']}
    device       {dev['name']} / {dev['mcu']} (ESP32 chip_id {info.chip_id})
    segments     {info.segment_count}, entry 0x{info.entry_addr:08X}
    license      {fw['license']}

CrossPoint is community firmware. Flashing unofficial images can brick a
device; this image is verified against the upstream release digest above.
"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def build(args: argparse.Namespace) -> dict:
    manifest = load_manifest(args.manifest)
    fw = manifest["firmware"]
    dev = manifest["device"]
    basename = manifest["output"]["basename"]
    expected_sha = fw["upstream_asset_sha256"].lower()
    expected_bytes = int(fw["upstream_asset_bytes"])

    os.makedirs(args.outdir, exist_ok=True)
    workdir = tempfile.mkdtemp(prefix="cp-x3-sd-")
    try:
        source = args.input
        if source is None:
            source = os.path.join(workdir, fw["upstream_asset"])
            download(fw["upstream_asset_url"], source, expected_bytes)
        else:
            log(f"using local input {source}")

        actual_sha = sha256_file(source)
        actual_bytes = os.path.getsize(source)
        if actual_bytes != expected_bytes or actual_sha != expected_sha:
            raise BuildError(
                "input does not match the pinned upstream asset:\n"
                f"  expected {expected_bytes} bytes / {expected_sha}\n"
                f"  actual   {actual_bytes} bytes / {actual_sha}\n"
                "Refusing to build an installer the device may reject."
            )

        # Device-side validation, before anything is written to the output dir.
        info = inspect_image(source)
        assert_x3_flashable(info, partition_size=int(dev["max_app_image_bytes"]))
        log(f"image OK: {info.chip_name}, {info.size} bytes, "
            f"{info.segment_count} segments, sha256 trailer "
            f"{'verified' if info.hash_appended else 'absent'}")

        update_bin = os.path.join(args.outdir, dev["sd_update_filename"])
        named_bin = os.path.join(args.outdir, f"{basename}.bin")
        readme = os.path.join(args.outdir, "README.txt")
        sums = os.path.join(args.outdir, "SHA256SUMS")
        bundle = os.path.join(args.outdir, f"{basename}.zip")

        # Byte-exact copies: no trailer, no header edits, nothing appended.
        shutil.copyfile(source, update_bin)
        shutil.copyfile(source, named_bin)
        write_readme(readme, manifest, info)

        written = sorted(
            name for name in os.listdir(args.outdir) if name != "SHA256SUMS"
        )
        with open(sums, "w", encoding="utf-8") as fh:
            for name in written:
                fh.write(f"{sha256_file(os.path.join(args.outdir, name))}  {name}\n")

        build_info = {
            "installer": basename,
            "device": dev["name"],
            "chip": info.chip_name,
            "chip_id": info.chip_id,
            "firmware": fw["version"],
            "upstream_asset": fw["upstream_asset"],
            "upstream_sha256": expected_sha,
            "update_bin_sha256": info.sha256,
            "update_bin_bytes": info.size,
            "segments": info.segment_count,
            "entry_addr": f"0x{info.entry_addr:08X}",
            "sha256_trailer": info.hash_appended,
            "checksum": f"0x{info.stored_checksum:02X}",
            "built_utc": __import__("datetime").datetime.now(
                __import__("datetime").timezone.utc
            ).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        build_info_path = os.path.join(args.outdir, "build-info.json")
        with open(build_info_path, "w", encoding="utf-8") as fh:
            json.dump(build_info, fh, indent=2, sort_keys=True)
            fh.write("\n")

        # Zip bundle: update.bin at the archive root, ready to extract onto a card.
        with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=6) as zf:
            zf.write(update_bin, dev["sd_update_filename"])
            zf.write(readme, "README.txt")
            zf.write(build_info_path, "build-info.json")

        # Confirm the copy on disk is still bit-identical after writing.
        if sha256_file(update_bin) != expected_sha:
            raise BuildError("written update.bin does not match the upstream digest")

        log(f"wrote {update_bin}")
        log(f"wrote {named_bin}")
        log(f"wrote {readme}")
        log(f"wrote {sums}")
        log(f"wrote {bundle}")
        log(f"wrote {build_info_path}")
        return build_info
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", help="local copy of the upstream release .bin "
                                        "(skips the download)")
    parser.add_argument("--outdir", default=os.path.join(ROOT, "dist"),
                        help="output directory (default: dist/)")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST,
                        help="path to manifest.json")
    parser.add_argument("--print-info", action="store_true",
                        help="only validate the input image and print its structure")
    args = parser.parse_args(argv)

    try:
        if args.print_info and args.input:
            info = inspect_image(args.input)
            print(info.describe())
            return 0
        build_info = build(args)
    except (BuildError, ImageError) as exc:
        print(f"[sd-installer] ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(build_info, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
