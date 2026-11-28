"""Phase 2 acceptance gate for captures from the native SSILVB mod."""

import argparse
import csv
import json
from pathlib import Path
import re
import sys
import struct

import numpy as np
import png

SIZE = (2560, 1440)
STILLS = [range(24, 64), range(88, 128)]
PAN = range(128, 136)
REFERENCES = [range(136 + i * 64 + 32, 136 + (i + 1) * 64) for i in range(8)]
FRAMES = [f for group in [*STILLS, PAN, *REFERENCES] for f in group]
# Measurement units are linear GI radiance, before display transfer and compositing.
FLICKER_LIMIT = 0.005
NOISE_LIMIT = 0.025
GHOST_LIMIT = 0.065


def read_image(directory, frame, plane):
    path = directory / f"{frame:04d}-{plane}.png"
    with path.open("rb") as stream:
        w, h, rows, meta = png.Reader(file=stream).read()
        bits = 8 if plane == "final" else 16
        if meta["bitdepth"] != bits or meta["planes"] != 3:
            raise ValueError(f"Wrong pixel format in {path}")
        if (w, h) != SIZE and not (plane == "raw" and (w, h) == (1280, 720)):
            raise ValueError(f"Wrong dimensions {w}x{h} in {path}")
        dtype = "u1" if bits == 8 else "u2"
        a = np.empty((h, w, 3), dtype)
        for i, row in enumerate(rows):
            a[i] = np.asarray(row).reshape(w, 3)
    return a if bits == 8 else a.astype("f4") * (4 / 65535)


def rows(directory, name, convert):
    result = {}
    with (directory / name).open() as f:
        for row in csv.reader(f):
            index, value = row
            frame = int(index)
            if frame in result:
                raise ValueError(f"Duplicate frame {index} in {name}")
            result[frame] = convert(value)
    if set(result) != set(FRAMES):
        raise ValueError(f"Incomplete frame set in {name}")
    return result


def reference(directory, frames, phases):
    total = np.zeros((SIZE[1], SIZE[0], 3), np.float32)
    counts = np.zeros((2, 2), np.int32)
    offsets = [(0, 0), (1, 1), (0, 1), (1, 0)]  # y,x
    for f in frames:
        sample = read_image(directory, f, "raw")
        if sample.shape == total.shape:
            total += sample
            counts += 1
        else:
            y, x = offsets[phases[f]]
            total[y::2, x::2] += sample
            counts[y, x] += 1
    if (counts < 4).any():
        raise ValueError("Missing half-resolution jitter phases")
    for y, x in offsets:
        total[y::2, x::2] /= counts[y, x]
    return total


def verify_timing_capture(visual, timing):
    if not (timing / "complete").is_file():
        raise ValueError("Profiling capture has no completion marker")
    for capture in (visual, timing):
        config = json.loads((capture / "settings.json").read_text())
        if (
            not {"slot", "quality", "save_sha256", "mods"} <= config.keys()
            or not config["mods"]
        ):
            raise ValueError(f"Incomplete capture settings in {capture}")
        if capture == visual:
            expected = config
        elif config != expected:
            raise ValueError(
                "Visual and timing runs used different save, slot, quality or mods"
            )
    for name in ("camera.txt", "device.txt"):
        if (visual / name).read_bytes() != (timing / name).read_bytes():
            raise ValueError(f"Visual and timing captures differ in {name}")
    for frame in FRAMES:
        with (timing / f"{frame:04d}-final.png").open("rb") as image:
            h = image.read(24)
        if (
            len(h) != 24
            or h[:16] != bytes.fromhex("89504E470D0A1A0A0000000D49484452")
            or struct.unpack(">II", h[16:24]) != SIZE
        ):
            raise ValueError(f"Timing frame {frame} is not a 2560x1440 PNG")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--timing-from", type=Path, help="Matched profiling run for the GPU timing row"
    )
    args = parser.parse_args()
    directory = args.directory
    results = []

    def check(name, value, limit):
        results.append(
            (
                name,
                f"{value:.5f}",
                f"< {limit:g}",
                bool(np.isfinite(value) and value < limit),
            )
        )

    try:
        if not (directory / "complete").is_file():
            raise ValueError("Capture has no completion marker")
        adapter = (directory / "device.txt").read_text()
        target = adapter.startswith("Vulkan\n") and bool(
            re.search(r"9070\s*XT", adapter, re.I)
        )
        results.append(
            ("Target GPU", adapter.splitlines()[1], "RX 9070 XT / Vulkan", target)
        )
        phases = rows(directory, "phase.csv", int)
        if any(p not in range(4) for p in phases.values()):
            raise ValueError("Invalid jitter phase")
        try:
            timing = args.timing_from or directory
            if args.timing_from:
                verify_timing_capture(directory, timing)
            times = np.array(list(rows(timing, "gpu.csv", float).values()))
            if (times <= 0).any():
                raise ValueError("Nonpositive timestamp delta")
            check("GPU time p95 (ms), 2560x1440", np.percentile(times, 95), 2.0)
        except (OSError, ValueError) as e:
            results.append(
                ("GPU time p95", str(e), "complete timestamp queries", False)
            )
        flicker, noise = [], []
        for group in STILLS:
            # Disjoint test and reference frames. Reassemble raw jittered samples at native pixels.
            ref = reference(directory, list(group)[-24:], phases)
            if ref.max() < 0.01:
                raise ValueError("Missing GI signal in still reference")
            prev = None
            for f in list(group)[:16]:
                gi = read_image(directory, f, "gi")
                if prev is not None:
                    flicker.append(np.mean(np.abs(gi - prev)))
                noise.append(np.sqrt(np.mean((gi - ref) ** 2)))
                prev = gi
        check("Still flicker, worst frame MAE", max(flicker), FLICKER_LIMIT)
        check("Still noise, worst frame RMSE", max(noise), NOISE_LIMIT)
        previous = ref  # last stationary pose before the pan
        errors = []
        for f, group in zip(PAN, REFERENCES):
            current = reference(directory, group, phases)
            delta = np.max(np.abs(current - previous), axis=2)
            edges = delta > max(0.003, np.percentile(delta, 90))
            if edges.sum() < 128:
                raise ValueError(f"Insufficient changing GI at pan pose {f}")
            # An old-pose trail shifts the pan image toward the previous pose's reference.
            direction = (previous - current)[edges]
            difference = (read_image(directory, f, "gi") - current)[edges]
            trail = np.sum(difference * direction, axis=1) / np.maximum(
                np.linalg.norm(direction, axis=1), 1e-7
            )
            errors.append(np.percentile(np.maximum(trail, 0), 95))
            previous = current
        check("Pan trail, worst pose p95", max(errors), GHOST_LIMIT)
        for f in FRAMES:
            # Decode to check integrity as well as presence of final scene captures.
            read_image(directory, f, "final")
    except (OSError, ValueError, IndexError, png.Error) as e:
        results.append(("Capture integrity", str(e), "complete capture", False))
    print(f"{'Metric':35} {'Observed':30} {'Required':27} Result")
    for name, value, limit, passed in results:
        print(f"{name:35} {value:30} {limit:27} {'PASS' if passed else 'FAIL'}")
    return 0 if results and all(r[-1] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
