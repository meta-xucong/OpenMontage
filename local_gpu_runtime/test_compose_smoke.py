"""Exercise OpenMontage's FFmpeg and Remotion render routes using synthetic media."""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import zlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.video.video_compose import VideoCompose


class CpuCompose(VideoCompose):
    def run_command(self, cmd, **kwargs):
        if cmd[:3] == ["npx", "remotion", "render"]:
            cmd = [*cmd, "--gl=swiftshader"]
        print(subprocess.list2cmdline(cmd), flush=True)
        return super().run_command(cmd, **kwargs)


def run(*args: str) -> str:
    print(subprocess.list2cmdline(args), flush=True)
    return subprocess.check_output(args, text=True, timeout=60)


def write_wav(path: Path, frequency: float, duration: float) -> None:
    sample_rate = 48_000
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        frames = bytearray()
        for index in range(int(sample_rate * duration)):
            sample = int(9000 * math.sin(2 * math.pi * frequency * index / sample_rate))
            frames.extend(struct.pack("<h", sample))
        wav.writeframes(frames)


def png_chunk(kind: bytes, payload: bytes) -> bytes:
    body = kind + payload
    return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def write_test_video(ffmpeg: str, output: Path, color: str, frequency: float,
                     duration: float) -> None:
    """Create deterministic source clips without lavfi, using only still-image input."""
    width, height = 480, 270
    channels = {"red": (220, 25, 25), "blue": (25, 25, 220)}[color]
    scanlines = bytearray()
    for y in range(height):
        scanlines.append(0)
        for x in range(width):
            scanlines.extend((240, 240, 240) if x % 41 < 2 or y % 29 < 2 else channels)
    image = (b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0))
             + png_chunk(b"IDAT", zlib.compress(bytes(scanlines))) + png_chunk(b"IEND", b""))
    frame = output.with_name(output.stem + "-frame.png")
    audio = output.with_suffix(".wav")
    frame.write_bytes(image)
    write_wav(audio, frequency, duration)
    # Use MPEG-4 Part 2 for synthetic inputs independently of the render codec.
    run(ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-loop", "1", "-framerate", "30",
        "-i", str(frame), "-i", str(audio), "-t", str(duration), "-threads", "1",
        "-c:v", "mpeg4", "-q:v", "5", "-pix_fmt", "yuv420p", "-c:a", "aac", str(output))
    frame.unlink()
    audio.unlink()


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", type=Path, required=True, help="Installed Chromium executable")
    parser.add_argument("--codec", default="libx264", choices=("libx264", "libopenh264"))
    args = parser.parse_args()
    if not args.browser.is_file():
        parser.error(f"Browser not found: {args.browser}")
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        parser.error("FFmpeg and FFprobe must be on PATH")
    os.environ["npm_config_offline"] = "true"
    output = Path(tempfile.mkdtemp(prefix="compose-smoke-", dir=Path(__file__).resolve().parent))
    temp_dir = output / "tmp"
    temp_dir.mkdir()
    os.environ.update(TMPDIR=str(temp_dir), TEMP=str(temp_dir), TMP=str(temp_dir))
    print(f"Output directory: {output}", flush=True)
    manifest = {"version": "1.0", "assets": []}
    cuts = []
    for color, frequency in [("red", 330), ("blue", 550)]:
        clip_seconds = 2.0
        path = output / f"source-{color}.mp4"
        write_test_video(ffmpeg, path, color, frequency, clip_seconds)
        manifest["assets"].append({"id": color, "type": "video", "path": str(path),
                                   "source_tool": "ffmpeg", "scene_id": color})
        cuts.append({"id": color, "source": color, "in_seconds": 0, "out_seconds": 1.2})

    mix = output / "approved-mix.wav"
    write_wav(mix, 440, 2.4)

    renderer = CpuCompose()
    summary = {}
    for runtime in ("ffmpeg", "remotion"):
        route_dir = output / runtime
        route_dir.mkdir()
        target = route_dir / "smoke.mp4"
        result = renderer.execute({
            "operation": "render", "codec": args.codec,
            "edit_decisions": {
                "version": "1.0", "renderer_family": "cinematic-trailer", "render_runtime": runtime,
                "cuts": cuts, "metadata": {"target_duration_seconds": 2.4,
                                             "compose_target": {"width": 480, "height": 270}},
            },
            "asset_manifest": manifest,
            "proposal_packet": {"production_plan": {"render_runtime": runtime}},
            "output_path": str(target), "audio_path": str(mix),
            "remotion_browser_executable": str(args.browser.resolve()),
            "remotion_concurrency": 1, "remotion_timeout_ms": 60_000,
        })
        record = {"success": result.success, "error": result.error, "tool_data": result.data}
        if target.is_file():
            probe = json.loads(run(ffprobe, "-v", "error", "-show_streams", "-show_format",
                                   "-of", "json", str(target)))
            run(ffmpeg, "-v", "error", "-xerror", "-i", str(target), "-f", "null", "-")
            record["probe"] = probe
            duration = float(probe["format"]["duration"])
            tracks = {stream["codec_type"] for stream in probe["streams"]}
            review_status = (result.data or {}).get("final_review_status")
            route_recorded = runtime != "remotion" or (result.data or {}).get("operation") == "remotion_render"
            record["verified"] = (result.success and abs(duration - 2.4) <= 0.15
                                   and {"video", "audio"} <= tracks and route_recorded
                                   and review_status == "pass")
            print(f"{runtime}: {duration:.3f}s, tracks={sorted(tracks)}, final_review={review_status}", flush=True)
        else:
            record["verified"] = False
        if not record["verified"]:
            print(f"{runtime} failed verification: {result.error or result.data}", flush=True)
        summary[runtime] = record
    report = output / "report.json"
    report.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Report: {report}", flush=True)
    return 0 if all(record["verified"] for record in summary.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
