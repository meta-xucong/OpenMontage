"""Focused offline contracts for OpenMontage's composition runtimes."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from tools.video.hyperframes_compose import HyperFramesCompose
from tools.video.video_compose import VideoCompose


def test_runtime_mismatch_is_rejected_before_render(tmp_path, monkeypatch):
    tool = VideoCompose()
    monkeypatch.setattr(tool, "_render_via_hyperframes",
                        lambda *_args: (_ for _ in ()).throw(AssertionError("render ran")))
    result = tool.execute({
        "operation": "render",
        "edit_decisions": {"version": "1.0", "cuts": [], "render_runtime": "hyperframes"},
        "proposal_packet": {"production_plan": {"render_runtime": "remotion"}},
        "asset_manifest": {"assets": []}, "output_path": str(tmp_path / "out.mp4"),
    })
    assert not result.success
    assert "differs from the approved proposal" in (result.error or "")


@pytest.mark.parametrize("runtime", ["missing", "unknown"])
def test_render_runtime_is_mandatory_and_supported(tmp_path, runtime):
    edit = {"version": "1.0", "cuts": [], "renderer_family": "explainer-data"}
    if runtime == "unknown":
        edit["render_runtime"] = "made-up"
    result = VideoCompose().execute({
        "operation": "render", "edit_decisions": edit, "asset_manifest": {"assets": []},
        "output_path": str(tmp_path / "out.mp4"),
    })
    assert not result.success
    assert "render_runtime" in (result.error or "")


def test_locked_remotion_unavailable_does_not_fall_back(tmp_path, monkeypatch):
    tool = VideoCompose()
    monkeypatch.setattr(tool, "_remotion_available", lambda: False)
    monkeypatch.setattr(tool, "_pre_compose_validation", lambda *a: None)
    for method in ("_compose", "_render_via_ffmpeg", "_remotion_render"):
        monkeypatch.setattr(tool, method, lambda *a, **kw: pytest.fail("unexpected rendering"))
    result = tool.execute({
        "operation": "render", "output_path": str(tmp_path / "out.mp4"),
        "edit_decisions": {
            "render_runtime": "remotion", "renderer_family": "cinematic-trailer",
            "cuts": [{"id": "clip", "source": "video", "in_seconds": 0, "out_seconds": 10.125}],
        },
        "asset_manifest": {"assets": [{"id": "video", "path": "source.mp4"}]},
        "proposal_packet": {"production_plan": {"render_runtime": "remotion"}},
    })
    assert not result.success
    assert "no fallback was attempted" in result.error


@pytest.mark.parametrize("bad_probe", [{}, {"resolution": "832x480"}, {"fps": 30}, {"has_audio": True}])
def test_exact_muted_remotion_export_contract(tmp_path, monkeypatch, bad_probe):
    tool = VideoCompose()
    output = tmp_path / "out.mp4"
    monkeypatch.setattr(tool, "_remotion_available", lambda: True)
    monkeypatch.setattr(tool, "_pre_compose_validation", lambda *a: None)
    monkeypatch.setattr("tools.video.video_compose.shutil.which", lambda _: "npx")
    monkeypatch.setattr(tool, "_stage_remotion_media", lambda *a: 0)
    technical = {"resolution": "854x480", "fps": 24, "has_audio": False, "issues": [], **bad_probe}
    if not technical["has_audio"]:
        technical["issues"].append("No audio stream in output")
    monkeypatch.setattr(tool, "_run_final_review", lambda *a, **kw: {
        "status": "pass", "checks": {"technical_probe": technical}, "issues_found": list(technical["issues"]),
    })

    def fake_run(cmd, **kwargs):
        assert cmd[:3] == ["npx", "remotion", "render"]
        assert "--muted" in cmd
        props_path = Path(next(arg.split("=", 1)[1] for arg in cmd if arg.startswith("--props=")))
        props = json.loads(props_path.read_text(encoding="utf-8"))
        assert props["composeTarget"] == {"width": 854, "height": 480, "fps": 24}
        assert props["scenes"][0]["durationSeconds"] == 10.125
        assert props["scenes"][0]["preserveSourceLook"] is True
        assert props["scenes"][0]["fps"] == 24
        output.write_bytes(b"mocked render")

    monkeypatch.setattr(tool, "run_command", fake_run)
    result = tool.execute({
        "operation": "render", "output_path": str(output), "omit_audio": True,
        "edit_decisions": {
            "render_runtime": "remotion", "renderer_family": "cinematic-trailer",
            "metadata": {"compose_target": {"width": 854, "height": 480, "fps": 24}},
            "cuts": [{"id": "clip", "source": "video", "in_seconds": 0, "out_seconds": 10.125,
                      "preserve_source_look": True, "source_fps": 24}],
        },
        "asset_manifest": {"assets": [{"id": "video", "path": "source.mp4"}]},
        "proposal_packet": {"production_plan": {"render_runtime": "remotion"}},
    })
    assert result.success is (not bad_probe), result.error
    assert result.data["final_review_status"] == ("revise" if bad_probe else "pass")
    assert "No audio stream in output" not in result.data["final_review"]["issues_found"]


def test_final_review_fails_closed_when_ffprobe_is_missing(tmp_path, monkeypatch):
    output = tmp_path / "out.mp4"
    output.write_bytes(b"not media")
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_k: (_ for _ in ()).throw(FileNotFoundError("ffprobe")))
    review = VideoCompose()._run_final_review(output)
    assert review["status"] == "fail"
    assert review["recommended_action"] == "re_render"
    assert any("ffprobe not found" in issue for issue in review["issues_found"])


def test_final_review_fails_closed_when_frames_cannot_be_extracted(tmp_path, monkeypatch):
    output = tmp_path / "out.mp4"
    output.write_bytes(b"video")
    calls = []

    def fake_run(cmd, **_kwargs):
        calls.append(cmd[0])
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({
                "format": {"duration": "4.0", "size": "12000"},
                "streams": [{"codec_type": "video", "width": 640, "height": 360,
                             "r_frame_rate": "30/1"}, {"codec_type": "audio"}],
            }), stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="missing ffmpeg")

    monkeypatch.setattr(subprocess, "run", fake_run)
    review = VideoCompose()._run_final_review(output)
    assert review["status"] == "revise"
    assert review["recommended_action"] == "re_render"
    assert review["checks"]["visual_spotcheck"]["frames_sampled"] == 0
    assert "ffprobe" in calls and "ffmpeg" in calls


def test_final_review_fails_closed_when_audio_measurements_are_missing(tmp_path, monkeypatch):
    output = tmp_path / "out.mp4"

    def fake_run(cmd, **_kwargs):
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({
                "format": {"duration": "4.0", "size": "12000"},
                "streams": [{"codec_type": "video", "width": 640, "height": 360,
                             "r_frame_rate": "30/1"}, {"codec_type": "audio"}],
            }), stderr="")
        if "-show_streams" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout='{"streams": []}', stderr="")
        if "volumedetect" in cmd:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="failure")
        Path(cmd[-1]).write_bytes(b"sample frame" * 300)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    review = VideoCompose()._run_final_review(output)
    assert review["status"] == "revise"
    assert review["recommended_action"] == "re_render"
    assert any("Audio analysis failed" in issue for issue in review["issues_found"])


def test_final_review_runtime_swap_is_detected(tmp_path, monkeypatch):
    output = tmp_path / "out.mp4"
    output.write_bytes(b"media")
    def fake_run(cmd, **_kwargs):
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({
                "format": {"duration": "4.0", "size": "12000"},
                "streams": [{"codec_type": "video", "width": 640, "height": 360,
                             "r_frame_rate": "30/1"}, {"codec_type": "audio"}],
            }), stderr="")
        if "volumedetect" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="mean_volume: -20 dB\nmax_volume: -3 dB")
        if "-show_streams" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout='{"streams": []}', stderr="")
        Path(cmd[-1]).write_bytes(b"sample frame" * 300)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    monkeypatch.setattr(subprocess, "run", fake_run)
    review = VideoCompose()._run_final_review(output,
        {"render_runtime": "hyperframes", "cuts": []},
        {"production_plan": {"render_runtime": "remotion"}})
    pp = review["checks"]["promise_preservation"]
    assert review["status"] == "revise"
    assert pp["runtime_swap_detected"] is True


def test_platform_default_codec_matches_native_ffmpeg():
    expected = "libopenh264" if os.name == "nt" else "libx264"
    assert VideoCompose().input_schema["properties"]["codec"]["default"] == expected


def test_hyperframes_info_declares_runtime():
    info = VideoCompose().get_info()
    assert "render_engines" in info and "hyperframes" in info["render_engines"]
    assert info["render_engines"] == info["render_runtimes"]


def test_hyperframes_tool_reports_capabilities():
    info = HyperFramesCompose().get_info()
    assert isinstance(info, dict)


@pytest.mark.parametrize("has_audio,subtitle_enabled,subtitle_exit,expected", [
    (False, False, 0, "pass"),
    (True, False, 0, "pass"),
    (True, False, 1, "pass"),
    (True, True, 1, "revise"),
])
def test_final_review_preserves_valid_media_cases(
    tmp_path, monkeypatch, has_audio, subtitle_enabled, subtitle_exit, expected
):
    output = tmp_path / "valid.mp4"
    output.write_bytes(b"video")

    def fake_run(cmd, **_kwargs):
        if cmd[0] == "ffprobe":
            if "-select_streams" in cmd:
                return subprocess.CompletedProcess(cmd, subtitle_exit,
                    stdout='{"streams": []}', stderr="")
            streams = [{"codec_type": "video", "width": 640, "height": 360,
                        "r_frame_rate": "30/1"}]
            if has_audio:
                streams.append({"codec_type": "audio"})
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({
                "format": {"duration": "4", "size": "12000"}, "streams": streams,
            }), stderr="")
        if "volumedetect" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="",
                stderr="mean_volume: 0.0 dB\nmax_volume: -3 dB")
        Path(cmd[-1]).write_bytes(b"frame" * 600)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    subtitle_source = tmp_path / "subtitles.srt"
    subtitle_source.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
    review = VideoCompose()._run_final_review(output, {"subtitles": {
        "enabled": subtitle_enabled, "source": str(subtitle_source),
    }})
    assert review["status"] == expected
    if subtitle_enabled and subtitle_exit:
        assert review["checks"]["subtitle_check"]["issues"] == [
            "Subtitle probe failed with exit code 1"
        ]
    assert review["checks"]["visual_spotcheck"]["frames_sampled"] == 4
    if has_audio:
        assert review["checks"]["audio_spotcheck"]["mean_volume_db"] == 0.0


def test_final_review_audio_probe_failure_is_not_pass(tmp_path, monkeypatch):
    output = tmp_path / "out.mp4"
    output.write_bytes(b"synthetic video")

    def fake_run(cmd, **_kwargs):
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({
                "format": {"duration": "4.0", "size": "12000"},
                "streams": [{"codec_type": "video", "width": 640, "height": 360,
                             "r_frame_rate": "30/1"}, {"codec_type": "audio"}],
            }), stderr="")
        if "volumedetect" in cmd:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="volumedetect failed")
        if "-show_streams" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout='{"streams": []}', stderr="")
        Path(cmd[-1]).write_bytes(b"frame sample")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    review = VideoCompose()._run_final_review(output)
    assert review["status"] == "revise"
    assert review["recommended_action"] == "re_render"
    assert any("Audio analysis failed" in issue for issue in review["issues_found"])
