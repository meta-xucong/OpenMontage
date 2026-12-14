"""OpenMontage adapter for the existing single-GPU local workflow.

Qwen4 is the local planning model served by Ollama. Qwen-Image 2.1 and
MiniMax H3 share the existing ComfyUI instance. Both subprocesses already
enter vram_scheduler/gpu_coordination, so only one model family can occupy VRAM.
"""
from __future__ import annotations
import os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = Path.home() / ".dsh" / "skills" / "local-video-workflow" / "scripts"
PYTHON = sys.executable

def _env():
    e = os.environ.copy()
    e.setdefault("COMFYUI_URL", "http://127.0.0.1:8188")
    e.setdefault("OLLAMA_URL", "http://127.0.0.1:11434")
    e.setdefault("OLLAMA_MODEL", "qwen4-uncensored:latest")
    e.setdefault("COMFYUI_DIR", r"D:\Comfy-Desktop\ComfyUI-Installs\ComfyUI (1)\ComfyUI")
    e.setdefault("COMFYUI_INPUT", e["COMFYUI_DIR"] + r"\input")
    e.setdefault("COMFYUI_OUTPUT", e["COMFYUI_DIR"] + r"\output")
    return e

def run_image(prompt: str, **kwargs):
    args = [PYTHON, str(SCRIPTS / "qwen_img_run.py"), "--prompt", prompt]
    for key, flag in (("width","--width"),("height","--height"),("steps","--steps"),("cfg","--cfg"),("seed","--seed"),("prefix","--prefix"),("negative","--negative")):
        if kwargs.get(key) is not None: args += [flag, str(kwargs[key])]
    return subprocess.run(args, env=_env(), cwd=ROOT, text=True, check=False)

def run_video(prompt: str, **kwargs):
    args = [PYTHON, str(SCRIPTS / "h3_run.py"), "--prompt", prompt]
    for key, flag in (("width","--width"),("height","--height"),("steps","--steps"),("length","--length"),("seed","--seed"),("prefix","--prefix"),("negative","--negative")):
        if kwargs.get(key) is not None: args += [flag, str(kwargs[key])]
    return subprocess.run(args, env=_env(), cwd=ROOT, text=True, check=False)

def status():
    return subprocess.run([PYTHON, str(SCRIPTS / "vram_scheduler.py"), "status"], env=_env(), cwd=ROOT, text=True, check=False)

if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="kind",required=True)
    for kind in ("image","video"):
        s=sub.add_parser(kind); s.add_argument("prompt")
    sub.add_parser("status"); a=p.parse_args()
    if a.kind=="image": raise SystemExit(run_image(a.prompt).returncode)
    if a.kind=="video": raise SystemExit(run_video(a.prompt).returncode)
    raise SystemExit(status().returncode)
