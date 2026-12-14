"""Run the installed local image and video workflows for the durable worker."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

SCRIPTS = Path.home() / ".dsh" / "skills" / "local-video-workflow" / "scripts"
OUTPUT_DIR = Path(r"D:\Comfy-Desktop\ComfyUI-Installs\ComfyUI (1)\ComfyUI\output")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
ARTIFACT_EXTS = {"image": {".png"}, "video": {".mp4"}}
COMMON = {"prompt", "negative", "width", "height", "steps", "seed", "sampler", "scheduler", "timeout", "prefix"}
POSE_TRANSFER_LORA = "VNCCS_QI2_PoseStudioV1.1.safetensors"
POSE_TRANSFER_PROMPT = (
    "Replace the pose of <image 2> with the pose of <image 1>. "
    "Keep the character, face, and exact outfit of <image 2> unchanged."
)
POSE_TRANSFER_FIELDS = {"pose_ref", "character_ref", "resolution", "lora_strength"}
FIELDS = {
    "image": COMMON | {"cfg", "init_image", "denoise", "unet", "clip", "vae", "mode"} | POSE_TRANSFER_FIELDS,
    "video": COMMON | {"length", "lora_strength", "model", "first_frame", "last_frame", "keyframes", "refs"},
}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
PREFIX = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def _image_path(value: object, field: str) -> str:
    if (not isinstance(value, str) or not value.strip()
            or any(ord(char) < 32 or char == '"' for char in value)):
        raise ValueError(f"{field} must be a local image path")
    path = Path(value)
    if path.suffix.lower() not in IMAGE_EXTS or path.drive.startswith("\\\\") or value.startswith(("//", "\\\\")):
        raise ValueError(f"{field} must be a local PNG, JPEG, or WebP path")
    return value


def validate_params(kind: str, params: Mapping) -> dict:
    """Return validated JSON-ready parameters without reading or changing files."""
    if kind not in FIELDS:
        raise ValueError("kind must be image or video")
    if not isinstance(params, Mapping):
        raise ValueError("params must be a mapping")
    unknown = params.keys() - FIELDS[kind]
    if unknown:
        raise ValueError(f"Unsupported {kind} parameters: {', '.join(sorted(map(str, unknown)))}")
    clean = {key: value for key, value in params.items() if value is not None}
    prompt = clean.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be nonempty text")
    if "negative" in clean and not isinstance(clean["negative"], str):
        raise ValueError("negative must be text")
    for field in ("width", "height", "length", "steps", "timeout", "seed"):
        if field in clean:
            minimum = 0 if field == "seed" else 1
            if type(clean[field]) is not int or clean[field] < minimum:
                raise ValueError(f"{field} must be an integer >= {minimum}")
    if clean.get("seed", 0) > 2**64 - 1:
        raise ValueError("seed exceeds the unsigned 64-bit range")
    for field in ("sampler", "scheduler", "unet", "clip", "vae", "model", "prefix"):
        if field in clean:
            pattern = PREFIX if field == "prefix" else NAME
            value = clean[field]
            if not isinstance(value, str) or not pattern.fullmatch(value) or value.endswith("."):
                raise ValueError(f"Invalid {field} name")
    for field, low, high in (("cfg", 0, 100), ("denoise", 0, 1), ("lora_strength", 0, 2)):
        if field in clean:
            value = clean[field]
            if type(value) not in (int, float) or not low <= value <= high or (field == "denoise" and value == 0):
                raise ValueError(f"Invalid {field} value")
    if "resolution" in clean:
        resolution = clean["resolution"]
        low = 0 if kind == "image" and clean.get("mode") == "pose_transfer" else 256
        if type(resolution) is not int or not low <= resolution <= 4096 or resolution % 32:
            raise ValueError(f"resolution must be an integer from {low} to 4096 divisible by 32")
    if kind == "image":
        if clean.get("mode") not in (None, "pose_transfer"):
            raise ValueError("mode must be pose_transfer")
        if "mode" in clean:
            if "init_image" in clean or "denoise" in clean:
                raise ValueError("pose_transfer does not accept init_image or denoise")
            # The submitter resolves the character binding after initial validation.
            clean["pose_ref"] = _image_path(clean.get("pose_ref"), "pose_ref")
            if "character_ref" in clean:
                clean["character_ref"] = _image_path(clean["character_ref"], "character_ref")
            if {"width", "height"} & clean.keys():
                raise ValueError("pose_transfer uses resolution and does not accept width/height")
            return clean
        if POSE_TRANSFER_FIELDS & clean.keys():
            raise ValueError("pose_ref, character_ref, resolution and lora_strength require mode='pose_transfer'")
        if "init_image" in clean:
            clean["init_image"] = _image_path(clean["init_image"], "init_image")
        elif "denoise" in clean:
            raise ValueError("denoise requires init_image")
        return clean

    for field in ("first_frame", "last_frame"):
        if field in clean:
            clean[field] = _image_path(clean[field], field)
    refs, keyframes = clean.get("refs", []), clean.get("keyframes", [])
    if not isinstance(refs, (list, tuple)) or not isinstance(keyframes, (list, tuple)):
        raise ValueError("refs and keyframes must be lists")
    anchor_count = int("first_frame" in clean) + int("last_frame" in clean)
    if len(refs) + len(keyframes) + anchor_count > 9:
        raise ValueError("refs and anchors share a maximum of 9 image slots")
    clean["refs"] = [_image_path(path, "refs") for path in refs]
    clean["keyframes"] = []
    for keyframe in keyframes:
        if not isinstance(keyframe, Mapping) or set(keyframe) != {"path", "frame_idx"}:
            raise ValueError("Each keyframe must have path and frame_idx")
        index = keyframe["frame_idx"]
        if type(index) is not int or not 0 <= index < clean.get("length", 56):
            raise ValueError("keyframe frame_idx must be within the video length")
        clean["keyframes"].append({"path": _image_path(keyframe["path"], "keyframes"), "frame_idx": index})
    if refs and "model" in clean and "ref2va" not in clean["model"].lower():
        raise ValueError("refs require an H3 ref2va model")
    return clean


def _require_image(value: str) -> str:
    path = Path(value).resolve(strict=True)
    _image_path(str(path), "image input")
    if not path.is_file():
        raise ValueError(f"Image input is not a file: {path}")
    return str(path)


def _artifact_from_result(result_file: Path, kind: str, prefix: str) -> Path:
    try:
        result = json.loads(result_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"{kind} runner did not produce a readable JSON result") from exc
    paths = result.get("paths") if isinstance(result, dict) else None
    if not isinstance(paths, list) or len(paths) != 1 or not isinstance(paths[0], str):
        raise RuntimeError(f"{kind} runner must report exactly one artifact")
    path = Path(paths[0])
    output_dir = OUTPUT_DIR.resolve()
    if not path.is_absolute() or not path.name.startswith(prefix + "_"):
        raise RuntimeError(f"{kind} runner reported an artifact outside this run")
    try:
        path = path.resolve(strict=True)
        path.relative_to(output_dir)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"{kind} artifact is missing or outside local ComfyUI output") from exc
    if (not path.name.startswith(prefix + "_") or path.suffix.lower() not in ARTIFACT_EXTS[kind]
            or not path.is_file() or path.stat().st_size == 0):
        raise RuntimeError(f"{kind} runner did not produce a nonempty {kind} artifact")
    return path


def generate(kind: str, params: Mapping, job_dir: str | Path) -> Path:
    """Wait for the scheduler transaction and return its one local artifact."""
    clean = validate_params(kind, params)
    pose_transfer = kind == "image" and clean.get("mode") == "pose_transfer"
    job_dir = Path(job_dir).resolve()
    if pose_transfer:
        for field in ("pose_ref", "character_ref"):
            value = clean.get(field)
            if not value or not Path(value).is_absolute():
                raise ValueError(f"pose_transfer requires an absolute {field} job snapshot")
            path = Path(_require_image(value))
            if not path.is_relative_to(job_dir):
                raise ValueError(f"{field} must be a snapshot under the job directory")
            clean[field] = str(path)
    for field in ("init_image", "first_frame", "last_frame"):
        if field in clean:
            clean[field] = _require_image(clean[field])
    if kind == "video":
        clean["refs"] = [_require_image(path) for path in clean["refs"]]
        for keyframe in clean["keyframes"]:
            keyframe["path"] = _require_image(keyframe["path"])

    runner = SCRIPTS / ("qwen_img_run.py" if kind == "image" else "h3_run.py")
    if not runner.is_file():
        raise RuntimeError(f"Installed runner is missing: {runner}")
    job_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{clean.get('prefix', 'openmontage')}_{uuid.uuid4().hex}"
    clean["prefix"] = prefix
    design_file = job_dir / f"{prefix}.request.json"
    result_file = job_dir / f"{prefix}.result.json"
    with design_file.open("x", encoding="utf-8") as stream:
        json.dump(clean, stream, ensure_ascii=False)

    env = os.environ.copy()
    comfyui_root = Path(r"D:\Comfy-Desktop\ComfyUI-Installs\ComfyUI (1)\ComfyUI")
    env.update(COMFYUI_URL="http://127.0.0.1:8188", OLLAMA_URL="http://127.0.0.1:11434",
               OLLAMA_MODEL="qwen4-uncensored:latest", COMFYUI_DIR=str(comfyui_root),
               COMFYUI_INPUT=str(comfyui_root / "input"), COMFYUI_OUTPUT=str(comfyui_root / "output"))
    env.pop("LOCAL_VIDEO_GPU_LEASE", None)
    # Match the interpreter used by the installed GPU console and runner.
    python = Path.home() / '.workbuddy' / 'binaries' / 'python' / 'versions' / '3.13.12' / 'python.exe'
    if not python.is_file():
        python = Path(sys.executable)
    if not python.is_file():
        raise RuntimeError(f'GPU runner Python is missing: {python}')
    args = [str(python), "-I", "-B", "-u", "-X", "utf8"]
    if pose_transfer:
        args += [str(Path(__file__).resolve()), "--pose-transfer", str(runner), str(design_file), str(result_file)]
    elif kind == "image":

        # Isolated mode omits the script directory, so add the installed path explicitly.
        args += ["-c", "import runpy,sys; sys.path.insert(0,sys.argv[1]); sys.argv=sys.argv[2:]; "
                 "runpy.run_path(sys.argv[0],run_name='__main__')", str(SCRIPTS), str(runner),
                 "--design-file", str(design_file), "--result-file", str(result_file)]
    else:
        args += [str(Path(__file__).resolve()), str(runner), str(design_file), str(result_file)]
    # Let the installed transaction own the timeout and recovery decision.
    completed = subprocess.run(args, cwd=job_dir, env=env, stdin=subprocess.DEVNULL, check=False)
    if completed.returncode:
        raise RuntimeError(f"Local {kind} runner exited with code {completed.returncode}; check the worker log")
    return _artifact_from_result(result_file, kind, prefix)


def qpose_availability() -> dict[str, bool]:
    """Check installed Qwen 2.1 node, runner graph, and configured models without GPU access."""
    comfy = OUTPUT_DIR.parent
    source = comfy / "comfy_extras" / "nodes_qwen.py"
    try:
        text = source.read_text(encoding="utf-8")
        encoder = all(token in text for token in (
            'node_id="TextEncodeQwenImage21"', 'io.String.Input("negative_prompt"',
            'io.Int.Input("resolution"', 'names=[f"image_{i}" for i in range(1, 17)]',
            'io.Conditioning.Output(display_name="positive")',
            'io.Conditioning.Output(display_name="negative")', 'io.Latent.Output(display_name="latent"',
        )) and 'images.image_1' not in text  # Autogrow uses dotted API keys, not schema literals.

    except OSError:
        encoder = False

    workflow_path = SCRIPTS.parent / "assets" / "QwenImage_workflow.json"
    runner_path = SCRIPTS / "qwen_img_run.py"
    try:
        graph = json.loads(workflow_path.read_text(encoding="utf-8-sig"))
        nodes = {name: node for name, node in graph.items() if isinstance(node, dict)}
        workflow = all(name in nodes and nodes[name].get("class_type") == kind for name, kind in {
            "1": "UNETLoader", "2": "CLIPLoader", "3": "VAELoader",
            "4": "ModelSamplingFlux", "5": "KSampler", "6": "CLIPTextEncode",
            "7": "CLIPTextEncode", "8": "VAEDecode", "9": "SaveImage",
            "12": "EmptySD3LatentImage",
        }.items()) and all(
            nodes[name].get("inputs", {}).get(field) == link for name, field, link in (
                ("4", "model", ["1", 0]), ("5", "model", ["4", 0]),
                ("5", "positive", ["6", 0]), ("5", "negative", ["7", 0]),
                ("5", "latent_image", ["12", 0]), ("8", "samples", ["5", 0]),
                ("9", "images", ["8", 0]),
            )
        ) and all(nodes["4"].get("inputs", {}).get(field) == ["12", 0] for field in ("width", "height"))
    except (OSError, json.JSONDecodeError, AttributeError, TypeError):
        graph, workflow = {}, False

    try:
        runner = runner_path.read_text(encoding="utf-8")
        defaults = {
            "unet": re.search(r"^DEFAULT_UNET\s*=\s*['\"]([^'\"]+)", runner, re.M),
            "clip": re.search(r"^DEFAULT_CLIP\s*=\s*['\"]([^'\"]+)", runner, re.M),
            "vae": re.search(r"^DEFAULT_VAE\s*=\s*['\"]([^'\"]+)", runner, re.M),
        }
        names = {key: match.group(1) if match else None for key, match in defaults.items()}
        workflow = bool(workflow and runner_path.is_file()
                        and all(names[key] and graph.get(node, {}).get("inputs", {}).get(field) == names[key]
                                for key, node, field in (("unet", "1", "unet_name"),
                                                         ("clip", "2", "clip_name"),
                                                         ("vae", "3", "vae_name"))))
    except OSError:
        names = {"unet": None, "clip": None, "vae": None}
        workflow = False

    models = comfy / "models"
    return {
        "encoder": encoder,
        "lora": (models / "loras" / POSE_TRANSFER_LORA).is_file(),
        "workflow": bool(workflow),
        "clip": bool(names["clip"] and any((models / folder / names["clip"]).is_file()
                                             for folder in ("text_encoders", "clip"))),
        "vae": bool(names["vae"] and (models / "vae" / names["vae"]).is_file()),
        "unet": bool(names["unet"] and any((models / folder / names["unet"]).is_file()
                                              for folder in ("diffusion_models", "unet"))),
    }


def _build_pose_transfer_graph(workflow_path: Path, args: argparse.Namespace) -> dict:
    """Adapt the local Qwen graph to the QPose edit node's API inputs and outputs."""
    template = json.loads(workflow_path.read_text(encoding="utf-8-sig"))
    if not isinstance(template, dict) or "1" not in template or template["1"].get("class_type") != "UNETLoader":
        raise RuntimeError("QwenImage_workflow.json lacks API node 1 UNETLoader")
    # Qwen-Image 2.1 edit API: TextEncodeQwenImage21 owns pose-sized latent output 2.
    # This graph intentionally has no CLIPTextEncode or EmptySD3LatentImage nodes.
    unet_name = args.unet or template["1"].get("inputs", {}).get("unet_name")
    clip_name = args.clip or template["2"].get("inputs", {}).get("clip_name")
    vae_name = args.vae or template["3"].get("inputs", {}).get("vae_name")
    # Preserve the installed workflow's standard sampling node: it applies Qwen's
    # model-sampling shift before the pose-transfer LoRA and sampler.
    nodes = {"1", "2", "3", "4", "5", "6", "7", "8", "9", "12"}
    if not nodes.issubset(template) or any(not isinstance(template[node], dict) for node in nodes):
        raise RuntimeError("QwenImage_workflow.json lacks required API nodes")
    graph = json.loads(json.dumps(template))
    graph["1"]["inputs"].update(unet_name=unet_name, weight_dtype="default")
    graph["2"]["inputs"].update(clip_name=clip_name, type="qwen_image", device="default")
    graph["3"]["inputs"]["vae_name"] = vae_name
    graph["4"] = {"class_type": "ModelSamplingFlux", "inputs": {
        "model": ["1", 0], "max_shift": 1.15, "base_shift": 0.5,
        "width": ["12", 0], "height": ["12", 0]}}
    graph["5"]["inputs"].update(model=["4", 0], seed=args.seed, steps=args.steps, cfg=args.cfg,
                                  sampler_name=args.sampler, scheduler=args.scheduler, denoise=1.0,
                                  positive=["6", 0], negative=["6", 1], latent_image=["6", 2])
    graph["6"] = {"class_type": "TextEncodeQwenImage21", "inputs": {
        "clip": ["2", 0], "vae": ["3", 0], "prompt": args.prompt,
        "negative_prompt": args.negative, "resolution": args.resolution,
        "images.image_1": ["13", 0], "images.image_2": ["14", 0]}}
    graph["7"] = {"class_type": "LoraLoaderModelOnly", "inputs": {
        "model": ["4", 0], "lora_name": POSE_TRANSFER_LORA, "strength_model": args.lora_strength}}
    graph["5"]["inputs"]["model"] = ["7", 0]
    graph["13"] = {"class_type": "LoadImage", "inputs": {"image": ""}}
    graph["14"] = {"class_type": "LoadImage", "inputs": {"image": ""}}
    graph["8"]["inputs"].update(samples=["5", 0], vae=["3", 0])
    graph["9"]["inputs"].update(images=["8", 0], filename_prefix=args.prefix)
    # Keep node 12 as the source of the requested canvas dimensions for ModelSamplingFlux.
    return graph


def _run_qpose_transfer(runner: Path, design_file: Path, result_file: Path) -> int:
    """Build a private API graph and submit it through qwen_img_run's ticket flow."""
    sys.path.insert(0, str(runner.parent))
    import qwen_img_run

    design = json.loads(design_file.read_text(encoding="utf-8"))
    args = argparse.Namespace(
        timeout=design.get("timeout", 600), prefix=design["prefix"],
        prompt=f"{POSE_TRANSFER_PROMPT}\n{design['prompt'].strip()}", negative=design.get("negative", ""),
        width=None, height=None, resolution=design.get("resolution", 1024),
        cfg=design.get("cfg", 1.0), steps=design.get("steps", 25), seed=design.get("seed", uuid.uuid4().int >> 64),
        sampler=design.get("sampler", "euler"), scheduler=design.get("scheduler", "simple"),
        unet=design.get("unet"), clip=design.get("clip"), vae=design.get("vae"),
        lora_strength=design.get("lora_strength", 1.0),
    )
    pose = qwen_img_run.check_image(design["pose_ref"])
    character = qwen_img_run.check_image(design["character_ref"])
    graph = _build_pose_transfer_graph(Path(qwen_img_run.WF_PATH), args)
    lora_path = Path(qwen_img_run.OUTPUT_DIR).parent / "models" / "loras" / POSE_TRANSFER_LORA
    if not lora_path.is_file():
        raise RuntimeError(f"Pose-transfer LoRA is not installed: {lora_path}")

    def render():
        graph["13"]["inputs"]["image"] = qwen_img_run.upload_image(pose)
        graph["14"]["inputs"]["image"] = qwen_img_run.upload_image(character)
        return qwen_img_run.generate(args, graph)

    images, code = qwen_img_run.run_render(render, scheduled=True, require_ready=False,
                                           hold_gpu=False, tracks_submission=True)
    if code:
        return code
    paths = qwen_img_run.report_image(images)
    if len(paths) != 1:
        raise RuntimeError("Pose transfer must produce exactly one saved image")
    with result_file.open("x", encoding="utf-8") as stream:
        json.dump({"paths": paths}, stream, ensure_ascii=False)
    return 0


def _run_h3(runner: Path, design_file: Path, result_file: Path) -> int:
    """Child entry that mirrors the installed H3 CLI's scheduled invocation."""
    sys.path.insert(0, str(runner.parent))
    import h3_run

    # Installed H3 uses uuid in generate(), but imports it only inside upload_image().
    if not hasattr(h3_run, "uuid"):
        h3_run.uuid = uuid
    design = json.loads(design_file.read_text(encoding="utf-8"))
    args = argparse.Namespace(**dict.fromkeys(("prompt", "negative", "width", "height", "length", "seed", "steps",
                                              "sampler", "scheduler", "lora_strength", "model", "first_frame", "last_frame")))
    args.timeout = 7200
    args.watch = False
    vars(args).update(design)
    args.keyframe = [f"{entry['path']}:{entry['frame_idx']}" for entry in args.keyframes]
    args.ref = args.refs
    videos, code = h3_run.run_render(lambda: h3_run.generate(args), scheduled=True,
                                     require_ready=False, hold_gpu=False, tracks_submission=True)
    if code:
        return code
    paths = [str(Path(h3_run.OUTPUT_DIR) / subfolder / filename)
             for filename, subfolder, output_type in videos if output_type == "output"]
    with result_file.open("x", encoding="utf-8") as stream:
        json.dump({"paths": paths}, stream, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--pose-transfer"]:
        raise SystemExit(_run_qpose_transfer(*map(Path, sys.argv[2:])))
    raise SystemExit(_run_h3(*map(Path, sys.argv[1:])))
