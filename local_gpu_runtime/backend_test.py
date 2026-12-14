"""GPU-free tests for pose-transfer installation discovery and graph wiring."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from local_gpu_runtime import backend


class TestQPoseAvailability(unittest.TestCase):
    def test_generate_propagates_installed_comfy_paths_to_runner(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scripts = root / 'scripts'
            scripts.mkdir()
            (scripts / 'qwen_img_run.py').write_text('', encoding='utf-8')
            job_dir = root / 'job'
            artifact = backend.OUTPUT_DIR / 'test-propagation.png'
            captured = {}

            def run(args, *, cwd, env, **kwargs):
                captured.update(env=env, args=args)
                return type('Process', (), {'returncode': 0})()

            with (patch.object(backend, 'SCRIPTS', scripts),
                  patch.object(backend, '_artifact_from_result', return_value=artifact),
                  patch.object(backend.subprocess, 'run', side_effect=run)):
                backend.generate('image', {'prompt': 'test'}, job_dir)

        expected = Path(r'D:\Comfy-Desktop\ComfyUI-Installs\ComfyUI (1)\ComfyUI')
        self.assertEqual(captured['env']['COMFYUI_DIR'], str(expected))
        self.assertEqual(captured['env']['COMFYUI_INPUT'], str(expected / 'input'))
        self.assertEqual(captured['env']['COMFYUI_OUTPUT'], str(expected / 'output'))

    def test_reports_real_static_installation_layout(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            comfy = root / "ComfyUI"
            scripts = root / "skill" / "scripts"
            assets = root / "skill" / "assets"
            (comfy / "comfy_extras").mkdir(parents=True)
            for folder in ("loras", "text_encoders", "vae", "diffusion_models"):
                (comfy / "models" / folder).mkdir(parents=True)
            scripts.mkdir(parents=True)
            assets.mkdir()
            (comfy / "comfy_extras" / "nodes_qwen.py").write_text(
                'node_id="TextEncodeQwenImage21"\n'
                'io.String.Input("negative_prompt")\n'
                'io.Int.Input("resolution")\n'
                'names=[f"image_{i}" for i in range(1, 17)]\n'
                'io.Conditioning.Output(display_name="positive")\n'
                'io.Conditioning.Output(display_name="negative")\n'
                'io.Latent.Output(display_name="latent"\n', encoding="utf-8")
            (scripts / "qwen_img_run.py").write_text(
                'DEFAULT_UNET = "model.safetensors"\n'
                'DEFAULT_CLIP = "clip.safetensors"\n'
                'DEFAULT_VAE = "vae.safetensors"\n', encoding="utf-8")
            (assets / "QwenImage_workflow.json").write_text(json.dumps({
                "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "model.safetensors"}},
                "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "clip.safetensors"}},
                "3": {"class_type": "VAELoader", "inputs": {"vae_name": "vae.safetensors"}},
                "4": {"class_type": "ModelSamplingFlux", "inputs": {
                    "model": ["1", 0], "width": ["12", 0], "height": ["12", 0]}},
                "5": {"class_type": "KSampler", "inputs": {
                    "model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0],
                    "latent_image": ["12", 0]}},
                "6": {"class_type": "CLIPTextEncode"}, "7": {"class_type": "CLIPTextEncode"},
                "8": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0]}},
                "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0]}},
                "12": {"class_type": "EmptySD3LatentImage"},
            }), encoding="utf-8")
            for folder, name in (("loras", backend.POSE_TRANSFER_LORA),
                                 ("diffusion_models", "model.safetensors"),
                                 ("text_encoders", "clip.safetensors"), ("vae", "vae.safetensors")):
                (comfy / "models" / folder / name).touch()
            with (patch.object(backend, "OUTPUT_DIR", comfy / "output"),
                  patch.object(backend, "SCRIPTS", scripts)):
                self.assertEqual(backend.qpose_availability(), {
                    "encoder": True, "lora": True, "workflow": True,
                    "clip": True, "vae": True, "unet": True,
                })

    def test_rejects_wrong_encoder_fields_and_missing_model(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            comfy = root / "ComfyUI"
            scripts = root / "skill" / "scripts"
            assets = root / "skill" / "assets"
            (comfy / "comfy_extras").mkdir(parents=True)
            assets.mkdir(parents=True)
            scripts.mkdir()
            (comfy / "comfy_extras" / "nodes_qwen.py").write_text(
                'node_id="TextEncodeQwenImage21" "image1" "image2" "negative_prompt"', encoding="utf-8")
            (scripts / "qwen_img_run.py").write_text(
                'DEFAULT_UNET="u"\nDEFAULT_CLIP="c"\nDEFAULT_VAE="v"', encoding="utf-8")
            (assets / "QwenImage_workflow.json").write_text("{}", encoding="utf-8")
            with (patch.object(backend, "OUTPUT_DIR", comfy / "output"),
                  patch.object(backend, "SCRIPTS", scripts)):
                result = backend.qpose_availability()
            self.assertFalse(result["encoder"])
            self.assertFalse(result["workflow"])
            self.assertFalse(result["unet"])
            self.assertFalse(result["clip"])
            self.assertFalse(result["vae"])
            self.assertFalse(result["lora"])

    def test_pose_graph_uses_qwen21_autogrow_inputs_and_template_model_nodes(self):
        template = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "template.safetensors"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "clip.safetensors"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": "vae.safetensors"}},
            "4": {"class_type": "ModelSamplingFlux", "inputs": {
                "model": ["1", 0], "width": ["12", 0], "height": ["12", 0]}},
            "5": {"class_type": "KSampler", "inputs": {"model": ["4", 0]}},
            "6": {"class_type": "CLIPTextEncode"}, "7": {"class_type": "CLIPTextEncode"},
            "8": {"class_type": "VAEDecode", "inputs": {}},
            "9": {"class_type": "SaveImage", "inputs": {}},
            "12": {"class_type": "EmptySD3LatentImage"},
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "workflow.json"
            path.write_text(json.dumps(template), encoding="utf-8")
            args = argparse.Namespace(unet=None, clip=None, vae=None, lora_strength=0.8,
                                      prompt="pose", negative="", resolution=1024, seed=1,
                                      steps=20, cfg=1.0, sampler="euler", scheduler="simple", prefix="test")
            graph = backend._build_pose_transfer_graph(path, args)
        self.assertEqual(graph["1"]["inputs"]["unet_name"], "template.safetensors")
        self.assertEqual(graph["4"]["class_type"], "ModelSamplingFlux")
        self.assertEqual(graph["5"]["inputs"]["model"], ["7", 0])
        self.assertEqual(graph["6"]["inputs"]["images.image_1"], ["13", 0])
        self.assertEqual(graph["6"]["inputs"]["images.image_2"], ["14", 0])
        self.assertEqual(graph["6"]["inputs"]["negative_prompt"], "")
        self.assertEqual(graph["5"]["inputs"]["latent_image"], ["6", 2])
        self.assertEqual(graph["9"]["inputs"]["images"], ["8", 0])

    def test_pose_renderer_uploads_images_to_the_matching_loadimage_nodes(self):
        class FakeRunner:
            WF_PATH = "workflow.json"
            OUTPUT_DIR = "C:/ComfyUI/output"
            @staticmethod
            def check_image(value):
                return value
            @staticmethod
            def upload_image(value):
                return f"uploaded:{value}"
            @staticmethod
            def generate(args, graph):
                self.assertEqual(graph["13"]["inputs"]["image"], "uploaded:pose.png")
                self.assertEqual(graph["14"]["inputs"]["image"], "uploaded:character.png")
                self.assertEqual(graph["7"]["inputs"]["model"], ["4", 0])
                self.assertEqual(graph["8"]["inputs"]["samples"], ["5", 0])
                return ["saved-image.png"]
            @staticmethod
            def report_image(images):
                return images

        class FakeRunnerModule:
            pass

        fake = FakeRunner
        args = argparse.Namespace(unet=None, clip=None, vae=None, lora_strength=.8,
                                  prompt="pose", negative="", resolution=1024, seed=1,
                                  steps=20, cfg=1.0, sampler="euler", scheduler="simple", prefix="test")
        template = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "u"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "c"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": "v"}},
            "4": {"class_type": "ModelSamplingFlux", "inputs": {}},
            "5": {"class_type": "KSampler", "inputs": {}},
            "6": {"class_type": "CLIPTextEncode"}, "7": {"class_type": "ModelOnlyLoraLoader"},
            "8": {"class_type": "VAEDecode", "inputs": {}},
            "9": {"class_type": "SaveImage", "inputs": {}}, "12": {"class_type": "EmptySD3LatentImage"},
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            workflow = root / "workflow.json"
            workflow.write_text(json.dumps(template), encoding="utf-8")
            result_file = root / "result.json"
            design = root / "design.json"
            design.write_text(json.dumps({"prefix":"test", "pose_ref":"pose.png", "character_ref":"character.png", "prompt":"test prompt"}), encoding="utf-8")
            fake.WF_PATH = str(workflow)
            fake.OUTPUT_DIR = str(root / "output")
            (root / "models" / "loras").mkdir(parents=True)
            (root / "models" / "loras" / backend.POSE_TRANSFER_LORA).touch()
            class SchedulerRunner:
                @staticmethod
                def run_render(callback, **kwargs):
                    self.assertTrue(kwargs["scheduled"])
                    return [callback()], 0
            fake.run_render = SchedulerRunner.run_render
            with patch.dict("sys.modules", qwen_img_run=fake):
                self.assertEqual(backend._run_qpose_transfer(Path("runner.py"), design, result_file), 0)
            self.assertEqual(json.loads(result_file.read_text(encoding="utf-8")), {"paths": [["saved-image.png"]]})


if __name__ == "__main__":
    unittest.main()
