"""OpenMontage registration for the installed, GPU-scheduled Qwen-Image worker."""
from local_gpu_runtime.production import submit
from tools.base_tool import BaseTool, ExecutionMode, ToolResult, ToolRuntime, ToolStatus, ToolTier


class LocalQwenImage(BaseTool):
    name = 'local_qwen_image'
    provider = 'local_gpu_scheduler'
    capability = 'image_generation'
    capabilities = ['text_to_image', 'image_edit']
    tier = ToolTier.GENERATE
    runtime = ToolRuntime.LOCAL_GPU
    execution_mode = ExecutionMode.ASYNC
    input_schema = {
        'type': 'object', 'required': ['project', 'scene', 'params'], 'additionalProperties': False,
        'properties': {'project': {'type': 'string'}, 'scene': {'type': 'string'},
                       'params': {'type': 'object', 'required': ['prompt'], 'properties': {
                           'prompt': {'type': 'string'},
                           'mode': {'enum': ['pose_transfer']},
                           'pose_ref': {'type': 'string', 'description': 'Project-relative local mannequin image under assets/.'},
                           'resolution': {'type': 'integer', 'description': 'Pose edit resolution. The pose image sets the aspect ratio.'},
                       }},
                       'bindings': {'type': 'object', 'additionalProperties': False,
                                    'properties': {'character_ref': {'type': 'string',
                                        'description': 'Approved character image job ID from this project, required for pose_transfer.'}}},
                       'replace': {'type': 'string'}},

    }

    def get_status(self):
        from local_gpu_runtime.backend import SCRIPTS
        return ToolStatus.AVAILABLE if (SCRIPTS / 'qwen_img_run.py').is_file() else ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs):
        return 0.0

    def execute(self, inputs):
        try:
            arguments = dict(inputs)
            project = arguments.pop('project')
            return ToolResult(success=True, data=submit(project, kind='image', **arguments))
        except (TypeError, ValueError, KeyError, OSError) as exc:
            return ToolResult(success=False, error=str(exc))
