"""OpenMontage registration for the installed, GPU-scheduled H3 worker."""
from local_gpu_runtime.production import submit
from tools.base_tool import BaseTool, ExecutionMode, ToolResult, ToolRuntime, ToolStatus, ToolTier


class LocalMiniMaxH3(BaseTool):
    name = 'local_minimax_h3'
    provider = 'local_gpu_scheduler'
    capability = 'video_generation'
    capabilities = ['text_to_video', 'image_to_video']
    tier = ToolTier.GENERATE
    runtime = ToolRuntime.LOCAL_GPU
    execution_mode = ExecutionMode.ASYNC
    input_schema = {
        'type': 'object', 'required': ['project', 'scene', 'params'], 'additionalProperties': False,
        'properties': {
            'project': {'type': 'string'}, 'scene': {'type': 'string'},
            'params': {'type': 'object', 'required': ['prompt']},
            'replace': {'type': 'string'}, 'image_to_video': {'type': 'boolean'},
            'bindings': {'type': 'object', 'additionalProperties': False,
                         'properties': {key: {'type': 'string'} for key in ('first_frame', 'last_frame')}},
        },
    }

    def get_status(self):
        from local_gpu_runtime.backend import SCRIPTS
        return ToolStatus.AVAILABLE if (SCRIPTS / 'h3_run.py').is_file() else ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs):
        return 0.0

    def execute(self, inputs):
        try:
            arguments = dict(inputs)
            project = arguments.pop('project')
            return ToolResult(success=True, data=submit(project, kind='video', **arguments))
        except (TypeError, ValueError, KeyError, OSError) as exc:
            return ToolResult(success=False, error=str(exc))
