# OpenMontage 本机使用约定

本机项目使用 `cinematic-local`，先阅读 `local_gpu_runtime/README.md` 和上游 `AGENT_GUIDE.md`。

- 对话和创意规划使用本机 Ollama 的 `qwen4-uncensored:latest`。项目内容仅在本机处理。
- OpenMontage 的素材阶段使用 `local_qwen_image` 与 `local_minimax_h3`。工具复用已安装的 local-video-workflow 调度器与 GPU 工作台，不允许使用 `--no-scheduler` 或直接提交 ComfyUI。
- GPU 锁被占用、队列忙碌、状态未知或任务结果未确认时保留项目检查点和日志。图片批准按项目内 job ID 和文件摘要绑定。
- 后期使用已批准的本地 Remotion 或 FFmpeg 路径。
