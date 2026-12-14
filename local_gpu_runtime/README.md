# OpenMontage 本地 GPU 生产后端

`local-video-workflow` 继续作为 DSH 用户入口和唯一受管 GPU 调度实现；它不再维护第二套创意生产流水线。OpenMontage 的 `cinematic-local` 独占生产项目、舞台、检查点、镜头、素材版本、编辑和成片。OpenMontage 工具调用此后端，后端调用已安装技能中的受调度脚本。

## 组件

- Qwen4：Ollama / DSH 规划，媒体任务执行期间卸载，事务结束后安全回召。
- Qwen-Image 2.1 与 MiniMax H3：共享受管 ComfyUI；每次通过 `local_gpu_runtime/backend.py` 使用已安装脚本和原有 `vram_scheduler`。禁止直接 `/prompt`、`--no-scheduler`、第二调度器或切换时绕过锁。
- `production.py`：创建 local pipeline 项目、将已审批分镜的单镜头任务持久化到 `local-jobs/<job-id>/job.json`、启动隔离工作进程、提供状态恢复、图片审阅、版本替换关系和素材清单构造。需处理仍活动或状态不确定任务时失败关闭。
- `tools/graphics/local_qwen_image.py`、`tools/video/local_minimax_h3.py`：OpenMontage 注册工具；异步提交返回任务 ID，后续通过 `production status` 恢复查询。

## 工作目录命令

```powershell
function om { & 'C:\Program Files\Python312\python.exe' -X utf8 .\local_gpu_runtime\run_production.py @args }
om preflight
om init <project-id> <title>
om status <project-id>
om resume <project-id>
om reconcile <project-id> <job-id> [--close|--retry]
om import-character <project-id> <scene> <local-image>
om submit <project-id> <request.json> --wait 7200
om wait <project-id> <job-id>
om review <project-id> <image-job-id> <sha256> approved
om inventory <project-id> <job-id> [<job-id> ...]
om checkpoint <project-id> <stage> <status> <artifacts.json>
```

For generic projects created with OpenMontage's `init_project`, the first production submission creates the missing `local-jobs/` hierarchy under the project. The installed local-workflow runner also pins `COMFYUI_DIR`, `COMFYUI_INPUT`, and `COMFYUI_OUTPUT` to the managed ComfyUI installation in the worker environment; GPU jobs never inherit those paths from the caller's working directory. The detached worker receives the absolute `OPENMONTAGE_PROJECTS_DIR`. Submission persists the launcher PID before releasing the existing project lock, so it does not report a lock conflict after dispatching a worker.

`resume <project-id>` 按项目 marker 中的 pipeline 类型返回正确的下一阶段、检查点和持久 job 状态；若阶段为 `awaiting_human`，必须先处理该阶段审批，不得继续执行流水线。`reconcile <project-id> <job-id>` 只核对本地 job 与调度器证据；对于能证明尚未进入 GPU 的 `queued` job，可用 `--close` 在项目锁下封存，延迟到达的 worker 会因此退出。仅 `--retry` 可重派，且必须有记录的 launcher PID 已退出、scene 仍有效、调度器状态新鲜且空闲、ComfyUI 离线并且无排队任务。缺失或矛盾的进程记录，以及 `running` / `needs_review` 或曾进入 backend 的任务，禁止自动重试；须保留 job 和日志，按原 job 检查。`submit` 请求字段：`scene`、`kind` (`image` / `video`)、`params`、`bindings`（视频时可将 `first_frame` / `last_frame` 绑定到已确认图片 job）、`image_to_video`，以及重做时的 `replace`（上一 job ID）。scene 必须存在于已完成且批准的 `scene_plan`。首帧只有显式批准后才允许交给 H3。`inventory` 只会包括已完成任务、已批准图片和可验证的本地文件。重试未知结果之前先检查 job 状态、worker 日志与 GPU 控制台，不要重复提交。`wait` / `submit --wait` 的本地截止会返回同一 `job` ID、原始 `queued` / `running` 状态与 `wait_timed_out: true`，并退出码 2；这只是轮询超时，不是生成结果，也不会取消 worker。使用 `om wait <project> <job-id> --timeout ...` 轮询原任务。H3/Qwen 渲染器只在 GPU 事务成功时确认 Qwen4 已回召后才返回；回召失败时检查 8199 控制台，并解决同一任务的 GPU 状态后再在 DSH 继续推理，切勿把 job 轮询超时误认为模型已恢复。

Profile bundle `@local/dsh-local-video-gpu-recovery` 补充 DSH 请求恢复：当 `qwen-local` 的请求遇到 transport/timeout 错误，且 8199 状态端点确认 GPU handoff 正在切到 ComfyUI 时，它等待状态快照恢复新鲜、handoff=`qwen/finished/complete`、Qwen4 驻留、ComfyUI 离线且锁释放，再在同一 agent step 发起一次重试。未观测到交接、等待超过 30 分钟、控制台状态持续过期、交接失败或轮次被取消时，不执行重试，交还默认错误处理。AISelf 等其它 provider 不受该 handler 影响；不能跨 provider 自动切换。客户端网页连接重连与 Qwen 模型请求重试是不同层，前者不会自动重跑一个已结束的模型轮次。

`checkpoint` 调用上游 schema 和前置阶段校验。只有明确获得批准之后才传 `--approved`。需要审核时先写 `awaiting_human`。重做已确认首帧并批准新版后，旧绑定镜头在 `status` 标记 `stale_binding`，且从 `inventory` 拒绝入选。

### 固定角色的姿势迁移

在 [Qwen 角色参考台](http://127.0.0.1:8787/reference_library/web/#pose) 选机位与姿势。可以把服装、场景、光线等配方描述合入镜头提示词。有指定姿势的固定角色镜头，可用 `pose_transfer` 把已确认的角色图和无身份特征的本地 3D 人偶图分别提供给 Qwen-Image 2.1。现有文生图和单图图生图的请求格式照旧。

先用 `om preflight` 检查 `pose_transfer` 的本地节点、LoRA 和工作流文件。

1. 用 `om import-character <project-id> <scene> <local-image>` 导入现有角色图，或选用同项目已生成的角色图。展示图和版本，用户确认后用 `om review <project-id> <image-job-id> <sha256> approved`。
2. 将有权使用的缓存人偶图、3D 查看器导出的图或用户提供的人偶图放入项目 `assets/references/`。记下参考台的姿势 ID、视角和素材来源。生产时只读取项目本地文件，图片未缓存时提示缺少素材。不要把远程下载命令当成 GPU 生成命令。
3. 以 `om submit <project-id> <request.json> --wait 7200` 提交如下请求。`resolution` 是 QPose 的编辑分辨率，输出比例受姿势参考图影响，优先准备与分镜相符的参考图。

```json
{
  "kind": "image",
  "scene": "shot-02",
  "params": {
    "mode": "pose_transfer",
    "pose_ref": "assets/references/shot-02-side.png",
    "prompt": "Side medium shot in a quiet station, warm light from the left.",
    "resolution": 1024
  },
  "bindings": {"character_ref": "approved-character-job-id"}
}
```

4. 比对姿势、角色身份、服装和镜头构图。用户确认新首帧后，H3 才能通过 `bindings.first_frame` 使用它。角色参考记录可以跨分镜复用。角色换版时明确选用新的确认版本并重做受影响的首帧。

### 本机合成预检

- 合成与最终审核使用原生 `ffmpeg.exe` / `ffprobe.exe`。本机已验证目录为 `C:\Users\Administrator\AppData\Local\CodexAppManager\usb-codex-home\codex-agent-kit\runtime\ffmpeg\ffmpeg-n9.0-latest-win64-lgpl-shared-9.0\bin`。项目 `.env` 的 `OPENMONTAGE_FFMPEG_BIN` 已指向该目录，工具导入时验证两个原生程序并将目录置于当前进程 PATH 最前。进程环境的同名变量可覆盖项目配置。smoke test 使用 `--ffmpeg-bin <目录> --codec libopenh264 --browser "C:\Program Files\Google\Chrome\Application\chrome.exe"`。测试以 Python 生成 PNG/WAV，再用 MPEG-4 Part 2 编码源素材。Renderer 自带的 FFmpeg 缺少这些编码器，无法完成此预检。系统 `.cmd` 包装器也无法满足 Python 子进程和最终审核的原生执行要求。
- Remotion 已验证的配置：Chrome 已装，设置 `remotion_browser_executable`；设置 `npm_config_offline=true`，并将 `TEMP` / `TMP` 指向项目自有临时目录。测试参数和 CPU `--gl=swiftshader` 见 `test_compose_smoke.py`。需要保留原声或混音时显式传入 `audio_path`，不要假定 Remotion stock 模板保留每个镜头的音轨。
- 对生成视频，先用 OpenMontage `asset_manifest` 保存相对路径，合成时解析到绝对本地文件。最终需 `ffprobe` 与解码校验；`video_compose.success` 不能替代 `final_review`。

完整创作步骤、远程输入边界、阶段审批和组接要求以 `pipeline_defs/cinematic-local.yaml`、引用的 OpenMontage stage directors 为准。Qwen4 的实际模型服务由 DSH 配置管理。Remotion / FFmpeg 后期只走本地已安装依赖；若引擎首次运行需下载资源，停止并报告，不静默访问网络。
