# Executive Producer — Offline Cinematic Pipeline

Orchestrate `cinematic-local` strictly through the manifest stages: research → proposal → script → scene_plan → assets → edit → compose → publish. Read each referenced stage director before acting; review against manifest `review_focus`, use `meta/reviewer`, and follow `meta/checkpoint-protocol` for every checkpoint.

## Hard local-only boundary

- No web search/fetch, remote stock, URL source, remote model/API, cloud provider, or online fallback. The user must supply files locally. Do not infer that a selector is local; use only `local_qwen_image` and `local_minimax_h3` for generation.
- Local GPU generation must use the installed `local-video-workflow` scheduling path through the registered OpenMontage tools and `local_gpu_runtime/backend.py`, never direct ComfyUI, unscheduled calls, or `--no-scheduler`. Before actual production, check `local_gpu_runtime/README.md`, the installed workflow skill, status, lock, queue, and project path. Unknown/busy/locked status means stop; never interrupt another job.
- Start generation in Assets only after proposal and scene-plan approval. Before generation, name tool/provider/model, rationale, parameters, and whether sample or batch. After image-stage first-frame output, show it and stop for explicit human confirmation before H3.
- Reference analysis is limited to local file inspection, `scene_detect`, `frame_sampler`, and supplied transcripts. Record missing evidence instead of invoking a transcription or online analysis service. Restrict preflight to the named local tools and render paths. Generic capability counts can include cloud providers and do not establish local readiness.
- Keep outputs inside `projects/<project-id>/`. Record local provenance/settings. Never claim research coverage or model capability without evidence.

## Quality gates

Research uses supplied text/media and local analysis only. State evidence boundaries. Proposal approval precedes production. Script, scene plan, assets, and publish have binding human gates as declared; after `awaiting_human`, end the turn. For source media, preserve source-led storytelling. If motion is required, require supplied video or actual H3 clips; stills cannot silently replace motion. Music is a user-provided local file/library or an explicit no-music decision.

For compose, carry the user-approved `render_runtime` unchanged. Present feasible Remotion, HyperFrames, and FFmpeg choices per the top-level runtime contract; note tool first-use downloads may violate offline policy and must not be silently allowed. If an engine/runtime requires network or is unavailable, block and ask rather than substitute. Do not claim fully air-gapped composition unless dependencies and renderer are already installed/cached.

After publish approval, verify local export package and metadata. Final QA checks mood, actual motion promise, audio, paths, provenance, and no remote dependencies.