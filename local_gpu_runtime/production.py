"""Durable shot jobs for OpenMontage's local asset stage."""
from __future__ import annotations

import argparse
import errno
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
import uuid

from lib.checkpoint import CheckpointValidationError, init_project, read_checkpoint, write_checkpoint
from lib.paths import PROJECTS_DIR, REPO_ROOT

ROOT = REPO_ROOT
PROJECTS = PROJECTS_DIR.resolve()
TOOLS = {'image': 'local_qwen_image', 'video': 'local_minimax_h3'}
MODELS = {'image': 'Qwen-Image 2.1', 'video': 'MiniMax H3'}
ACTIVE = {'queued', 'running', 'needs_review'}


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}', value):
        raise ValueError('Expected a lowercase project, scene, or job identifier')
    return value


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, data):
    tmp = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    with tmp.open('x', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


@contextmanager
def project_lock(project, *, wait=False):
    from contextlib import ExitStack
    with ExitStack() as stack:
        handle = stack.enter_context((project / '.local-production.lock').open('a+b'))
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                    raise BlockingIOError('OpenMontage project is busy') from exc
                raise
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX if wait else (fcntl.LOCK_EX | fcntl.LOCK_NB))
        yield


def project_path(project_id):
    project = PROJECTS / identifier(project_id)
    if not project.exists() or project.resolve().parent != PROJECTS.resolve():
        raise ValueError('Project path escapes the project library')
    marker = read(project / 'project.json')
    if marker.get('project_id') != project_id or marker.get('pipeline_type') != 'cinematic-local':
        raise ValueError('Expected a cinematic-local project')
    return project


def import_character(project_id, scene, local_image):
    project = project_path(project_id)
    identifier(scene)
    from local_gpu_runtime.backend import IMAGE_EXTS
    from PIL import Image

    source = Path(local_image).resolve(strict=True)
    if (not source.is_file() or source.suffix.lower() not in IMAGE_EXTS
            or str(source).startswith(('//', '\\\\'))):
        raise ValueError('Character import requires a local PNG, JPEG, or WebP file')
    with project_lock(project):
        require_scene(project, scene)
        job_id = uuid.uuid4().hex
        folder = project / 'assets' / 'characters'
        if folder.resolve() != project.resolve() / 'assets' / 'characters':
            raise ValueError('Character import requires a project-owned assets directory')
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f'{job_id}{source.suffix.lower()}'
        expected_format = {'.png': 'PNG', '.jpg': 'JPEG', '.jpeg': 'JPEG', '.webp': 'WEBP'}[source.suffix.lower()]
        with TemporaryDirectory(prefix='.character-import-', dir=folder) as temp_dir:
            staged = Path(temp_dir) / target.name
            with source.open('rb') as original, staged.open('xb') as copied:
                shutil.copyfileobj(original, copied)
                copied.flush()
                os.fsync(copied.fileno())
            with Image.open(staged) as image:
                if image.format != expected_format:
                    raise ValueError('Character image format does not match its extension')
                image.verify()
            sha256 = digest(staged)
            job = dict(job=job_id, role='character_ref', scene=scene, kind='image',
                       state='complete', output=target.relative_to(project).as_posix(),
                       sha256=sha256, review='pending', bindings={}, image_to_video=False,
                       replaces=None, params={'prompt': 'Imported character reference'},
                       source_provenance={'kind': 'local_import', 'filename': source.name, 'sha256': sha256})
            path = create_job_directory(project, job_id)
            staged.replace(target)
            try:
                write(path, job)
            except OSError:
                target.unlink()
                raise
        return job


def initialize(project_id, title):
    from lib.pipeline_loader import load_pipeline
    load_pipeline('cinematic-local')
    PROJECTS.mkdir(parents=True, exist_ok=True)
    target = PROJECTS / identifier(project_id)
    target.mkdir(parents=True, exist_ok=True)
    project = init_project(project_id, title=title, pipeline_type='cinematic-local', pipeline_dir=PROJECTS)
    (project / 'local-jobs').mkdir(parents=True, exist_ok=True)
    return {'project': project_id, 'path': str(project)}


def job_path(project, job):
    return project / 'local-jobs' / identifier(job) / 'job.json'


def create_job_directory(project, job):
    root = project / 'local-jobs'
    if root.resolve() != project.resolve() / 'local-jobs':
        raise ValueError('Expected a project-owned local-jobs directory')
    path = job_path(project, job)
    path.parent.mkdir(parents=True)
    return path


def jobs(project):
    records = [read(path) for path in sorted((project / 'local-jobs').glob('*/job.json'))]
    superseded = {record['replaces'] for record in records
                  if record.get('replaces') and record.get('review') == 'approved'}
    for record in records:
        if record['kind'] == 'video' and superseded.intersection(record['bindings'].values()):
            record['stale_binding'] = True
    return records


def project_resume(project_id):
    from lib.checkpoint import get_next_stage
    project = project_path(project_id)
    pipeline = read(project / 'project.json')['pipeline_type']
    stage = get_next_stage(PROJECTS, project_id, pipeline)
    current = read_checkpoint(PROJECTS, project_id, stage) if stage else None
    return dict(project=project_id, pipeline=pipeline, next_stage=stage,
                checkpoint=current, jobs=jobs(project))


def _worker_alive(pid):
    """Treat access errors and PID reuse as live/unknown, never as absent."""
    if type(pid) is not int or pid <= 0:
        return True
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return ctypes.get_last_error() != 87  # ERROR_INVALID_PARAMETER: no such PID
        try:
            return kernel.WaitForSingleObject(handle, 0) != 0  # WAIT_OBJECT_0: exited
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        return True


def _scheduler_is_idle():
    import urllib.request
    try:
        with urllib.request.urlopen('http://127.0.0.1:8199/api/status', timeout=3) as response:
            status = json.load(response)
        handoff = status.get('handoff')
        return (status.get('stale') is False and status.get('switching') is False
                and status.get('gpu_lock') == 'free' and status.get('handoff_state') == 'idle'
                and 'switch_block_reason' in status and status['switch_block_reason'] is None
                and isinstance(handoff, dict) and handoff.get('phase') in ('idle', 'finished')
                and 'outcome' in handoff and handoff['outcome'] in (None, 'complete')
                and status.get('comfyui') is False and status.get('comfy_state') == 'offline'
                and 'queue' in status and status['queue'] is None)
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def _spawn_worker(project_id, job_id, path):
    flags = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == 'nt' else 0
    env = os.environ.copy()
    env['OPENMONTAGE_PROJECTS_DIR'] = str(PROJECTS.resolve())
    with (path.parent / 'worker.log').open('ab') as log:
        return subprocess.Popen([sys.executable, '-X', 'utf8', str(ROOT / 'local_gpu_runtime/run_production.py'),
                                 'worker', project_id, job_id], cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=log, creationflags=flags, start_new_session=os.name != 'nt')


def reconcile_job(project_id, job_id, *, retry=False, close=False):
    """Resolve only jobs with durable proof they never reached the GPU backend."""
    if retry and close:
        raise ValueError('Choose retry or close, not both')
    project = project_path(project_id)
    with project_lock(project):
        path = job_path(project, job_id)
        if not path.resolve().is_relative_to(project.resolve() / 'local-jobs'):
            raise ValueError('Expected a project-owned job record')
        job = read(path)
        if job.get('job') != job_id:
            raise ValueError('Job record ID mismatch')
        state = job.get('state')
        if state == 'queued':
            if 'pid' in job or 'backend_entered' in job:
                raise ValueError('Queued job contains inconsistent worker evidence')
            # A delayed worker must claim queued under this same lock. Closing now
            # fences that worker even when dispatch crashed before recording its PID.
        elif state == 'launch_failed':
            if 'launcher_pid' in job or 'pid' in job:
                raise ValueError('Launch outcome is not known')
        elif state in {'running', 'needs_review'} and job.get('backend_entered') is False:
            if _worker_alive(job.get('pid')) or _worker_alive(job.get('launcher_pid')):
                raise ValueError('Worker is live or its absence cannot be proven')
        else:
            raise ValueError('GPU submission outcome may be unknown; preserve this job and inspect the original transaction')
        can_retry = state == 'queued' and not close and not _worker_alive(job.get('launcher_pid'))
        if close:
            job.update(state='failed', reconciliation='closed_before_gpu')
            write(path, job)
        elif retry:
            if not can_retry:
                if _worker_alive(job.get('launcher_pid')):
                    raise ValueError('Worker launcher is alive; retry is blocked')
                raise ValueError('Close this pre-GPU failure, then submit a corrected revision with replace')
            if not _scheduler_is_idle():
                raise ValueError('GPU handoff or ComfyUI state is busy, stale, or unknown; retry is blocked')
            if _worker_alive(job.get('launcher_pid')):
                raise ValueError('Worker launcher is alive; retry is blocked')
            require_scene(project, job['scene'])
            process = _spawn_worker(project_id, job_id, path)
            job.update(launcher_pid=process.pid, reconciliation='redispatched_before_gpu')
            write(path, job)
        else:
            return dict(job, reconciliation='worker_absent_gpu_idle', retry_available=can_retry, close_available=True)
        return job


def asset_path(project, relative):
    path = (project / relative).resolve(strict=True)
    root = (project / 'assets').resolve(strict=True)
    if not root.is_relative_to(project.resolve()) or not path.is_relative_to(root) or not path.is_file():
        raise ValueError('Asset escapes the project asset directory')
    return path


def linked_images(project, scene, bindings):
    images = {}
    for field, job in bindings.items():
        if field not in {'first_frame', 'last_frame'}:
            raise ValueError('Unsupported image binding')
        record = read(job_path(project, job))
        if (record['scene'] != scene or record['kind'] != 'image' or record.get('role') == 'character_ref'
                or record['state'] != 'complete' or record.get('review') != 'approved'):
            raise ValueError('H3 requires an approved image version from this scene')
        path = asset_path(project, record['output'])
        if digest(path) != record['sha256']:
            raise ValueError('Approved image has changed')
        if any(other.get('replaces') == job and other.get('review') == 'approved'
               for other in jobs(project)):
            raise ValueError('A newer approved image version replaced this frame')
        images[field] = str(path)
    return images


def pose_transfer_inputs(project, params, bindings):
    if not isinstance(params.get('pose_ref'), str) or not params['pose_ref'].strip():
        raise ValueError('pose_transfer requires a project-relative pose_ref asset path')
    if set(bindings) != {'character_ref'}:
        raise ValueError('Pose transfer requires exactly one character_ref binding to an approved image job')
    pose = Path(params['pose_ref'])
    if pose.anchor or not pose.parts or pose.parts[0] != 'assets' or '..' in pose.parts:
        raise ValueError('pose_ref must be a project-relative image path under assets/')
    project = project.resolve()
    if (project / 'assets').resolve() != project / 'assets':
        raise ValueError('Pose transfer requires a project-owned assets directory')
    pose = asset_path(project, pose)

    job_id = bindings['character_ref']
    record_path = job_path(project, job_id)
    if record_path.resolve() != record_path or not record_path.is_file():
        raise ValueError('character_ref must name an approved image job in this project')
    record = read(record_path)
    if (record.get('job') != job_id or record.get('kind') != 'image'
            or record.get('state') != 'complete' or record.get('review') != 'approved'):
        raise ValueError('character_ref must name an approved image job in this project')
    character = asset_path(project, record['output'])
    if digest(character) != record['sha256']:
        raise ValueError('Approved character image has changed')
    return {'pose_ref': (pose, digest(pose)), 'character_ref': (character, record['sha256'])}


def require_scene(project, scene):
    checkpoint = read_checkpoint(PROJECTS, project.name, 'scene_plan')
    if (not checkpoint or checkpoint['status'] != 'completed' or not checkpoint['human_approved']
            or checkpoint.get('project_id') != project.name
            or checkpoint.get('pipeline_type') != 'cinematic-local'
            or checkpoint.get('stage') != 'scene_plan'):
        raise ValueError('Scene plan must be completed and approved before generation')
    scenes = checkpoint['artifacts']['scene_plan']['scenes']
    if not any(entry['id'] == scene for entry in scenes):
        raise ValueError('Scene ID not in approved scene plan')


def submit(project_id, scene, kind, params, *, bindings=None, image_to_video=False, replace=None):
    project = project_path(project_id)
    identifier(scene)
    if kind not in TOOLS or not isinstance(params, dict):
        raise ValueError('Expected image or video parameters')
    if bindings is None:
        bindings = {}
    if type(image_to_video) is not bool:
        raise ValueError('image_to_video must be a boolean')
    if not isinstance(bindings, dict):
        raise ValueError('Expected image bindings object')
    pose_transfer = kind == 'image' and params.get('mode') == 'pose_transfer'
    if kind == 'image' and 'character_ref' in params:
        raise ValueError('Use the character_ref approval binding instead of a direct parameter')
    if kind == 'image' and 'pose_ref' in params and not pose_transfer:
        raise ValueError('pose_ref requires image mode pose_transfer')
    if kind == 'image' and bindings and not pose_transfer:
        raise ValueError('Image jobs do not accept bindings outside pose transfer')
    if replace is not None:
        identifier(replace)
    if kind == 'video' and ({'first_frame', 'last_frame'} & params.keys()):
        raise ValueError('Use approval bindings for first and last frames')
    if image_to_video and (kind != 'video' or 'first_frame' not in bindings):
        raise ValueError('Image-to-video requires a confirmed first-frame version')
    from local_gpu_runtime.backend import validate_params
    params = validate_params(kind, params)
    if kind == 'video' and any(key['frame_idx'] == 0 for key in params['keyframes']):
        raise ValueError('Bind frame zero as a confirmed first frame')
    with project_lock(project):
        require_scene(project, scene)
        prior = jobs(project)
        same = [job for job in prior if job['scene'] == scene and job['kind'] == kind
                and job.get('role') != 'character_ref']
        candidate = dict(scene=scene, kind=kind, params=params, bindings=bindings,
                         image_to_video=image_to_video, replaces=replace)
        if pose_transfer:
            inputs = pose_transfer_inputs(project, params, bindings)
            candidate.update(pose_sha256=inputs['pose_ref'][1], character_sha256=inputs['character_ref'][1])
            validate_params(kind, dict(params, **{field: str(source) for field, (source, _) in inputs.items()}))
        for job in same:
            if job.get('state') not in {'failed', 'launch_failed'} and all(
                    job.get(key) == value for key, value in candidate.items()):
                if job.get('stale_binding'):
                    raise ValueError('Existing video uses a superseded first or last frame')
                return job
        if any(job['state'] in ACTIVE for job in prior):
            raise ValueError('Resolve the active or uncertain project job before submitting')
        if same:
            old = next((job for job in same if job['job'] == replace), None)
            if old is None or any(job.get('replaces') == replace for job in same):
                raise ValueError('Name the current version explicitly when requesting a revision')
        elif replace is not None:
            raise ValueError('Revision target does not exist')
        if not pose_transfer:
            validate_params(kind, dict(params, **linked_images(project, scene, bindings)))
        job = dict(candidate, job=uuid.uuid4().hex, state='queued')
        path = create_job_directory(project, job['job'])
        write(path, job)
        try:
            process = _spawn_worker(project_id, job['job'], path)
        except OSError as exc:
            job.update(state='launch_failed', error=str(exc))
            write(path, job)
            raise
        # The worker must acquire the same lock before changing the queued record.
        # Persist the launcher PID while still holding it; never re-enter the lock.
        if type(getattr(process, 'pid', None)) is int and process.pid > 0:
            job['launcher_pid'] = process.pid
            write(path, job)
        return job


def emit(project, event, job, **details):
    from lib.events import emit_event
    emit_event(project, dict(event=event, tool=TOOLS[job['kind']], scene_id=job['scene'],
                             call_id=job['job'], local_worker=True, **details))


def worker(project_id, job_id):
    project = project_path(project_id)
    path = job_path(project, job_id)
    # The submitter owns the lock briefly while spawning the process.
    with project_lock(project, wait=True):
        job = read(path)
        if job['state'] != 'queued':
            return job
        job.update(state='running', pid=os.getpid(), backend_entered=False)
        write(path, job)
    try:
        from local_gpu_runtime.backend import generate
        emit(project, 'start', job)
        require_scene(project, job['scene'])
        params = dict(job['params'])
        if job['kind'] == 'image' and params.get('mode') == 'pose_transfer':
            inputs = pose_transfer_inputs(project, params, job['bindings'])
            expected = {'pose_ref': job['pose_sha256'], 'character_ref': job['character_sha256']}
            for field, (source, sha256) in inputs.items():
                if sha256 != expected[field]:
                    raise ValueError(f'{field} changed since submission')
            snapshot_dir = job_path(project.resolve(), job_id).parent
            if snapshot_dir.resolve() != snapshot_dir:
                raise ValueError('Pose transfer requires a project-owned job directory')
            for field, (source, sha256) in inputs.items():
                snapshot = snapshot_dir / f'{field}{source.suffix.lower()}'
                with source.open('rb') as original, snapshot.open('xb') as copy:
                    shutil.copyfileobj(original, copy)
                if digest(snapshot) != sha256:
                    raise ValueError(f'{field} changed while preparing the input')
                params[field] = str(snapshot)
        else:
            for field, source_path in linked_images(project, job['scene'], job['bindings']).items():
                source = Path(source_path)
                snapshot = path.parent / f'{field}{source.suffix.lower()}'
                shutil.copyfile(source, snapshot)
                approved = read(job_path(project, job['bindings'][field]))
                if digest(snapshot) != approved['sha256']:
                    raise ValueError('Frame changed while preparing the approved input')
                params[field] = str(snapshot)
        with project_lock(project, wait=True):
            job['backend_entered'] = True
            write(path, job)
        source = generate(job['kind'], params, path.parent)
        folder = 'images' if job['kind'] == 'image' else 'video'
        relative = f"assets/{folder}/{job['scene']}-{job_id}{source.suffix.lower()}"
        target = project / relative
        tmp = target.with_suffix('.partial')
        shutil.copyfile(source, tmp)
        tmp.replace(target)
        job.update(state='complete', output=relative, sha256=digest(target),
                   review='pending' if job['kind'] == 'image' else 'unreviewed')
    except Exception as exc:
        job.update(state='needs_review', error=str(exc))
    with project_lock(project, wait=True):
        write(path, job)
    emit(project, 'finish' if job['state'] == 'complete' else 'error', job,
         success=job['state'] == 'complete', output_path=job.get('output'), error=job.get('error'))
    return job


def review(project_id, job_id, sha256, decision, note=''):
    project = project_path(project_id)
    path = job_path(project, job_id)
    with project_lock(project):
        job = read(path)
        if job['kind'] != 'image' or job['state'] != 'complete' or decision not in {'approved', 'rejected'}:
            raise ValueError('Review requires a completed image and a review decision')
        if job['sha256'] != sha256 or digest(asset_path(project, job['output'])) != sha256:
            raise ValueError('Image does not match the version shown for approval')
        if job['review'] not in {'pending', decision}:
            raise ValueError('Existing review is immutable. Generate a new version.')
        if job['review'] == 'pending':
            job.update(review=decision, review_note=note)
            write(path, job)
        return job


def inventory(project_id, selections):
    project = project_path(project_id)
    assets = []
    pose_transfers = {}
    records = {job['job']: job for job in jobs(project)}
    for job_id in dict.fromkeys(selections):
        job = records[identifier(job_id)]
        if job.get('stale_binding'):
            raise ValueError('Selected video uses a superseded image; re-render the affected shot')
        if job.get('role') == 'character_ref':
            raise ValueError('Imported character references cannot be selected as shot assets')
        if job['state'] != 'complete' or (job['kind'] == 'image' and job['review'] != 'approved'):
            raise ValueError('Only completed jobs and approved images can be selected')
        if digest(asset_path(project, job['output'])) != job['sha256']:
            raise ValueError('Selected asset has changed')
        entry = dict(id=job_id, type=job['kind'], scene_id=job['scene'], path=job['output'],
                     source_tool=TOOLS[job['kind']], model=MODELS[job['kind']], cost_usd=0,
                     prompt=job['params']['prompt'], provider='local_gpu_scheduler')
        if job['kind'] == 'image' and job['params'].get('mode') == 'pose_transfer':
            entry['generation_summary'] = 'QPose pose transfer using a project pose asset and an approved character image.'
            pose_transfers[job_id] = {
                'pose_ref': job['params']['pose_ref'], 'pose_sha256': job['pose_sha256'],
                'character_ref': job['bindings']['character_ref'], 'character_sha256': job['character_sha256'],
            }
        if 'seed' in job['params']:
            entry['seed'] = job['params']['seed']
        assets.append(entry)
    manifest = {'version': '1.0', 'assets': assets, 'total_cost_usd': 0}
    if pose_transfers:
        manifest['metadata'] = {'pose_transfers': pose_transfers}
    return manifest


def wait_for_job(project_id, job_id, timeout):
    """Wait for a terminal worker state; report local poll expiry without changing the durable job."""
    if not 1 <= timeout <= 14400:
        raise ValueError('Wait timeout must be between 1 and 14400 seconds')
    project = project_path(project_id)
    path = job_path(project, job_id)
    deadline = time.monotonic() + timeout
    while True:
        job = read(path)
        if job['state'] not in {'queued', 'running'}:
            return job
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            # A wait timeout is not a generation result. Preserve the durable job
            # and return a distinct state so callers cannot mistake it for done.
            return dict(job, wait_timed_out=True)
        time.sleep(min(2, remaining))


def checkpoint(project_id, stage, status, payload, *, approved=False):
    project = project_path(project_id)
    if not isinstance(payload, dict):
        raise ValueError('Expected an object of canonical OpenMontage artifacts')
    with project_lock(project):
        path = write_checkpoint(PROJECTS, project_id, stage, status, payload,
                                human_approved=approved)
    return {'checkpoint': str(path), 'status': status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('init', 'submit', 'import-character', 'status', 'worker', 'review', 'inventory', 'preflight', 'checkpoint', 'wait', 'reconcile', 'resume'):
        command = sub.add_parser(action)
        if action != 'preflight':
            command.add_argument('project')
        if action == 'import-character':
            command.add_argument('scene')
            command.add_argument('local_image', type=Path)
        if action == 'init':
            command.add_argument('title')
        if action == 'submit':
            command.add_argument('request', type=Path)
            command.add_argument('--wait', type=int, metavar='SECONDS')
        if action in {'worker', 'review', 'wait', 'reconcile'}:
            command.add_argument('job')
        if action == 'wait':
            command.add_argument('--timeout', type=int, default=7200)
        if action == 'reconcile':
            resolution = command.add_mutually_exclusive_group()
            resolution.add_argument('--retry', action='store_true', help='Re-dispatch a proven never-started queued job')
            resolution.add_argument('--close', action='store_true', help='Close a proven pre-GPU failure without retrying')
        if action == 'review':
            command.add_argument('sha256')
            command.add_argument('decision', choices=['approved', 'rejected'])
            command.add_argument('--note', default='')
        if action == 'inventory':
            command.add_argument('jobs', nargs='+')
        if action == 'checkpoint':
            command.add_argument('stage')
            command.add_argument('status')
            command.add_argument('payload', type=Path)
            command.add_argument('--approved', action='store_true')
    args = parser.parse_args()
    try:
        if args.action == 'preflight':
            from lib.pipeline_loader import load_pipeline
            from local_gpu_runtime.backend import qpose_availability
            from tools.tool_registry import registry
            pipeline = load_pipeline('cinematic-local')
            registry.discover()
            names = ['local_qwen_image', 'local_minimax_h3', 'video_compose']
            result = {'pipeline': pipeline['name'], 'stages': [s['name'] for s in pipeline['stages']],
                      'tools': {n: registry.get(n).get_status().value for n in names},
                      'pose_transfer': qpose_availability()}
        elif args.action == 'init':
            result = initialize(args.project, args.title)
        elif args.action == 'submit':
            from importlib import import_module
            from tools.tool_registry import registry
            if args.wait is not None and not 1 <= args.wait <= 14400:
                raise ValueError('Wait timeout must be between 1 and 14400 seconds')
            request = read(args.request)
            kind = request.pop('kind')
            module = {'image': 'tools.graphics.local_qwen_image', 'video': 'tools.video.local_minimax_h3'}[kind]
            registry.register_module(import_module(module))
            tool = registry.get(TOOLS[kind])
            outcome = tool.execute(dict(request, project=args.project))
            if not outcome.success:
                raise ValueError(outcome.error or 'Local tool did not accept the job')
            result = outcome.data
            if args.wait is not None:
                print(json.dumps({'job': result['job'], 'state': result['state']}), file=sys.stderr, flush=True)
                result = wait_for_job(args.project, result['job'], args.wait)
                if result.get('wait_timed_out'):
                    print(json.dumps(result, ensure_ascii=True))
                    return 2
        elif args.action == 'import-character':
            result = import_character(args.project, args.scene, args.local_image)
        elif args.action == 'status':
            result = jobs(project_path(args.project))
        elif args.action == 'resume':
            result = project_resume(args.project)
        elif args.action == 'reconcile':
            result = reconcile_job(args.project, args.job, retry=args.retry, close=args.close)
        elif args.action == 'wait':
            result = wait_for_job(args.project, args.job, args.timeout)
            if result.get('wait_timed_out'):
                print(json.dumps(result, ensure_ascii=True))
                return 2
        elif args.action == 'worker':
            result = worker(args.project, args.job)
        elif args.action == 'review':
            result = review(args.project, args.job, args.sha256, args.decision, args.note)
        elif args.action == 'checkpoint':
            result = checkpoint(args.project, args.stage, args.status, read(args.payload), approved=args.approved)
        else:
            result = inventory(args.project, args.jobs)
    except (ValueError, OSError, TypeError, KeyError, CheckpointValidationError) as exc:
        parser.exit(1, f'{str(exc).splitlines()[0]}\n')
    print(json.dumps(result, ensure_ascii=True))
    waited = args.action == 'wait' or (args.action == 'submit' and args.wait is not None)
    return int((waited or args.action == 'worker') and result['state'] != 'complete')


if __name__ == '__main__':
    raise SystemExit(main())
