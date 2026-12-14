"""GPU-free regression tests for the local production asset state machine."""
from pathlib import Path
import importlib
import os
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from local_gpu_runtime import production as p
from schemas.artifacts import validate_artifact


class TestProduction(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory(prefix='openmontage-job-qa-'))
        self.root = Path(tmp)
        self.enterContext(patch.object(p, 'PROJECTS', self.root / 'projects'))
        p.initialize('smoke', 'Smoke test')
        self.project = p.project_path('smoke')
        self.cp = self.enterContext(patch.object(p, 'read_checkpoint', return_value={
            'status': 'completed', 'human_approved': True, 'project_id': 'smoke',
            'pipeline_type': 'cinematic-local', 'stage': 'scene_plan',
            'artifacts': {'scene_plan': {'scenes': [{'id': 'shot-01'}, {'id': 'shot-02'}]}},
        }))
        self.spawn = self.enterContext(patch.object(p.subprocess, 'Popen'))
        self.source = self.root / 'test.png'
        Image.new('RGB', (16, 16)).save(self.source)

    def image(self, prompt='test', **opts):
        return p.submit('smoke', 'shot-01', 'image', {'prompt': prompt}, **opts)

    def finish(self, job):
        with patch('local_gpu_runtime.backend.generate', return_value=self.source):
            return p.worker('smoke', job['job'])

    def approve(self, job):
        return p.review('smoke', job['job'], job['sha256'], 'approved')

    def video(self, job):
        return p.submit('smoke', 'shot-01', 'video', {'prompt': 'motion', 'length': 22},
                        bindings={'first_frame': job['job']}, image_to_video=True)

    def test_review_reject_regenerate_then_bind(self):
        first = self.image()
        self.assertEqual(first, self.image())
        self.spawn.assert_called_once()
        first = self.finish(first)
        self.assertEqual(p.jobs(self.project)[0]['state'], 'complete')
        with self.assertRaisesRegex(ValueError, 'approved'):
            self.video(first)
        p.review(self.project.name, first['job'], first['sha256'], 'rejected')
        second = self.finish(self.image('revised', replace=first['job']))
        with self.assertRaisesRegex(ValueError, 'version shown'):
            p.review(self.project.name, second['job'], 'wrong', 'approved')
        self.approve(second)
        vid = self.video(second)
        self.assertEqual(vid, self.video(second))
        self.assertEqual(vid['bindings']['first_frame'], second['job'])
        manifest = p.inventory(self.project.name, [second['job'], second['job']])
        validate_artifact('asset_manifest', manifest)
        self.assertEqual(len(manifest['assets']), 1)
        self.assertEqual(manifest['assets'][0]['id'], second['job'])

    def test_pose_transfer_uses_approved_cross_scene_character_and_job_snapshots(self):
        character = self.finish(p.submit('smoke', 'shot-02', 'image', {'prompt': 'character'}))
        self.approve(character)
        pose_path = self.project / 'assets' / 'poses'
        pose_path.mkdir()
        pose = pose_path / 'pose.webp'
        Image.new('RGB', (16, 16), 'red').save(pose)
        params = {'mode': 'pose_transfer', 'pose_ref': 'assets/poses/pose.webp', 'prompt': 'transfer'}
        request = p.submit('smoke', 'shot-01', 'image', params, bindings={'character_ref': character['job']})
        self.assertEqual(request['pose_sha256'], p.digest(pose))
        self.assertEqual(request['character_sha256'], character['sha256'])
        self.assertEqual(request, p.submit('smoke', 'shot-01', 'image', params,
                                           bindings={'character_ref': character['job']}))
        observed = {}

        def fake_generate(kind, args, _directory):
            observed.update(kind=kind, args=args)
            for key in ('pose_ref', 'character_ref'):
                snap = Path(args[key])
                self.assertEqual(snap.parent.resolve(), p.job_path(self.project, request['job']).parent.resolve())
                self.assertEqual(p.digest(snap), request[key.replace('_ref', '_sha256')])
            return self.source

        with patch('local_gpu_runtime.backend.generate', side_effect=fake_generate):
            result = p.worker('smoke', request['job'])
        self.assertEqual(result['state'], 'complete', result.get('error'))
        self.assertEqual(observed['kind'], 'image')
        self.approve(result)
        manifest = p.inventory('smoke', [result['job']])
        validate_artifact('asset_manifest', manifest)
        self.assertEqual(manifest['metadata']['pose_transfers'][result['job']], {
            'pose_ref': params['pose_ref'], 'pose_sha256': p.digest(pose),
            'character_ref': character['job'], 'character_sha256': character['sha256'],
        })
        Image.new('RGB', (16, 16), 'blue').save(pose)
        with self.assertRaisesRegex(ValueError, 'revision'):
            p.submit('smoke', 'shot-01', 'image', params, bindings={'character_ref': character['job']})
        revision = p.submit('smoke', 'shot-01', 'image', params,
                            bindings={'character_ref': character['job']}, replace=result['job'])
        self.assertNotEqual(revision['pose_sha256'], result['pose_sha256'])
        with self.assertRaisesRegex(ValueError, 'character_ref'):
            p.submit('smoke', 'shot-01', 'image', dict(params, character_ref='evil'),
                     bindings={'character_ref': character['job']})

    def test_pose_transfer_rejects_unapproved_or_changed_sources(self):
        character = self.finish(p.submit('smoke', 'shot-02', 'image', {'prompt': 'character'}))
        pose_path = self.project / 'assets' / 'pose.png'
        Image.new('RGB', (16, 16)).save(pose_path)
        params = {'mode': 'pose_transfer', 'pose_ref': 'assets/pose.png', 'prompt': 'transfer'}
        with self.assertRaisesRegex(ValueError, 'approved'):
            p.submit('smoke', 'shot-01', 'image', params, bindings={'character_ref': character['job']})
        self.approve(character)
        request = p.submit('smoke', 'shot-01', 'image', params, bindings={'character_ref': character['job']})
        Image.new('RGB', (16, 16), 'blue').save(pose_path)
        with patch('local_gpu_runtime.backend.generate') as generate:
            result = p.worker('smoke', request['job'])
        self.assertEqual(result['state'], 'needs_review')
        generate.assert_not_called()

    def test_pose_transfer_checks_bytes_copied_into_snapshot(self):
        role = self.approve(p.import_character('smoke', 'shot-02', self.source))
        pose = self.project / 'assets' / 'pose.png'
        Image.new('RGB', (16, 16)).save(pose)
        job = p.submit('smoke', 'shot-01', 'image',
                       {'mode': 'pose_transfer', 'pose_ref': 'assets/pose.png', 'prompt': 'transfer'},
                       bindings={'character_ref': role['job']})

        def corrupted_copy(_source, snapshot):
            snapshot.write(b'changed while copying')

        with (patch.object(p.shutil, 'copyfileobj', side_effect=corrupted_copy),
              patch('local_gpu_runtime.backend.generate') as generate):
            result = p.worker('smoke', job['job'])
        self.assertEqual(result['state'], 'needs_review')
        self.assertIn('changed while preparing', result['error'])
        generate.assert_not_called()

    def test_character_import_rejects_corrupt_image(self):
        self.source.write_bytes(b'not an image')
        with self.assertRaises(OSError):
            p.import_character('smoke', 'shot-02', self.source)
        self.assertEqual(p.jobs(self.project), [])
        self.assertEqual(list((self.project / 'assets' / 'characters').iterdir()), [])
        self.spawn.assert_not_called()

    def test_character_import_uses_existing_review_and_keeps_shot_versions_separate(self):
        role = p.import_character('smoke', 'shot-02', self.source)
        self.assertEqual(role['review'], 'pending')
        self.assertEqual(role['source_provenance'], {
            'kind': 'local_import', 'filename': self.source.name, 'sha256': p.digest(self.source),
        })
        self.assertEqual(role['sha256'], p.digest(self.project / role['output']))
        self.spawn.assert_not_called()
        pose_path = self.project / 'assets' / 'pose.png'
        Image.new('RGB', (16, 16)).save(pose_path)
        params = {'mode': 'pose_transfer', 'pose_ref': 'assets/pose.png', 'prompt': 'transfer'}
        binding = {'character_ref': role['job']}
        with self.assertRaisesRegex(ValueError, 'approved'):
            p.submit('smoke', 'shot-01', 'image', params, bindings=binding)
        self.approve(role)
        with self.assertRaisesRegex(ValueError, 'shot assets'):
            p.inventory('smoke', [role['job']])
        with self.assertRaisesRegex(ValueError, 'approved image version'):
            p.submit('smoke', 'shot-02', 'video', {'prompt': 'motion'},
                     bindings={'first_frame': role['job']})
        generated = p.submit('smoke', 'shot-02', 'image', {'prompt': 'ordinary shot'})
        self.finish(generated)
        job = p.submit('smoke', 'shot-01', 'image', params, bindings=binding)
        self.assertEqual(self.finish(job)['state'], 'complete')

    def test_pose_transfer_rejects_invalid_paths_and_bindings(self):
        role = self.approve(p.import_character('smoke', 'shot-02', self.source))
        pose_path = self.project / 'assets' / 'pose.png'
        Image.new('RGB', (16, 16)).save(pose_path)
        params = {'mode': 'pose_transfer', 'pose_ref': 'assets/pose.png', 'prompt': 'transfer'}
        binding = {'character_ref': role['job']}
        for invalid in (str(pose_path), 'assets/../assets/pose.png', 'pose.png'):
            with self.subTest(pose_ref=invalid), self.assertRaisesRegex(ValueError, 'project-relative'):
                p.submit('smoke', 'shot-01', 'image', dict(params, pose_ref=invalid), bindings=binding)
        for invalid in ({}, {'first_frame': role['job']}, dict(binding, last_frame=role['job'])):
            with self.subTest(bindings=invalid), self.assertRaisesRegex(ValueError, 'character_ref'):
                p.submit('smoke', 'shot-01', 'image', params, bindings=invalid)
        with self.assertRaisesRegex(ValueError, 'in this project'):
            p.submit('smoke', 'shot-01', 'image', params, bindings={'character_ref': 'some-other-job'})
        with self.assertRaisesRegex(ValueError, 'pose_ref requires'):
            p.submit('smoke', 'shot-01', 'image', {'prompt': 'ordinary', 'pose_ref': params['pose_ref']})
        request = p.submit('smoke', 'shot-01', 'image', params, bindings=binding)
        Image.new('RGB', (16, 16), 'blue').save(self.project / role['output'])
        with patch('local_gpu_runtime.backend.generate') as generate:
            result = p.worker('smoke', request['job'])
        self.assertEqual(result['state'], 'needs_review')
        self.assertIn('Approved character image has changed', result['error'])
        generate.assert_not_called()

    def test_replacing_approved_frame_marks_prior_video_stale(self):
        first = self.approve(self.finish(self.image()))
        video = self.finish(self.video(first))
        self.approve(self.finish(self.image('new', replace=first['job'])))
        self.assertTrue(next(j for j in p.jobs(self.project) if j['job'] == video['job'])['stale_binding'])
        with self.assertRaisesRegex(ValueError, 'superseded'):
            p.inventory('smoke', [video['job']])

    def test_unknown_state_blocks_new_jobs(self):
        job = self.image()
        with patch('local_gpu_runtime.backend.generate', side_effect=OSError('unknown result')):
            self.assertEqual(p.worker('smoke', job['job'])['state'], 'needs_review')
        with self.assertRaisesRegex(ValueError, 'uncertain'):
            self.image('retry', replace=job['job'])
        self.spawn.assert_called_once()

    def test_wait_returns_durable_terminal_state(self):
        job = self.image()
        with patch('local_gpu_runtime.backend.generate', return_value=self.source):
            completed = p.worker('smoke', job['job'])
        self.assertEqual(p.wait_for_job('smoke', job['job'], 1), completed)
        self.assertNotIn('wait_timed_out', completed)

    def test_wait_timeout_is_explicit_and_resume_keeps_same_job_id(self):
        job = self.image()
        with patch('local_gpu_runtime.production.time.monotonic', side_effect=[10.0, 12.0]), \
             patch('local_gpu_runtime.production.time.sleep'):
            timed_out = p.wait_for_job('smoke', job['job'], 1)
        self.assertTrue(timed_out['wait_timed_out'])
        self.assertEqual(timed_out['state'], 'queued')
        self.assertEqual(timed_out['job'], job['job'])
        self.assertEqual(p.read(p.job_path(self.project, job['job']))['state'], 'queued')

        with patch('local_gpu_runtime.backend.generate', return_value=self.source):
            completed = p.worker('smoke', job['job'])
        resumed = p.wait_for_job('smoke', job['job'], 1)
        self.assertEqual(resumed['state'], 'complete')
        self.assertEqual(resumed['job'], timed_out['job'])
        self.assertEqual(resumed, completed)

    def test_checkpoint_rejects_missing_approval_and_predecessors(self):
        scene_plan = {'version': '1.0', 'scenes': [{'id': 'shot-01', 'type': 'generated',
                      'description': 'A synthetic shot', 'start_seconds': 0, 'end_seconds': 1}]}
        with self.assertRaisesRegex(p.CheckpointValidationError, 'GATE VIOLATION'):
            p.checkpoint('smoke', 'scene_plan', 'completed', {'scene_plan': scene_plan})
        with self.assertRaisesRegex(p.CheckpointValidationError, 'PREREQUISITE VIOLATION'):
            p.checkpoint('smoke', 'scene_plan', 'completed', {'scene_plan': scene_plan}, approved=True)

    def test_project_resume_uses_cinematic_local_stage_order(self):
        result = p.project_resume('smoke')
        self.assertEqual(result['pipeline'], 'cinematic-local')
        self.assertEqual(result['next_stage'], 'research')
        self.assertEqual(result['jobs'], [])

    def test_project_resume_exposes_unapproved_checkpoint_without_advancing(self):
        proposal = {'status': 'awaiting_human', 'human_approved': False, 'project_id': 'smoke',
                    'pipeline_type': 'cinematic-local', 'stage': 'proposal', 'artifacts': {}}
        def completed(stages, project_id, pipeline_type):
            return ['research']

        def checkpoint(projects, project_id, stage):
            return proposal if stage == 'proposal' else None

        with (patch('lib.checkpoint.get_completed_stages', side_effect=completed),
              patch('local_gpu_runtime.production.read_checkpoint', side_effect=checkpoint),
              patch.object(p, 'project_path', return_value=self.project)):
            result = p.project_resume('smoke')
        self.assertEqual(result['next_stage'], 'proposal')
        self.assertEqual(result['checkpoint']['status'], 'awaiting_human')
        self.assertFalse(result['checkpoint']['human_approved'])

    def test_generic_project_init_supports_local_jobs(self):
        from lib.checkpoint import init_project
        init_project('generic', title='Generic', pipeline_type='cinematic-local', pipeline_dir=p.PROJECTS)
        project = p.PROJECTS / 'generic'
        self.cp.return_value = {
            'status': 'completed', 'human_approved': True, 'project_id': 'generic',
            'pipeline_type': 'cinematic-local', 'stage': 'scene_plan',
            'artifacts': {'scene_plan': {'scenes': [{'id': 'shot-01'}]}},
        }
        result = p.submit('generic', 'shot-01', 'image', {'prompt': 'test'})
        self.assertEqual(result['state'], 'queued')
        self.assertTrue(p.job_path(project, result['job']).is_file())

    def test_submit_persists_launcher_pid_and_returns_same_job_without_respawn(self):
        self.spawn.return_value.pid = 12345
        first = self.image()
        self.assertEqual(first['launcher_pid'], 12345)
        self.assertEqual(p.read(p.job_path(self.project, first['job'])), first)
        self.assertEqual(self.image(), first)
        self.spawn.assert_called_once()

    def test_spawned_worker_receives_absolute_projects_root(self):
        job_path = self.project / 'local-jobs' / 'job-id' / 'job.json'
        job_path.parent.mkdir(parents=True)
        p._spawn_worker('smoke', 'job-id', job_path)
        environment = self.spawn.call_args.kwargs['env']
        self.assertEqual(environment['OPENMONTAGE_PROJECTS_DIR'], str(p.PROJECTS.resolve()))
        self.assertTrue(Path(environment['OPENMONTAGE_PROJECTS_DIR']).is_absolute())

    def test_local_projects_root_is_absolute_across_worker_cwd(self):
        from lib import paths
        from local_gpu_runtime import production
        relative = os.path.relpath(self.root / 'relative-projects', paths.REPO_ROOT)
        try:
            with patch.dict(os.environ, {'OPENMONTAGE_PROJECTS_DIR': relative}):
                configured_paths = importlib.reload(paths).PROJECTS_DIR
                configured_runtime = importlib.reload(production).PROJECTS
            self.assertTrue(configured_paths.is_absolute())
            self.assertEqual(configured_paths, (self.root / 'relative-projects').resolve())
            self.assertEqual(configured_runtime, configured_paths)
        finally:
            importlib.reload(paths)
            importlib.reload(production)

    def test_reconcile_queued_close_fences_delayed_worker_and_allows_read_without_scheduler(self):
        job = self.image()
        with patch.object(p, '_scheduler_is_idle', return_value=False):
            observed = p.reconcile_job('smoke', job['job'])
            self.assertTrue(observed['close_available'])
            closed = p.reconcile_job('smoke', job['job'], close=True)
        self.assertEqual(closed['state'], 'failed')
        self.assertEqual(p.worker('smoke', job['job'])['state'], 'failed')
        self.spawn.assert_called_once()

    def test_reconcile_refuses_unknown_and_running_gpu_jobs(self):
        job = self.image()
        record_path = p.job_path(self.project, job['job'])
        record = p.read(record_path)
        record.update(state='needs_review', pid=999999, backend_entered=True)
        p.write(record_path, record)
        with patch.object(p, '_scheduler_is_idle', return_value=True):
            with self.assertRaisesRegex(ValueError, 'outcome may be unknown'):
                p.reconcile_job('smoke', job['job'], close=True)
        self.assertEqual(p.read(record_path)['state'], 'needs_review')

    def test_reconcile_retry_requires_exited_launcher_and_idle_scheduler(self):
        job = self.image()
        record_path = p.job_path(self.project, job['job'])
        record = p.read(record_path)
        record['launcher_pid'] = 7654321
        p.write(record_path, record)
        with (patch.object(p, '_worker_alive', return_value=True),
              patch.object(p, '_scheduler_is_idle', return_value=True)):
            with self.assertRaisesRegex(ValueError, 'alive'):
                p.reconcile_job('smoke', job['job'], retry=True)
        with (patch.object(p, '_worker_alive', return_value=False),
              patch.object(p, '_scheduler_is_idle', return_value=False)):
            with self.assertRaisesRegex(ValueError, 'retry is blocked'):
                p.reconcile_job('smoke', job['job'], retry=True)
        self.assertEqual(self.spawn.call_count, 1)

    def test_plan_and_binding_guards(self):
        self.cp.return_value = None
        with self.assertRaisesRegex(ValueError, 'Scene plan'):
            self.image()
        with self.assertRaisesRegex(ValueError, 'approval bindings'):
            p.submit('smoke', 'shot-01', 'video', {'prompt': 'motion', 'first_frame': 'raw.png'})
        self.spawn.assert_not_called()


if __name__ == '__main__':
    unittest.main()
