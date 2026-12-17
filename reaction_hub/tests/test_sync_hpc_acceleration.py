from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path

import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.db import connect as ase_connect
from ase.io import write as ase_write

from ingest.hpc import SlurmSSHClient
from ingest.services import (
    _ingest_remote_summary_for_job,
    _upsert_latest_evaluated_traj_fmax_property,
    sync_hpc_jobs,
)
from ingest.tasks import backfill_ct_plots_task
from jobs.models import HPCSystem, JobRecord, JobStatus
from references.models import CalculationSettingsProfile
from results.models import Artifact, ArtifactKind, ComputedProperty
from workflows.models import WorkflowDefinition, WorkflowRun


def test_slurm_client_discover_run_files_and_first_existing_and_batch_bytes(monkeypatch):
    client = SlurmSSHClient(host="example.org", port=22, username="user")
    run_root = "/work/user/runs/r1"

    def fake_exec(cmd: str) -> str:
        if "find " in cmd and "-printf '%T@|%s|%p\\n'" in cmd:
            return "\n".join(
                [
                    f"100.5|256|{run_root}/DFT/opt_iter_1/active_learning/evaluated.traj",
                    f"200.0|4096|{run_root}/TDDFT_active_learning_shared/scan_endpoints.db",
                    f"150.0|512|{run_root}/DFT/scan_plots/stacked_uvvis.png",
                    f"300.0|128|{run_root}/reaction_hub_summary.json",
                    f"250.0|1024|{run_root}/DFT/orca.out",
                ]
            )
        if "__RH_FIRST_PATH__" in cmd:
            return f"__RH_FIRST_PATH__|{run_root}/reaction_hub_summary.json\n{{\"ok\": true}}"
        if "__RH_GZ_START__" in cmd:
            gz = gzip.compress(b"png-bytes")
            gz_b64 = base64.b64encode(gz).decode("ascii")
            plain_b64 = base64.b64encode(b"plain-bytes").decode("ascii")
            return "\n".join(
                [
                    f"__RH_GZ_START__|{run_root}/a.png",
                    gz_b64,
                    "__RH_GZ_END__",
                    f"__RH_B64_START__|{run_root}/b.txt",
                    plain_b64,
                    "__RH_B64_END__",
                ]
            )
        raise AssertionError(f"unexpected cmd: {cmd}")

    monkeypatch.setattr(client, "exec_checked", fake_exec)

    discovered = client.discover_run_files(run_root)
    assert discovered["evaluated_traj"] == [(100.5, 256, f"{run_root}/DFT/opt_iter_1/active_learning/evaluated.traj")]
    assert discovered["scan_endpoints_db"] == [(200.0, 4096, f"{run_root}/TDDFT_active_learning_shared/scan_endpoints.db")]
    assert discovered["scan_plots"] == [(150.0, 512, f"{run_root}/DFT/scan_plots/stacked_uvvis.png")]
    assert discovered["summary"] == [(300.0, 128, f"{run_root}/reaction_hub_summary.json")]
    assert discovered["orca_out"] == [(250.0, 1024, f"{run_root}/DFT/orca.out")]

    assert client.read_first_existing_text([f"{run_root}/missing.json", f"{run_root}/reaction_hub_summary.json"]) == (
        f"{run_root}/reaction_hub_summary.json",
        '{"ok": true}',
    )
    fetched = client.read_files_bytes([f"{run_root}/a.png", f"{run_root}/b.txt"])
    assert fetched == {f"{run_root}/a.png": b"png-bytes", f"{run_root}/b.txt": b"plain-bytes"}


@pytest.mark.django_db
def test_batch_remote_ingest_dedupes_downloads_and_skips_unchanged_mtime_size(tmp_path: Path, settings):
    settings.REACTION_HUB_REMOTE_CACHE_ROOT = str((tmp_path / "remote_cache").resolve())
    profile = CalculationSettingsProfile.objects.create(name="batch_ingest_profile")
    workflow = WorkflowDefinition.objects.create(name="batch_ingest_wf", code_path="x.py")
    run_root = "/work/user/reaction_hub_runs/batch_ingest_run"
    run = WorkflowRun.objects.create(
        workflow=workflow,
        run_name="batch_ingest_run",
        status="completed",
        working_directory=run_root,
        settings_profile=profile,
    )
    system = HPCSystem.objects.create(name="batch-ingest-hpc", host="example.org", username="user")
    job = JobRecord.objects.create(
        workflow_run=run,
        hpc_system=system,
        scheduler_job_id="701",
        job_name="batch_ingest_job",
        status=JobStatus.COMPLETED,
    )

    db_src = tmp_path / "scan.db"
    with ase_connect(db_src) as db:
        db.write(Atoms("CO", positions=[(0, 0, 0), (0, 0, 1.1)]), iteration=1, total_energy_eV=-10.0)
        db.write(Atoms("CO", positions=[(0, 0, 0), (0, 0, 1.2)]), iteration=2, total_energy_eV=-9.5)
    db_bytes = db_src.read_bytes()
    backup_db_bytes = b"should-not-download-backup"
    plot_bytes = b"png-v1"

    summary_path = f"{run_root}/reaction_hub_summary.json"
    plot_path = f"{run_root}/DFT/scan_plots/stacked_uvvis.png"
    main_db_path = f"{run_root}/TDDFT_active_learning_shared/scan_endpoints.db"
    backup_db_path = f"{run_root}/restart_backup_1/TDDFT_active_learning_shared/scan_endpoints.db"

    summary_payload = {
        "final": {"energy_eV": -10.0},
        "plots": {"stacked_uvvis": plot_path},
    }

    batch_calls: list[list[str]] = []
    remote_files: dict[str, tuple[float, bytes]] = {
        summary_path: (100.0, json.dumps(summary_payload).encode("utf-8")),
        plot_path: (200.0, plot_bytes),
        main_db_path: (300.0, db_bytes),
        backup_db_path: (150.0, backup_db_bytes),
    }

    class _BatchClient:
        def file_exists(self, path: str) -> bool:
            return path in remote_files

        def read_text(self, path: str) -> str:
            return remote_files[path][1].decode("utf-8")

        def discover_run_files(self, run_dir: str, *, include_evaluated_traj: bool = True):
            del run_dir, include_evaluated_traj
            return {
                "evaluated_traj": [],
                "scan_endpoints_db": [
                    (remote_files[main_db_path][0], len(remote_files[main_db_path][1]), main_db_path),
                    (remote_files[backup_db_path][0], len(remote_files[backup_db_path][1]), backup_db_path),
                ],
                "scan_plots": [
                    (remote_files[plot_path][0], len(remote_files[plot_path][1]), plot_path),
                ],
                "summary": [(remote_files[summary_path][0], len(remote_files[summary_path][1]), summary_path)],
                "orca_out": [],
            }

        def read_files_bytes(self, paths: list[str]) -> dict[str, bytes]:
            batch_calls.append(list(paths))
            return {p: remote_files[p][1] for p in paths if p in remote_files}

    client = _BatchClient()
    assert _ingest_remote_summary_for_job(job, client, download_missing_only=False) is True
    assert len(batch_calls) == 1
    assert set(batch_calls[0]) == {main_db_path, plot_path}
    assert backup_db_path not in batch_calls[0]

    # Second run with identical mtime & size must skip remote byte transfer even with download_missing_only=False.
    assert _ingest_remote_summary_for_job(job, client, download_missing_only=False) is True
    assert len(batch_calls) == 1

    # Updating remote plot mtime + size refreshes only the changed plot.
    remote_files[plot_path] = (250.0, b"png-v2-updated")
    assert _ingest_remote_summary_for_job(job, client, download_missing_only=False) is True
    assert len(batch_calls) == 2
    assert batch_calls[1] == [plot_path]
    art = Artifact.objects.get(workflow_run=run, path="DFT/scan_plots/stacked_uvvis.png")
    assert Path(art.metadata["local_cache_path"]).read_bytes() == b"png-v2-updated"


@pytest.mark.django_db
def test_ct_sync_defers_plot_render_and_backfill_renders_once(tmp_path: Path, monkeypatch, settings):
    settings.REACTION_HUB_REMOTE_CACHE_ROOT = str((tmp_path / "remote_cache").resolve())
    profile = CalculationSettingsProfile.objects.create(name="ct_defer_profile")
    workflow = WorkflowDefinition.objects.create(name="ct_defer_wf", code_path="x.py")
    source_run = WorkflowRun.objects.create(
        workflow=workflow,
        run_name="ct_defer_source",
        status="completed",
        working_directory="/work/user/ct_defer_source",
        settings_profile=profile,
    )
    ct_run_root = "/work/user/ct_defer_run"
    ct_run = WorkflowRun.objects.create(
        workflow=workflow,
        run_name="ct_defer_run",
        status="running",
        working_directory=ct_run_root,
        settings_profile=profile,
        metadata={"submission": {"run_mode": "charge_transfer"}},
    )
    system = HPCSystem.objects.create(name="ct-defer-hpc", host="example.org", username="user")
    JobRecord.objects.create(
        workflow_run=ct_run,
        hpc_system=system,
        scheduler_job_id="801",
        job_name="ct_defer_job",
        status=JobStatus.RUNNING,
    )

    summary_payload = {
        "status": "completed",
        "run_type": "charge_transfer",
        "source_run_id": source_run.pk,
        "charge_transfer": {
            "fragment_labels": {"1": "NC", "2": "CO"},
            "fragments_0based": {"1": [0], "2": [1]},
            "fragments_1based": {"1": "1", "2": "2"},
            "ct_states": [],
            "ct_terms": [],
            "ct_spectra": [],
        },
    }
    summary_path = f"{ct_run_root}/reaction_hub_summary.json"
    summary_raw = json.dumps(summary_payload)

    render_calls_services: list[int] = []
    render_calls_spectral: list[int] = []
    monkeypatch.setattr("ingest.services.write_ct_plot_artifacts", lambda r: render_calls_services.append(r.pk) or [])
    monkeypatch.setattr("ingest.spectral.write_ct_plot_artifacts", lambda r: render_calls_spectral.append(r.pk) or [])

    queued: list[int] = []
    monkeypatch.setattr("ingest.tasks.backfill_ct_plots_task.delay", lambda rid: queued.append(rid))

    class _SyncCtClient:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return None

        def query_jobs(self, job_ids):
            return {str(jid): {"state": "COMPLETED"} for jid in job_ids}

        def directories_exist(self, paths):
            return {p: True for p in paths}

        def file_exists(self, path):
            return path == summary_path

        def read_text(self, path):
            return summary_raw

        def discover_run_files(self, run_dir, *, include_evaluated_traj=True):
            del run_dir, include_evaluated_traj
            return {
                "evaluated_traj": [],
                "scan_endpoints_db": [],
                "scan_plots": [],
                "summary": [(100.0, len(summary_raw), summary_path)],
                "orca_out": [],
            }

        def read_files_bytes(self, paths):
            return {}

    summary = sync_hpc_jobs(client_factory=lambda _sys: _SyncCtClient())
    assert summary["ct_plot_backfills_queued"] == 1
    assert queued == [ct_run.pk]
    assert render_calls_services == []

    backfill_ct_plots_task(ct_run.pk)
    assert render_calls_services == []
    assert render_calls_spectral == [source_run.pk]


@pytest.mark.django_db
def test_upsert_latest_evaluated_traj_fmax_uses_trajectory_random_access(tmp_path: Path, monkeypatch):
    profile = CalculationSettingsProfile.objects.create(name="traj_rand_profile")
    workflow = WorkflowDefinition.objects.create(name="traj_rand_wf", code_path="x.py")
    run = WorkflowRun.objects.create(
        workflow=workflow,
        run_name="traj_rand_run",
        working_directory=str(tmp_path),
        settings_profile=profile,
        metadata={"submission": {"run_mode": "single_optimisation"}},
    )
    f1 = Atoms("H2", positions=[(0, 0, 0), (0, 0, 0.74)])
    f1.calc = SinglePointCalculator(f1, energy=-1.0, forces=[[0.1, 0, 0], [-0.1, 0, 0]])
    f2 = Atoms("H2", positions=[(0, 0, 0), (0, 0, 0.78)])
    f2.calc = SinglePointCalculator(f2, energy=-1.1, forces=[[0.42, 0, 0], [-0.42, 0, 0]])
    traj_path = tmp_path / "evaluated.traj"
    ase_write(str(traj_path), [f1, f2], format="traj")

    Artifact.objects.create(
        workflow_run=run,
        kind=ArtifactKind.TRAJECTORY,
        label="trajectory:evaluated.traj",
        path="evaluated.traj",
        metadata={"local_cache_path": str(traj_path)},
    )

    def _forbid_full_read(*args, **kwargs):
        raise AssertionError("ase_read should not be called for .traj random access")

    monkeypatch.setattr("ingest.services.ase_read", _forbid_full_read)
    _upsert_latest_evaluated_traj_fmax_property(run)

    prop = ComputedProperty.objects.get(workflow_run=run, name="latest_evaluated_traj_fmax", unit="eV/A")
    assert prop.value_float == pytest.approx(0.42)
    assert prop.metadata["trajectory_frame_index"] == 1
    assert prop.metadata["trajectory_frame_count"] == 2
