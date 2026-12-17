# CPLAS Agent Glossary

First go-to routing map after `AGENTS.md` / `GEMINI.md`. Use listed entry point directly; do not invent tasks, scripts, or direct SSH checks.
**Lookup rule:** Resolve missing `JobRecord.id`, `WorkflowRun.id`, `Artifact.id`, or `HPCSystem.name` from local SQLite DB/cache first; ask only if multiple matches or required chemistry parameters are ambiguous. All `reaction_hub` Python/Django commands run from `reaction_hub/` using `..\.venv\Scripts\python.exe`.

## 1. HPC, Jobs & Ingest

| Phrases / Synonyms | Entry Point | Required Input | Rule / Doc |
| --- | --- | --- | --- |
| "check job", "why did it fail", "tail log", "job status" | `jobs.tasks.enqueue_analysis_request("job_diagnostics", {"job_id": id, "tail_lines": 200})` | Local `JobRecord.id` | `AGENTS.md` -> HPC Inspection; read cached JSON artifact |
| "cancel job", "scancel", "stop slurm job" | `jobs.tasks.enqueue_analysis_request("job_cancel", {"job_id": id, "expected_scheduler_job_id": slurm_id})` | `JobRecord.id`, `scheduler_job_id` | Never run direct SSH `scancel` |
| "ingest artifact", "pull artifact", "download remote file" | `workflows.tasks.enqueue_artifact_ingest(run_id, artifact_id)` | `WorkflowRun.id`, `Artifact.id` | Registered artifacts only (`reaction_hub/workflows/tasks.py`) |
| "sync hpc", "poll slurm", "refresh job states" | `manage.py sync_hpc_jobs` (or Celery `jobs.tasks.sync_hpc_jobs_task`) | Active `HPCSystem` rows (`TRH408`, `FALCON`) | `reaction_hub/docs/operations.md` |
| "ingest outputs", "scan runs", "import run folder" | `manage.py ingest_workflow_outputs --workflow-root <dir>` | Persistent local run root | `reaction_hub/docs/operations.md` |
| "deploy to HPC", "update code on cluster", "gitupdate" | `gitupdate` via configured non-interactive SSH profile | Target system (`TRH408` / `FALCON`) | `AGENTS.local.md` |
| "submit form", "new job UI", "API", "export CSV" | `/jobs/submit/`, `/api/*`, `/results/export/dashboard.csv` | Web form / query params | `reaction_hub/docs/submission_guide.md`, `api.md` |
| "start morning stack", "start worker/beat/redis" | `scripts\start_day.bat` (user-run; Startup `.lnk`) | User terminal / logon | User owns worker process; agents never launch/kill Celery |

## 2. QM & Reaction Hub Workflows (`jobs.tasks.enqueue_analysis_request`)

| Phrases / Synonyms | Operation & Entry Point | Required Input | Rule / Doc |
| --- | --- | --- | --- |
| "DFT opt", "relax geometry", "single optimisation" | `"dft_optimisation"` / `enqueue_dft_optimisation` | `source_run_id` | Opt: `image_index`, `structure_xyz`, `hpc_name`, `fmax` |
| "DFT NEB", "ground-state MEP", "ML-NEB" | `"dft_mlneb"` / `enqueue_dft_mlneb` | `source_run_id` | Opt: `final_run_id`, `band_artifact_id`, `hpc_name` |
| "TDDFT NEB", "excited-state MEP", "excited ML-NEB" | `"tddft_mlneb"` / `enqueue_tddft_mlneb` | `source_run_id`, `target_wavelength_nm` | Opt: `final_run_id`, `nroots` |
| "dimer", "TS refinement", "saddle search", "excited dimer" | `"dimer_refine"` / `enqueue_dimer_refinement` | `source_run_id` | `backend` (`dft`/`tddft`), `root_state`, `CO_OXIDATION_WORKFLOW.md` |
| "TS frequencies", "NumFreq", "engrad", "excited gradient" | `"ts_vibrations_gradient"` / `enqueue_ts_vibrations_gradient` | `source_run_id` | Opt: `iroot`, `nroots`, `ground_state_only`, `relax_endpoints` |
| "targeted TDDFT", "excited minimum", "relax S_n" | `"targeted_tddft_optimisation"` | `source_run_id`, `target_wavelength_nm`, `nroots` | Opt: `iroot`, `qos`, `hpc_name` |
| "frozen cluster", "bare cluster spectrum" | `"frozen_cluster_spectrum"` | `source_run_id`, `system_charge` (`-1`/`0`), `nroots` (`1..40`) | `reaction_hub/protocols/FULL_CT_WORKUP_PROTOCOL.md` |
| "full CT workup", "CT spectrum + IFCT + Mulliken" | `"full_ct_workup"` / `enqueue_full_ct_workup` | `source_run_id` | Opt: `force`, `hpc_name`; `FULL_CT_WORKUP_PROTOCOL.md` |
| "Mulliken recovery", "recover ground charges" | `"mulliken_recovery"` / `enqueue_mulliken_recovery` | `source_run_id` | Short queue (`20m`, max 4 active); keep Löwdin separate |
| "density analysis", "CDD", "NTO", "IFCT only" | `"density_analysis"` | `source_run_id`, `ct_run_id` | Opt: `excitation_numbers`, `ifct_only`, `nto_population_only`, `retain_cubes` |
| "MEP snapshots", "UV-vis along path", "pad MEP" | `"mep_uvvis_snapshots"` | `source_run_id` | Fixed-geometry optical snapshots (`CO_OXIDATION_WORKFLOW.md`) |
| "state tracking", "track roots along MEP", "CDD GIF" | `"mep_state_tracking"` / `enqueue_mep_state_tracking` | `source_run_id` | Opt: `image_run_ids`, `image_directories`, `root_state` |

## 3. MACE, Similarity & Dataset Prep

| Phrases / Synonyms | Entry Point | Required Input | Rule / Doc |
| --- | --- | --- | --- |
| "MACE batch opt", "relax xyz with MACE" | `.venv\Scripts\python.exe -m similarity.run.mace_batch_optimisation <file>` | ASE-readable trajectory/xyz | `README.md`; MPI Slurm: `similarity.workflows.mace_mpi_entry` |
| "co-adsorbate workflow", "adsorbate placement", "REMatch filter" | `similarity.workflows.coadsorbate_similarity.run_coadsorbate_similarity_workflow` | Host `Atoms` + adsorbates | `utilities/similarity/coadsorbate_workflow.md`, `coadsorbate_workflow.py` |
| "alloy growth", "cluster growth", "mixing energy" | `utilities/similarity/alloy_nanocluster_growth_workflow.py` | Cluster / species config | `utilities/similarity/alloy_nanocluster_growth_workflow.md` |
| "zeolite workflow", "COM adsorbate" | `utilities/similarity/zeolite_com_workflow.py` | Zeolite + adsorbate inputs | `utilities/similarity/zeolite_com_workflow.md` |
| "extract MACE dataset", "sample evaluated.traj" | `.venv\Scripts\python.exe cats\working_directory\evaluated_traj_to_xyz.py <dir>` | Cache/run root | `README.md` -> MACE Dataset Utilities |
| "split dataset", "train/val/test xyz" | `.venv\Scripts\python.exe cats\working_directory\split_xyz_dataset.py <xyz>` | Combined `.xyz` | `README.md` (80/10/10 split) |
| "trajectory screener", "curate trajectory GUI" | `gui_tools.screener_core.run_screening_workflow` / `.venv\Scripts\python.exe gui_tools\mace_trajectory_screener_gui.py` | Combined `.xyz`/`.traj` | **Prefer screened datasets** (`docs/mace_trajectory_screening_protocol.md`) over raw trajectories for MACE fine-tuning |
| "Au subgroup discovery", "SGD search", "Pareto rules" | `reaction_hub/scripts/prepare_au_subgroups.py`, `run_au_subgroups.py`, `au_subgroup_pareto.py` | Report dir + `db.sqlite3` | `reaction_hub/docs/au_subgroup_discovery.md` |
| "backfill spectra", "backfill references" | `manage.py backfill_spectral_data`, `manage.py backfill_references` | Local DB | `reaction_hub/README.md` |

## 4. Rendering, Geometry, Spectra & Conventions

| Phrases / Synonyms | Entry Point | Required Input | Rule / Doc |
| --- | --- | --- | --- |
| "render structure", "POV-Ray figure", "manuscript structure" | `cats.multiwfn.nto_povray.render_structure_povray` / `render_pov_scene` (`/NR /RENDER <ini> /EXIT`) | Source coordinates / `.pov`+`.ini` | `AGENTS.md`, `docs/povray_windows_rendering.md`; no Matplotlib structure fallback |
| "geometry analysis", "binding motif", "active site", "site CN", "rank candidates" | `cats.geometry.analyze_adsorbate_geometry` / `summarize_structures` (`python -m cats.geometry <file>`) | `Atoms` or `.db`/`.traj`/`.xyz` | Wraps `carmm.analyse` (`neighbours`, `surface_coordination`, `calculate_molecules`) |
| "coordination number", "nearest neighbours", "surface CN" | `carmm.analyse.neighbours.neighbours` / `surface_coordination` | `Atoms` | Collapse non-contiguous tags (`set_tags(0)`) if using `surface_coordination` |
| "bond lengths", "chelation", "abnormal bonds", "angles", "molecules" | `carmm.analyse.bonds`, `carmm.analyse.angles`, `carmm.analyse.molecules.calculate_molecules` | `Atoms` | Existing `carmm.analyse` primitives (`mic=True` periodic support) |
| "render SVG/GIF", "xyzrender", "Cairo DLL error" | `xyzrender` + `utilities\platforms\windows_rendering\configure_venv_gtk.ps1` | `.xyz`/`.traj` + GTK root | `utilities/platforms/windows_rendering/README.md` |
| "stacked UV-vis", "extract UV spectrum" | `cats.visualise.uvvis.plot_uv_spectra_stacked` / `extract_uv_spectrum` | Spectral data / ORCA outs | `reaction_hub/protocols/CO_OXIDATION_WORKFLOW.md` |
| "Eads", "Ed", "Eint", "adsorption/distortion/interaction energy" | `results.services.upsert_adsorption_energy_for_run` | Completed run + references | `reaction_hub/docs/energy_terms.md` |
| "CO oxidation protocol", "CT workup protocol" | Order, fragment & gate rules (not auto-validators) | Campaign runs / artifacts | `reaction_hub/protocols/CO_OXIDATION_WORKFLOW.md`, `FULL_CT_WORKUP_PROTOCOL.md` |

## 5. Local DB Queries (Read-Only, Run From `reaction_hub/`)

| Phrases / Lookup | ORM Model & Key Fields | Gotchas / Notes |
| --- | --- | --- |
| "query DB", "lookup run/job" | `cd reaction_hub` then `..\.venv\Scripts\python.exe manage.py shell -c "..."` | Never query from repo root (root `db.sqlite3` lacks app tables) |
| "find Eads / Ed / Eint" | `results.models.AdsorptionEnergyResult` (`adsorption_energy_eV`, `metadata`) | `Ed`/`Eint` in `metadata['ed_energy_eV']` or `cluster_distortion_energy_eV`, `eint_energy_eV` or `adsorbate_cluster_interaction_energy_eV` |
| "get structure / formula / SP energy" | `results.models.ComputedProperty` (`workflow_run`, `name`, `value_float`/`value_text`, `metadata`) | `final_structure_snapshot` stores coords in `metadata['symbols']` + `metadata['positions_A']`; `final_structure_formula` in `value_text` |
| "list campaigns / runs / jobs / files" | `WorkflowRun`, `CampaignRun`, `JobRecord`, `Artifact` | Active HPCs: `HPCSystem.objects.filter(is_active=True)`; local files in `Artifact.metadata['local_cache_path']` |
| "list reference clusters / adsorbates" | `references.models.ReferenceNanocluster`, `ReferenceAdsorbate` | `ReferenceNanocluster` uses `composition` (not `formula`); `ReferenceAdsorbate` uses `formula` |
