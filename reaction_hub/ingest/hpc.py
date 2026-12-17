from __future__ import annotations

import base64
from dataclasses import dataclass
import gzip
from pathlib import PurePosixPath
import shlex

from django.conf import settings

from core.openssh import OpenSSHClient


@dataclass
class SlurmJobSnapshot:
    job_id: str
    state: str
    runtime: str = ""
    name: str = ""
    workdir: str = ""
    exit_code: str = ""


class SlurmSSHClient:
    def __init__(self, host: str, port: int, username: str, ssh_key_path: str = ""):
        self.host = host
        self.port = port
        self.username = username
        self.ssh_key_path = ssh_key_path
        self._client: OpenSSHClient | None = None

    def __enter__(self) -> "SlurmSSHClient":
        client = OpenSSHClient(
            host=self.host,
            port=self.port,
            username=self.username,
            ssh_key_path=self.ssh_key_path,
            timeout=15,
            force_tty=settings.REACTION_HUB_SSH_FORCE_TTY,
            batch_mode=settings.REACTION_HUB_SSH_BATCH_MODE,
            use_clean_bash=settings.REACTION_HUB_SSH_CLEAN_BASH,
            bash_path=settings.REACTION_HUB_SSH_BASH_PATH,
        )
        self._client = client
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._client is not None:
            self._client.close()
            self._client = None

    def _run(self, command: str) -> tuple[str, str, int]:
        if self._client is None:
            raise RuntimeError("SSH client not connected")
        result = self._client.run(command)
        return result.stdout, result.stderr, result.returncode

    def exec_checked(self, command: str) -> str:
        if self._client is None:
            raise RuntimeError("SSH client not connected")
        return self._client.exec_checked(command)

    def file_exists(self, remote_path: str) -> bool:
        path_q = shlex.quote(str(remote_path))
        out = self.exec_checked(f"if [ -f {path_q} ]; then echo 1; else echo 0; fi")
        return out.strip() == "1"

    def directory_exists(self, remote_path: str) -> bool:
        path_q = shlex.quote(str(remote_path))
        out = self.exec_checked(f"if [ -d {path_q} ]; then echo 1; else echo 0; fi")
        return out.strip() == "1"

    def directories_exist(self, remote_paths: list[str]) -> dict[str, bool]:
        unique_paths: list[str] = []
        seen: set[str] = set()
        for raw in remote_paths:
            value = str(raw or "").strip()
            if not value or value in seen:
                continue
            seen.add(value)
            unique_paths.append(value)
        if not unique_paths:
            return {}

        results: dict[str, bool] = {}
        chunk_size = 128
        for start in range(0, len(unique_paths), chunk_size):
            chunk = unique_paths[start : start + chunk_size]
            quoted = " ".join(shlex.quote(path) for path in chunk)
            cmd = (
                f"for p in {quoted}; do "
                "if [ -d \"$p\" ]; then printf '%s|1\\n' \"$p\"; "
                "else printf '%s|0\\n' \"$p\"; fi; "
                "done"
            )
            out = self.exec_checked(cmd)
            for line in out.splitlines():
                text = line.strip()
                if not text or "|" not in text:
                    continue
                path_text, flag = text.rsplit("|", 1)
                results[path_text] = flag.strip() == "1"

        for path in unique_paths:
            if path in results:
                continue
            try:
                results[path] = self.directory_exists(path)
            except Exception:
                continue
        return results

    def read_text(self, remote_path: str) -> str:
        path_q = shlex.quote(str(remote_path))
        return self.exec_checked(f"cat {path_q}")

    def read_first_existing_text(self, remote_paths: list[str]) -> tuple[str, str] | None:
        """Return (path, text) for the first existing remote file in one SSH call."""
        unique = [str(p or "").strip() for p in dict.fromkeys(remote_paths) if str(p or "").strip()]
        if not unique:
            return None
        marker = "__RH_FIRST_PATH__"
        quoted = " ".join(shlex.quote(path) for path in unique)
        cmd = (
            f"for p in {quoted}; do "
            f"if [ -f \"$p\" ]; then printf '{marker}|%s\\n' \"$p\"; cat -- \"$p\"; break; fi; "
            "done"
        )
        out = str(self.exec_checked(cmd))
        idx = out.find(f"{marker}|")
        if idx < 0:
            return None
        body = out[idx + len(marker) + 1 :]
        if "\n" not in body:
            return body.strip(), ""
        matched_path, content = body.split("\n", 1)
        return matched_path.strip(), content

    def discover_run_files(
        self,
        run_dir: str,
        *,
        include_evaluated_traj: bool = True,
    ) -> dict[str, list[tuple[float | None, int | None, str]]]:
        """Collect remote run output paths with mtime and byte size in one find call."""
        buckets: dict[str, list[tuple[float | None, int | None, str]]] = {
            "evaluated_traj": [],
            "scan_endpoints_db": [],
            "scan_plots": [],
            "summary": [],
            "orca_out": [],
        }
        run_dir_text = str(run_dir or "").strip()
        if not run_dir_text:
            return buckets

        predicates = [
            "-path '*/scan_endpoints.db'",
            "-path '*/scan_plots/*.png'",
            "-path '*/scan_plots/*.jpg'",
            "-path '*/scan_plots/*.jpeg'",
            "-path '*/scan_plots/*.svg'",
            "-path '*/final_tddft_spectrum/*.png'",
            "-path '*/final_tddft_spectrum/*.jpg'",
            "-path '*/final_tddft_spectrum/*.jpeg'",
            "-path '*/final_tddft_spectrum/*.svg'",
            "-path '*/final_tddft_spectrum/*.csv'",
            "-name 'reaction_hub_summary.json'",
            "-name 'orca.out'",
        ]
        if include_evaluated_traj:
            predicates.insert(0, "-path '*/active_learning/evaluated.traj'")
        cmd = (
            f"find {shlex.quote(run_dir_text)} -type f \\( "
            + " -o ".join(predicates)
            + " \\) -printf '%T@|%s|%p\\n' 2>/dev/null || true"
        )
        try:
            out = str(self.exec_checked(cmd))
        except Exception:
            return buckets

        for raw_line in out.splitlines():
            line = raw_line.strip()
            if not line or "|" not in line:
                continue
            parts = line.split("|", 2)
            if len(parts) != 3:
                continue
            mtime_text, size_text, path_text = parts
            path_text = path_text.strip()
            if not path_text.startswith("/"):
                continue
            try:
                mtime_val: float | None = float(mtime_text.strip())
            except ValueError:
                mtime_val = None
            try:
                size_val: int | None = int(size_text.strip())
            except ValueError:
                size_val = None
            entry = (mtime_val, size_val, path_text)
            posix_path = PurePosixPath(path_text)
            name = posix_path.name
            suffix = posix_path.suffix.lower()
            if path_text.endswith("/active_learning/evaluated.traj"):
                buckets["evaluated_traj"].append(entry)
            elif name == "scan_endpoints.db":
                buckets["scan_endpoints_db"].append(entry)
            elif name == "reaction_hub_summary.json":
                buckets["summary"].append(entry)
            elif name == "orca.out":
                buckets["orca_out"].append(entry)
            elif (
                "/scan_plots/" in path_text and suffix in {".png", ".jpg", ".jpeg", ".svg"}
            ) or (
                "/final_tddft_spectrum/" in path_text and suffix in {".png", ".jpg", ".jpeg", ".svg", ".csv"}
            ):
                buckets["scan_plots"].append(entry)

        for rows in buckets.values():
            rows.sort(key=lambda item: (-(item[0] or 0.0), item[2]))
        return buckets

    def read_files_bytes(self, remote_paths: list[str]) -> dict[str, bytes]:
        """Fetch multiple remote files via batched gzip+base64 transfer."""
        unique = [str(p or "").strip() for p in dict.fromkeys(remote_paths) if str(p or "").strip()]
        if not unique:
            return {}

        results: dict[str, bytes] = {}
        gz_start = "__RH_GZ_START__|"
        gz_end = "__RH_GZ_END__"
        b64_start = "__RH_B64_START__|"
        b64_end = "__RH_B64_END__"

        def _parse_batch_output(text: str) -> None:
            current_path = ""
            current_gzip = False
            chunks: list[str] = []
            for raw_line in text.splitlines():
                line = raw_line.rstrip("\r")
                if line.startswith(gz_start):
                    current_path = line[len(gz_start) :].strip()
                    current_gzip = True
                    chunks = []
                elif line.startswith(b64_start):
                    current_path = line[len(b64_start) :].strip()
                    current_gzip = False
                    chunks = []
                elif line in {gz_end, b64_end}:
                    if current_path:
                        encoded = "".join(chunks).strip()
                        try:
                            raw_bytes = base64.b64decode(encoded.encode("ascii"), validate=False) if encoded else b""
                            results[current_path] = gzip.decompress(raw_bytes) if current_gzip else raw_bytes
                        except Exception:
                            pass
                    current_path = ""
                    chunks = []
                elif current_path:
                    chunks.append(line.strip())

        chunk_size = 24
        for start in range(0, len(unique), chunk_size):
            batch = unique[start : start + chunk_size]
            quoted = " ".join(shlex.quote(path) for path in batch)
            cmd = (
                "__rh_gz=0; if command -v gzip >/dev/null 2>&1; then __rh_gz=1; fi; "
                f"for p in {quoted}; do "
                "if [ -f \"$p\" ] && [ -r \"$p\" ]; then "
                "if [ \"$__rh_gz\" -eq 1 ]; then "
                f"printf '{gz_start}%s\\n' \"$p\"; "
                "gzip -c -- \"$p\" | base64 | tr -d '\\n'; "
                f"printf '\\n{gz_end}\\n'; "
                "else "
                f"printf '{b64_start}%s\\n' \"$p\"; "
                "base64 < \"$p\" | tr -d '\\n'; "
                f"printf '\\n{b64_end}\\n'; "
                "fi; "
                "fi; "
                "done"
            )
            try:
                _parse_batch_output(str(self.exec_checked(cmd)))
            except Exception:
                for path in batch:
                    if path in results:
                        continue
                    try:
                        single_cmd = (
                            f"printf '{b64_start}%s\\n' {shlex.quote(path)}; "
                            f"base64 < {shlex.quote(path)} | tr -d '\\n'; "
                            f"printf '\\n{b64_end}\\n'"
                        )
                        _parse_batch_output(str(self.exec_checked(single_cmd)))
                    except Exception:
                        continue
        return results

    def query_jobs(self, job_ids: list[str]) -> dict[str, dict]:
        if not job_ids:
            return {}

        def _is_invalid_job_lookup_error(text: str) -> bool:
            lowered = str(text or "").strip().lower()
            if not lowered:
                return False
            return "invalid job id" in lowered or "slurm_load_jobs error" in lowered

        def _sacct_job_id_candidates(raw_job_id: str) -> list[str]:
            job_id_text = str(raw_job_id or "").strip()
            if not job_id_text:
                return []

            candidates: list[str] = []
            base = job_id_text.split(".", 1)[0]
            plus_trimmed = base.split("+", 1)[0]
            candidates.extend([job_id_text, base, plus_trimmed])
            if "_" in plus_trimmed:
                array_root = plus_trimmed.split("_", 1)[0]
                candidates.append(array_root)

            unique: list[str] = []
            seen: set[str] = set()
            for candidate in candidates:
                value = str(candidate or "").strip()
                if not value or value in seen:
                    continue
                seen.add(value)
                unique.append(value)
            return unique

        def _parse_scontrol_snapshot(line: str) -> dict[str, str]:
            fields: dict[str, str] = {}
            for token in str(line or "").strip().split():
                if "=" not in token:
                    continue
                key, value = token.split("=", 1)
                fields[key] = value
            job_id_text = str(fields.get("JobId") or fields.get("JobIdRaw") or "").strip()
            if not job_id_text:
                return {}
            return {
                "job_id": job_id_text,
                "state": str(fields.get("JobState") or "").strip(),
                "runtime": str(fields.get("RunTime") or "").strip(),
                "name": str(fields.get("JobName") or "").strip(),
                "workdir": str(fields.get("WorkDir") or "").strip(),
                "exit_code": str(fields.get("ExitCode") or "").strip(),
            }

        username_text = str(getattr(self, "username", "") or "").strip()
        username_flag = f"-u {shlex.quote(username_text)}" if username_text else ""
        cmd = f"squeue {username_flag} -h -o '%i|%T|%M|%j|%Z'"
        out, err, code = self._run(cmd)
        if code != 0:
            id_csv = ",".join(sorted(set(job_ids)))
            cmd = f"squeue -h -o '%i|%T|%M|%j|%Z' -j {shlex.quote(id_csv)}"
            out, err, code = self._run(cmd)
            if code != 0:
                combined_error = "\n".join(part for part in (str(err or "").strip(), str(out or "").strip()) if part)
                if not _is_invalid_job_lookup_error(combined_error):
                    raise RuntimeError(f"squeue failed: {combined_error}")

        snapshots: dict[str, dict] = {}
        for line in out.splitlines():
            parts = line.strip().split("|")
            if len(parts) < 5:
                continue
            job_id, state, runtime, name, workdir = parts[:5]
            snapshots[job_id] = {
                "job_id": job_id,
                "state": state,
                "runtime": runtime,
                "name": name,
                "workdir": workdir,
            }

        missing = [jid for jid in job_ids if jid not in snapshots]
        if missing:
            missing_csv = ",".join(sorted({str(jid).strip() for jid in missing if str(jid).strip()}))
            sacct_cmd = (
                f"sacct -n -P -X -j {shlex.quote(missing_csv)} "
                "-o JobID,State,Elapsed,JobName,WorkDir,ExitCode"
            )
            sacct_out, sacct_err, sacct_code = self._run(sacct_cmd)
            sacct_err_lower = f"{sacct_err}\n{sacct_out}".lower()
            sacct_disabled = (
                sacct_code == 127
                or "accounting storage is disabled" in sacct_err_lower
                or "command not found" in sacct_err_lower
            )
            if sacct_code != 0 and missing_csv and not sacct_disabled:
                sacct_cmd = (
                    f"sacct -n -P -j {shlex.quote(missing_csv)} "
                    "-o JobID,State,Elapsed,JobName,WorkDir,ExitCode"
                )
                sacct_out, _sacct_err, sacct_code = self._run(sacct_cmd)
            if sacct_code != 0:
                sacct_out = ""
            missing_set = set(missing)
            selected_rows: dict[str, tuple[tuple[int, int], dict[str, str]]] = {}

            def _state_rank(raw_state: str) -> int:
                state = (raw_state or "").strip().upper()
                if not state:
                    return 0
                primary = state.split()[0]
                if primary in {"F", "FAILED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY"}:
                    return 40
                if primary in {"CA", "CANCELLED", "CANCELLED+"} or primary.startswith("CANCELLED"):
                    return 35
                if primary in {"R", "RUNNING", "COMPLETING"}:
                    return 30
                if primary in {"PD", "PENDING", "CONFIGURING", "S", "SUSPENDED"}:
                    return 20
                if primary in {"CD", "COMPLETED"}:
                    return 10
                return 0

            for line in sacct_out.splitlines():
                parts = line.strip().split("|")
                if len(parts) < 6:
                    continue
                job_id, state, runtime, name, workdir, exit_code = parts[:6]
                job_id_text = str(job_id or "").strip()
                if not job_id_text:
                    continue
                matching_job_ids = [
                    candidate for candidate in _sacct_job_id_candidates(job_id_text) if candidate in missing_set
                ]
                if not matching_job_ids:
                    continue
                base_job_id = matching_job_ids[0]

                # Prefer the exact parent row (e.g. "12585898") over sub-rows
                # (e.g. "12585898.batch", "12585898.0"), and within each class
                # prefer more severe states.
                score = (1 if job_id_text == base_job_id else 0, _state_rank(state))
                payload = {
                    "job_id": base_job_id,
                    "state": state,
                    "runtime": runtime,
                    "name": name,
                    "workdir": workdir,
                    "exit_code": exit_code,
                }
                current = selected_rows.get(base_job_id)
                if current is None or score > current[0]:
                    selected_rows[base_job_id] = (score, payload)

            for base_job_id, (_score, payload) in selected_rows.items():
                snapshots[base_job_id] = payload

            unresolved_job_ids = [job_id for job_id in missing if job_id not in snapshots]
            if len(unresolved_job_ids) == 1:
                scontrol_cmd = f"scontrol -o show job {shlex.quote(unresolved_job_ids[0])}"
                scontrol_out, _scontrol_err, scontrol_code = self._run(scontrol_cmd)
                scontrol_lines = scontrol_out.splitlines() if scontrol_code == 0 else []
            elif unresolved_job_ids:
                quoted_ids = " ".join(shlex.quote(jid) for jid in unresolved_job_ids)
                scontrol_cmd = (
                    f"for jid in {quoted_ids}; do "
                    "scontrol -o show job \"$jid\" 2>/dev/null || true; done"
                )
                scontrol_out, _scontrol_err, scontrol_code = self._run(scontrol_cmd)
                scontrol_lines = scontrol_out.splitlines() if scontrol_code == 0 else []
            else:
                scontrol_lines = []
            for line in scontrol_lines:
                snapshot = _parse_scontrol_snapshot(line)
                if not snapshot:
                    continue
                matching_job_ids = [
                    candidate
                    for candidate in _sacct_job_id_candidates(snapshot.get("job_id", ""))
                    if candidate in missing_set
                ]
                if not matching_job_ids:
                    continue
                base_job_id = matching_job_ids[0]
                if base_job_id not in snapshots:
                    snapshot["job_id"] = base_job_id
                    snapshots[base_job_id] = snapshot

        return snapshots
