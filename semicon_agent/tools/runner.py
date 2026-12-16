"""Runs external codes locally or through Slurm, tracks core-hours and traces every job."""
from __future__ import annotations

import hashlib
import json
import re
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


class BudgetExceeded(RuntimeError):
    pass


class JobFailed(RuntimeError):
    pass


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Tracer:
    """Append-only JSONL trace: one record per job or agent step, with artifact hashes."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, kind: str, **data) -> None:
        rec = {"t": time.time(), "kind": kind, **data}
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")


@dataclass
class JobResult:
    returncode: int
    output: Path
    seconds: float
    core_hours: float
    job_id: str | None = None

    def text(self) -> str:
        return self.output.read_text(errors="replace") if self.output.exists() else ""


class Runner:
    def __init__(self, cfg, tracer: Tracer | None = None, core_hours_used: float = 0.0):
        self.cfg = cfg
        self.tracer = tracer
        self.core_hours_used = core_hours_used

    # ------------------------------------------------------------------ helpers
    def _ncores(self) -> int:
        if self.cfg.compute.backend == "slurm":
            s = self.cfg.compute.slurm
            return int(s.nodes) * int(s.ntasks_per_node)
        m = re.search(r"-(?:np|n)\s+(\d+)", self.cfg.executables.mpi_prefix or "")
        return int(m.group(1)) if m else 1

    def _check_budget(self) -> None:
        cap = float(self.cfg.guardrails.max_core_hours)
        if self.core_hours_used >= cap:
            raise BudgetExceeded(f"core-hour budget exhausted: {self.core_hours_used:.2f} >= {cap}")

    # ------------------------------------------------------------------ public
    def run(self, exe: str, cwd: Path, input_file: str, output_file: str,
            parallel: bool = True, use_stdin: bool = False, tag: str = "") -> JobResult:
        """Run `exe` in cwd. QE codes read `-in file`; dynmat.x/pp.x read stdin (use_stdin)."""
        self._check_budget()
        cwd = Path(cwd)
        cwd.mkdir(parents=True, exist_ok=True)
        exe_cmd = shlex.split(exe)
        if exe_cmd and Path(exe_cmd[0]).name.startswith("lmp"):
            args = exe_cmd + ["-in", input_file, "-log", "log.lammps"]
        elif use_stdin:
            args = exe_cmd
        else:
            args = exe_cmd + ["-in", input_file]
        if self.cfg.compute.backend == "slurm":
            res = self._run_slurm(args, cwd, input_file, output_file, parallel, use_stdin, tag)
        else:
            res = self._run_local(args, cwd, input_file, output_file, parallel, use_stdin)
        self.core_hours_used += res.core_hours
        if self.tracer:
            self.tracer.log("job", tag=tag, exe=exe, cwd=str(cwd), rc=res.returncode,
                            seconds=round(res.seconds, 2), core_hours=round(res.core_hours, 4),
                            job_id=res.job_id,
                            input_sha256=sha256(cwd / input_file) if (cwd / input_file).exists() else None,
                            output_sha256=sha256(res.output) if res.output.exists() else None)
        return res

    def _run_local(self, args, cwd, input_file, output_file, parallel, use_stdin) -> JobResult:
        prefix = shlex.split(self.cfg.executables.mpi_prefix or "") if parallel else []
        ncores = self._ncores() if parallel else 1
        out = cwd / output_file
        t0 = time.time()
        with open(out, "w") as fo:
            stdin = open(cwd / input_file) if use_stdin else subprocess.DEVNULL
            try:
                proc = subprocess.run(prefix + args, cwd=cwd, stdin=stdin, stdout=fo,
                                      stderr=subprocess.STDOUT, timeout=self.cfg.compute.timeout_s)
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                rc = -9
                fo.write("\n### TIMEOUT: killed by semicon-agent runner\n")
            finally:
                if use_stdin:
                    stdin.close()
        dt = time.time() - t0
        return JobResult(rc, out, dt, dt * ncores / 3600.0)

    def _run_slurm(self, args, cwd, input_file, output_file, parallel, use_stdin, tag) -> JobResult:
        s = self.cfg.compute.slurm
        lines = ["#!/bin/bash", f"#SBATCH --job-name=sa-{tag or 'job'}"[:60],
                 f"#SBATCH --nodes={s.nodes if parallel else 1}",
                 f"#SBATCH --ntasks-per-node={s.ntasks_per_node if parallel else 1}",
                 f"#SBATCH --time={s.time}", "#SBATCH --output=slurm-%j.out"]
        if s.partition:
            lines.append(f"#SBATCH --partition={s.partition}")
        if s.account:
            lines.append(f"#SBATCH --account={s.account}")
        lines += [f"#SBATCH {d}" for d in s.extra_directives] + list(s.modules)
        launcher = "srun " if parallel else ""
        cmd = launcher + " ".join(shlex.quote(a) for a in args)
        if use_stdin:
            cmd += f" < {shlex.quote(input_file)}"
        lines.append(f"{cmd} > {shlex.quote(output_file)} 2>&1")
        script = cwd / "job.sh"
        script.write_text("\n".join(lines) + "\n")
        sub = subprocess.run(["sbatch", "--parsable", script.name], cwd=cwd,
                             capture_output=True, text=True, check=True)
        job_id = sub.stdout.strip().split(";")[0]
        t0 = time.time()
        state = "PENDING"
        while True:
            time.sleep(s.poll_s)
            q = subprocess.run(["sacct", "-j", job_id, "-X", "--noheader", "-P",
                                "--format=State,ElapsedRaw,NCPUS"], capture_output=True, text=True)
            row = (q.stdout.strip().splitlines() or [""])[0].split("|")
            state = row[0].split()[0] if row and row[0] else "PENDING"
            if state in ("COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL"):
                elapsed = float(row[1]) if len(row) > 1 and row[1] else time.time() - t0
                ncpus = float(row[2]) if len(row) > 2 and row[2] else self._ncores()
                rc = 0 if state == "COMPLETED" else 1
                return JobResult(rc, cwd / output_file, elapsed, elapsed * ncpus / 3600.0, job_id)
            if time.time() - t0 > self.cfg.compute.timeout_s:
                subprocess.run(["scancel", job_id])
                return JobResult(-9, cwd / output_file, time.time() - t0, 0.0, job_id)
