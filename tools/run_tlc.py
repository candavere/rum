"""Check bounded linker safety and the expected failures of its mutants."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JAR_SHA256 = "936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88"
INVARIANTS = ("NoDangling", "SharedUnchanged", "RefsExact", "FrozenSeesCompiled")
PROPERTIES = ("OthersUnaffected", "LoadRejectedIsNoOp", "SaveLoadRoundTrip")
MUTANTS = {
    1: ("SharedUnchanged", "OthersUnaffected"),
    2: ("NoDangling",),
    3: ("FrozenSeesCompiled", "OthersUnaffected", "NoDangling"),
    4: ("SharedUnchanged",),
    5: ("SharedUnchanged", "FrozenSeesCompiled"),
    6: ("RefsExact",),
    7: ("LoadRejectedIsNoOp",),
    8: ("SaveLoadRoundTrip",),
}


@dataclass(frozen=True)
class Job:
    name: str
    mutant: int
    checks: tuple[str, ...]
    symmetry: bool
    expected_failure: str | None = None
    reach: int | None = None


def jobs(full: bool) -> list[Job]:
    rows = [Job("reference", 0, INVARIANTS + PROPERTIES, True),
            Job("mutant-8-other-properties", 8, INVARIANTS + PROPERTIES[:-1], True)]
    for k, properties in MUTANTS.items():
        rows.extend(Job(f"mutant-{k}-{p}", k, (p,), True, p) for p in properties)
    if full:
        rows.append(Job("reference-no-symmetry", 0, INVARIANTS + PROPERTIES, False))
        for k, properties in MUTANTS.items():
            rows.extend(Job(f"mutant-{k}-{p}-no-symmetry", k, (p,), False, p)
                        for p in properties)
    rows.extend(Job(f"refs-{n}-reachable", 0, (f"Reach{n}",), True, f"Reach{n}", n)
                for n in (1, 2))
    return rows


def run(job: Job, args: argparse.Namespace) -> dict[str, object]:
    module = "Linker" if not job.mutant else f"LinkerMutant{job.mutant}"
    model = ROOT / "tla" / ("mutants" if job.mutant else "") / f"{module}.tla"
    text = model.read_text()
    d = args.out / job.name
    d.mkdir()
    if job.reach is not None:
        n = job.reach
        op = f"Reach{n} == \\A b \\in Bufs : refs[b] # {n}"
        body, end = text.rsplit("\n====", 1)
        text = f"{body}\n{op}\n===={end}"
    (d / model.name).write_text(text)
    cfg = (ROOT / "tla" / "Linker.cfg").read_text().splitlines()
    keep = [line for line in cfg if not line.startswith(("INVARIANT ", "PROPERTY "))]
    if not job.symmetry:
        keep.remove("SYMMETRY Sym")
    for term in job.checks:
        keep.append(("PROPERTY " if term in PROPERTIES else "INVARIANT ") + term)
    (d / "model.cfg").write_text("\n".join(keep) + "\n")
    cmd = [args.java, "-XX:+UseParallelGC", f"-Xmx{args.heap}", f"-Djava.io.tmpdir={d}", "-jar", str(args.jar),
           "-workers", "2", "-deadlock", "-nowarning", "-config", "model.cfg", module]
    t = time.monotonic()
    timed_out = False
    try:
        with (d / "tlc.log").open("xb") as log:
            p = subprocess.run(cmd, cwd=d, stdout=log, stderr=subprocess.STDOUT,
                               timeout=args.timeout, check=False)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        rc = None
    output = (d / "tlc.log").read_text(errors="replace")
    states = re.findall(r"(\d+) states generated, (\d+) distinct states found", output)
    if job.expected_failure in PROPERTIES:
        expected = f"Action property {job.expected_failure} is violated"
    elif job.expected_failure:
        expected = f"Invariant {job.expected_failure} is violated"
    else:
        expected = "No error has been found"
    success = (not timed_out and expected in output
               and (rc != 0 if job.expected_failure else rc == 0))
    if not job.mutant and job.expected_failure is None:
        success = success and bool(states) and int(states[-1][1]) == (
            208504 if job.symmetry else 762587)
    return dict(asdict(job), success=success, timeout=timed_out, returncode=rc,
                generated=int(states[-1][0]) if states else None,
                distinct=int(states[-1][1]) if states else None,
                wall_s=round(time.monotonic() - t, 3),
                model_sha256=hashlib.sha256(text.encode()).hexdigest())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jar", type=Path, required=True, help="Local TLC 1.7.4 jar")
    p.add_argument("--out", type=Path, required=True, help="New evidence directory")
    p.add_argument("--java", default=shutil.which("java"))
    p.add_argument("--timeout", type=int, default=1200, help="Per-check seconds")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--heap", default="1g")
    p.add_argument("--full", action="store_true", help="Also check without symmetry")
    a = p.parse_args()
    a.jar = a.jar.resolve()
    a.out = a.out.resolve()
    if not a.java or not 1 <= a.jobs <= 4 or a.timeout <= 0:
        p.error("Java and a valid job and time limit are required")
    if hashlib.sha256(a.jar.read_bytes()).hexdigest() != JAR_SHA256:
        p.error("TLC jar checksum differs from TLC 1.7.4 pin")
    java = subprocess.run([a.java, "-version"], capture_output=True, text=True, check=True)
    version = java.stdout + java.stderr
    if not re.search(r'version "21(?:[."]|$)', version):
        p.error("Java 21 is required")
    a.out.mkdir(mode=0o700)
    t = time.monotonic()
    with ThreadPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(partial(run, args=a), jobs(a.full)))
    total = round(time.monotonic() - t, 3)
    passed = all(row["success"] for row in rows)
    result = {"passed": passed, "wall_s": total, "java": version.splitlines()[0],
              "tla_jar_sha256": JAR_SHA256, "checks": rows}
    (a.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for row in rows:
        print(f"{row['name']}: {'pass' if row['success'] else 'FAIL'} ({row['wall_s']}s)")
    print(f"{'PASS' if passed else 'FAIL'}: {len(rows)} checks in {total}s")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
