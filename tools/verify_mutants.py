#!/usr/bin/env python3
import argparse
import json
import re
import sys
import tomllib
from collections import Counter
from pathlib import Path


def parse_mutant_line(line: str) -> tuple[str, str, str]:
    m = re.match(r"^([^:]+):\d+:\d+:\s+(.*)$", line.strip())
    if not m:
        raise ValueError(f"unparseable mutant line: {line!r}")
    file_path, desc = m.group(1), m.group(2)
    m_in = re.match(r"^(.*?)\s+in\s+(.+)$", desc)
    if m_in:
        return file_path, m_in.group(2), m_in.group(1)
    m_fn = re.match(r"^replace\s+(.+?)\s+with\s+(.+)$", desc)
    if m_fn:
        lhs, rhs = m_fn.group(1), m_fn.group(2)
        return file_path, lhs.split("->", 1)[0].strip(), f"replace {lhs} with {rhs}"
    return file_path, "<unknown>", desc


def load_equivalent(path: Path) -> dict[tuple[str, str, str], dict[str, str]]:
    data = tomllib.loads(path.read_text())
    entries: dict[tuple[str, str, str], dict[str, str]] = {}
    for idx, item in enumerate(data.get("equivalent", [])):
        for field in ("file", "function", "replacement", "category", "reason"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f"entry {idx} missing non-empty field {field!r}")
        if item["category"] != "equivalent":
            raise ValueError(f"entry {idx} has invalid category")
        key = (item["file"], item["function"], item["replacement"])
        if key in entries:
            raise ValueError(f"duplicate equivalent mutant key: {key}")
        entries[key] = item
    return entries


def read_named_log(out: Path, name: str, log_path: str) -> str:
    relative = Path(log_path)
    log_dir = out / "log"
    path = out / relative
    if (
        len(relative.parts) != 2
        or relative.parts[0] != "log"
        or log_dir.is_symlink()
        or path.is_symlink()
        or path.resolve().parent != log_dir.resolve()
    ):
        raise ValueError("invalid mutation log path")
    log = path.read_text(errors="replace").rstrip()
    footer = "\n*** result: Failure(101)"
    if not log.startswith(f"\n*** {name}\n") or not log.endswith(footer):
        raise ValueError(f"invalid mutation log: {name}")
    return log.removesuffix(footer)


def verify_caught_log(out: Path, name: str, log_path: str) -> None:
    log = read_named_log(out, name, log_path)
    if not re.search(
        r"^test result: FAILED\. \d+ passed; [1-9]\d* failed; "
        r"\d+ ignored; \d+ measured; \d+ filtered out; finished in [\d.]+s"
        r"\s+error: test failed, to rerun pass [^\n]+"
        r"\s*\Z",
        log,
        re.MULTILINE,
    ):
        raise ValueError(f"no completed failed test for mutant: {name}")


def verify_unviable_log(out: Path, name: str, log_path: str) -> None:
    log = read_named_log(out, name, log_path)
    source = re.escape(name.split(":", 1)[0])
    # Require the pinned compiler's source-level diagnostic, not just Cargo's exit.
    rejection = (
        rf"error\[(?:E0277|E0271|E0382|E0283)\]:[^\n]*"
        rf"\n[ \t]+--> {source}:\d+:\d+"
    )
    summary = (
        r"error: could not compile `rumc` \([^\n]+\) due to \d+ previous errors?"
        r"(?:; \d+ warnings? emitted)?"
    )
    rustc_failure = (
        r"  process didn't exit successfully: `(?:[^`\s]+/)?rustc "
        r"--crate-name rumc(?: [^`\n]+)?` \(exit status: 1\)"
    )
    errors = re.findall(r"^error[^\n]*(?:\n[ \t]+-->[^\n]+)?", log, re.MULTILINE)
    failures = re.findall(r"^  process didn't exit successfully:[^\n]+", log, re.MULTILINE)
    if (
        not any(re.fullmatch(rejection, error) for error in errors)
        or not any(re.fullmatch(summary, error) for error in errors)
        or any(not re.fullmatch(rejection + "|" + summary, error) for error in errors)
        or not failures
        or any(not re.fullmatch(rustc_failure, failure) for failure in failures)
    ):
        raise ValueError(f"no attributable compiler rejection for mutant: {name}")


def read_run(out: Path, raw_exit: int | None) -> tuple[dict[str, str], set[str], set[str]]:
    selected = json.loads((out / "mutants.json").read_text())
    report = json.loads((out / "outcomes.json").read_text())
    if (
        not report["end_time"]
        or not selected
        or len(selected) != report["total_mutants"]
    ):
        raise ValueError("empty or incomplete mutation run")
    inventory = {m["name"]: m for m in selected}
    if len(inventory) != len(selected):
        raise ValueError("duplicate mutant in inventory")

    groups = {
        "CaughtMutant": "caught",
        "MissedMutant": "missed",
        "Unviable": "unviable",
        "Timeout": "timeout",
    }
    results: dict[str, set[str]] = {key: set() for key in groups.values()}
    remaining = inventory.copy()
    baseline: list[str] = []
    for row in report["outcomes"]:
        steps = row["phase_results"]
        last = steps[-1]
        if row["summary"] != "Timeout":
            unbuilt = row["summary"] == "Unviable"
            failed = unbuilt or row["summary"] == "CaughtMutant"
            status = last["process_status"]
            if (
                len(steps) != (1 if unbuilt else 2)
                or any(step["process_status"] != "Success" for step in steps[:-1])
                or (failed and status != {"Failure": 101})
                or (not failed and status != "Success")
            ):
                raise ValueError("build or test disagrees with outcome")
            if [step["phase"] for step in steps] != (["Build"] if unbuilt else ["Build", "Test"]):
                raise ValueError("invalid mutation step order")
            if unbuilt:
                verify_unviable_log(out, row["scenario"]["Mutant"]["name"], row["log_path"])
            if row["summary"] == "CaughtMutant":
                verify_caught_log(out, row["scenario"]["Mutant"]["name"], row["log_path"])
        if row["scenario"] == "Baseline":
            baseline.append(row["summary"])
            continue
        mutant = row["scenario"]["Mutant"]
        name = mutant["name"]
        expected = remaining.pop(name).copy()
        expected.pop("diff", None)
        if expected != mutant:
            raise ValueError(f"mutant differs from inventory: {name}")
        results[groups[row["summary"]]].add(name)

    if baseline != ["Success"] or remaining:
        raise ValueError("failed baseline or incomplete outcome list")
    for key, names in results.items():
        lines = (out / f"{key}.txt").read_text().splitlines()
        if len(names) != report[key] or len(lines) != len(names) or set(lines) != names:
            raise ValueError(f"{key}.txt disagrees with outcomes.json")
    expected_exit = 3 if results["timeout"] else 2 if results["missed"] else 0
    if raw_exit is not None and raw_exit != expected_exit:
        raise ValueError(f"cargo mutants returned {raw_exit}, expected {expected_exit}")
    diffs: dict[str, str] = {}
    for name, entry in inventory.items():
        diff = entry["diff"]
        if not isinstance(name, str) or not isinstance(diff, str):
            raise TypeError("invalid mutant name or diff")
        diffs[name] = diff
    return diffs, results["missed"], results["timeout"]


def verify(args: argparse.Namespace) -> int:
    out = args.mutants_dir
    if (out / "mutants.out").is_dir():
        out /= "mutants.out"
    inventory, missed, timeouts = read_run(out, args.cargo_exit)
    rules = load_equivalent(args.equivalent)
    sites: dict[tuple[str, str, str], list[str]] = {key: [] for key in rules}
    # Resolve against every selected site, even when just one survived.
    for name, diff in inventory.items():
        key = parse_mutant_line(name)
        if key not in rules:
            continue
        source = rules[key].get("source")
        if source is not None:
            original = [
                s[1:].strip()
                for s in diff.splitlines()
                if s.startswith("-") and not s.startswith("---")
            ]
            if source not in original:
                continue
        sites[key].append(name)

    matched: set[str] = set()
    stale = ambiguous = 0
    for key, candidates in sites.items():
        if len(candidates) > 1:
            ambiguous += 1
            print("Ambiguous exemption:", *candidates, sep="\n", file=sys.stderr)
        elif not candidates or candidates[0] not in missed:
            stale += 1
            print("Stale exemption:", *key, file=sys.stderr)
        else:
            matched.add(candidates[0])
    ignored = {name for name in missed if name.startswith(tuple(args.ignore_excluded))}
    unmatched = missed - matched - ignored
    print(
        f"VERIFY_MUTANTS equivalent={len(rules)} matched={len(matched)} "
        f"ambiguous={ambiguous} stale={stale} ignored={len(ignored)} "
        f"non_equivalent={len(unmatched)} timeouts={len(timeouts)}"
    )
    for file, count in Counter(
        n.split(":", 1)[0] for n in sorted(unmatched)
    ).most_common():
        print(f"  {file}: {count}")
    for name in sorted(timeouts):
        print("Timeout:", name, file=sys.stderr)
    return int(bool(stale or ambiguous or timeouts or unmatched))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify cargo-mutants output against equivalent_mutants.toml"
    )
    parser.add_argument(
        "--mutants-dir",
        type=Path,
        required=True,
        help="Path to cargo-mutants output directory",
    )
    parser.add_argument(
        "--equivalent",
        type=Path,
        default=Path("tools/equivalent_mutants.toml"),
        help="Path to equivalent_mutants.toml",
    )
    parser.add_argument(
        "--ignore-excluded",
        action="append",
        default=[],
        help="Source path prefix excluded from fresh runs (for checking historical reports)",
    )
    parser.add_argument("--cargo-exit", type=int)
    args = parser.parse_args()
    if args.cargo_exit is not None and args.ignore_excluded:
        parser.error("cannot ignore sites in a live run")
    try:
        return verify(args)
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
    ) as exc:
        print(f"Invalid mutation results: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
