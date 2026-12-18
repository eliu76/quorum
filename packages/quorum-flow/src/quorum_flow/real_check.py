"""Real-data check: run the Phase 1 data layer on the Zenodo spectral set on the user's PC.

Truth comes from the study's own gated-population FCS files: each population file's events are
matched back to rows of the donor's reference file (the ungated parent file if the donor has
one, otherwise the donor's population file with the most events; matching is then relative to
that file). The script checks loading, channel normalization, transforms and the labeled-FCS
round trip, and always writes ``real_check.md``. Failures of a single file or step are
recorded (type and message, no absolute paths), never raised. CI never touches real data.

Usage: ``python -m quorum_flow.real_check <data_dir> [--out DIR] [--donor-regex RE]``.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

import numpy as np

from quorum_flow.channels import ChannelInfo, normalize_channels
from quorum_flow.errors import InvalidArgumentError, QuorumFlowError, safe_message
from quorum_flow.export.labeled_fcs import export_labeled_fcs, read_labels
from quorum_flow.io.load import LoadedSample, load_sample
from quorum_flow.transforms import default_transforms

DEFAULT_DONOR_REGEX = r"(?i)(?<![a-z])(?:donor|subject|patient|d)[ _-]?\d+"
PARENT_NAMES = frozenset({"parent", "ungated", "raw", "all", "all events", "events", "total"})
RARE_FRACTION = 0.001
MATCH_WARN_FRACTION = 0.99


@dataclass(frozen=True)
class PopulationMatch:
    """How a population file's events matched rows of the reference file."""

    mask: np.ndarray
    n_events: int
    n_matched: int
    n_unmatched: int
    n_channels_used: int = 0
    n_channels_parent: int = 0


def _row_dtype(*samples: LoadedSample) -> np.dtype:
    """float32 if every file stores floats (``$DATATYPE`` F), else float64 (exact superset)."""
    kinds = {s.metadata.get("datatype", "F").upper() for s in samples}
    return np.dtype(np.float32 if kinds == {"F"} else np.float64)


def _rows(events: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """One opaque fixed-width item per row (its bytes), so rows compare exactly and fast."""
    arr = np.ascontiguousarray(events.astype(dtype))
    return arr.view(np.dtype((np.void, arr.dtype.itemsize * arr.shape[1]))).ravel()


def match_populations(
    parent: LoadedSample, populations: dict[str, LoadedSample]
) -> dict[str, PopulationMatch]:
    """Match each population file's events to ``parent`` rows by exact row equality.

    Rows are compared as bytes (numpy void views) after casting to the files' stored dtype,
    over the channels (by ``$PnN``) present in both files. Identical duplicate parent rows
    are all marked. Population rows with no parent row are counted as unmatched, not an error.
    """
    out: dict[str, PopulationMatch] = {}
    parent_rows: dict[tuple[str, ...], np.ndarray] = {}
    for name, pop in populations.items():
        common = tuple(c for c in parent.pnn if c in pop.pnn)
        if not common:
            raise InvalidArgumentError(f"population {name!r} shares no channels with the parent")
        dtype = _row_dtype(parent, pop)
        cache_key = (*common, dtype.str)
        if cache_key not in parent_rows:
            cols = [parent.pnn.index(c) for c in common]
            parent_rows[cache_key] = _rows(parent.events[:, cols], dtype)
        pcols = [pop.pnn.index(c) for c in common]
        pop_rows = _rows(pop.events[:, pcols], dtype)
        mask = np.isin(parent_rows[cache_key], pop_rows)
        n = pop_rows.shape[0]
        unmatched = n - int(np.isin(pop_rows, parent_rows[cache_key]).sum())
        out[name] = PopulationMatch(mask, n, n - unmatched, unmatched, len(common), len(parent.pnn))
    return out


def labels_from_population_files(
    parent: LoadedSample, populations: dict[str, LoadedSample]
) -> dict[str, np.ndarray]:
    """Boolean membership of ``parent`` rows per population; see :func:`match_populations`."""
    return {k: m.mask for k, m in match_populations(parent, populations).items()}


# ---------------------------------------------------------------- report helpers


def _safe(exc: BaseException, *roots: Path) -> str:
    """See :func:`quorum_flow.errors.safe_message`."""
    return safe_message(exc, *roots)


def _donor_key(rel: str, pattern: re.Pattern[str]) -> tuple[str | None, str]:
    """Return (donor, rest-of-file-stem) for a relative path, or (None, stem) if no match."""
    stem = Path(rel).stem
    m = pattern.search(rel)
    if m is None:
        return None, stem
    donor = re.sub(r"[ _-]", "", m.group(1) if pattern.groups else m.group(0)).lower()
    return donor, stem


def _population_name(stem: str, pattern: re.Pattern[str]) -> str:
    return pattern.sub("", stem, count=1).strip(" _-") if pattern.search(stem) else stem


def _top_scale_problems(sample: LoadedSample, channels: list[ChannelInfo]) -> list[str]:
    """Non-scatter/time channels with no usable $PnR and no positive event value."""
    bad: list[str] = []
    for ch in channels:
        if ch.role in ("scatter", "time"):
            continue
        raw = sample.metadata.get(f"p{ch.index + 1}r")
        try:
            has_range = raw is not None and float(raw) > 0
        except ValueError:
            has_range = False
        if not has_range and not float(np.max(sample.events[:, ch.index])) > 0:
            bad.append(ch.pnn)
    return bad


def _donor_section(
    donor: str, files: list[Path], data_dir: Path, out_dir: Path, pattern: re.Pattern[str]
) -> tuple[list[str], int, int]:
    """Check one donor; return markdown lines, data-layer problems and matching warnings."""
    lines = [f"## {donor}", ""]
    problems = 0
    warnings = 0
    roots = (data_dir, out_dir)
    loaded: dict[str, tuple[Path, LoadedSample]] = {}
    parent_key: str | None = None
    for path in files:
        rel = path.relative_to(data_dir).as_posix()
        stem = path.stem
        name = _population_name(stem, pattern)
        if name in loaded:
            name = rel
        try:
            sample = load_sample(path)
        except QuorumFlowError as exc:
            problems += 1
            lines.append(f"- load FAILED `{rel}`: {_safe(exc, *roots)}")
            continue
        loaded[name] = (path, sample)
        if parent_key is None and name.strip().lower() in PARENT_NAMES:
            parent_key = name
    if not loaded:
        lines += ["", "No loadable files for this donor.", ""]
        return lines, problems + 1, warnings
    if parent_key is not None:
        ref_name = parent_key
        how = "ungated parent file"
    else:
        ref_name = max(loaded, key=lambda k: loaded[k][1].events.shape[0])
        how = "no ungated parent file found; used the largest population file"
    ref_path, ref = loaded[ref_name]
    lines += [
        f"- reference file: `{ref_path.name}` ({how}); "
        + ("matching is relative to it" if parent_key is None else "matching is to the parent"),
        f"- files loaded: {len(loaded)}",
        f"- reference events: {ref.events.shape[0]}, channels: {len(ref.pnn)}, "
        f"FCS {ref.fcs_version}",
    ]

    channels: list[ChannelInfo] = []
    try:
        channels = normalize_channels(ref.pnn, ref.pns)
        roles = Counter(c.role for c in channels)
        lines.append(
            f"- channels normalized: {len(channels)} (roles: "
            + ", ".join(f"{r}={n}" for r, n in sorted(roles.items()))
            + ")"
        )
    except QuorumFlowError as exc:
        problems += 1
        lines.append(f"- channel normalization FAILED: {_safe(exc, *roots)}")

    if channels:
        try:
            specs = default_transforms(ref, channels, "spectral")
            lines.append(f"- transforms: ok ({len(specs)} channels)")
        except QuorumFlowError as exc:
            problems += 1
            culprits = _top_scale_problems(ref, channels)
            lines.append(
                f"- transforms FAILED: {_safe(exc, *roots)}"
                + (
                    f"; channels without $PnR and all zero/negative: {', '.join(culprits)}"
                    if culprits
                    else ""
                )
            )

    others = {k: v[1] for k, v in loaded.items() if k != ref_name}
    membership: dict[str, np.ndarray] = {}
    lines += [
        "",
        "| population | events | matched | unmatched | matched fraction | note |",
        "|---|---|---|---|---|---|",
    ]
    try:
        matches = match_populations(ref, others)
    except QuorumFlowError as exc:
        problems += 1
        matches = {}
        lines.append(f"| (matching FAILED) | | | | | {_safe(exc, *roots)} |")
    for name, m in matches.items():
        frac = m.n_matched / m.n_events if m.n_events else 0.0
        note = []
        if m.n_events / ref.events.shape[0] < RARE_FRACTION:
            note.append(
                "rare (< 0.1% of reference)"
                if parent_key is not None
                else "rare (< 0.1% of reference; reference is the largest sibling file, "
                "not a parent)"
            )
        if m.n_channels_used < m.n_channels_parent:
            warnings += 1
            note.append(f"WARNING matched on {m.n_channels_used} of {m.n_channels_parent} channels")
        if m.n_unmatched:
            note.append("unmatched events")
        lines.append(
            f"| {name} | {m.n_events} | {m.n_matched} | {m.n_unmatched} | {frac:.1%} | "
            f"{'; '.join(note)} |"
        )
        membership[name] = m.mask
    lines.append("")
    total_ev = sum(m.n_events for m in matches.values())
    total_hit = sum(m.n_matched for m in matches.values())
    if total_ev and total_hit / total_ev < MATCH_WARN_FRACTION:
        warnings += 1
        lines += [
            f"- WARNING: population files are not verbatim subsets of the reference "
            f"(overall matched {total_hit / total_ev:.1%}, expected 100%)",
            "",
        ]

    if membership:
        out_path = out_dir / f"{donor}_labeled.fcs"
        try:
            export_labeled_fcs(ref, membership, out_path)
            back = read_labels(out_path)
            bad = [
                g
                for g, mk in membership.items()
                if g not in back or not np.array_equal(back[g], mk)
            ]
            if bad:
                problems += 1
                lines.append(f"- labeled-FCS round trip MISMATCH for: {', '.join(bad)}")
            else:
                lines.append(f"- labeled-FCS round trip ok ({len(membership)} populations, exact)")
        except QuorumFlowError as exc:
            problems += 1
            lines.append(f"- labeled-FCS export FAILED: {_safe(exc, *roots)}")
    else:
        lines.append("- labeled-FCS round trip: skipped (no populations matched)")
    lines.append("")
    return lines, problems, warnings


@dataclass(frozen=True)
class CheckResult:
    """Outcome of a run: the report path and the two problem categories."""

    report: Path
    problems: int
    warnings: int


def check(data_dir: Path, out_dir: Path, donor_regex: str = DEFAULT_DONOR_REGEX) -> CheckResult:
    """Run the check over every ``*.fcs`` under ``data_dir``; always writes ``real_check.md``."""
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    if not data_dir.is_dir():
        raise InvalidArgumentError(f"data directory not found: {data_dir.name}")
    try:
        pattern = re.compile(donor_regex)
    except re.error as exc:
        raise InvalidArgumentError(f"invalid donor regex: {exc}") from exc
    out_dir.mkdir(parents=True, exist_ok=True)

    groups: dict[str, list[Path]] = {}
    unassigned: list[str] = []
    for path in sorted(p for p in data_dir.rglob("*") if p.suffix.lower() == ".fcs"):
        rel = path.relative_to(data_dir).as_posix()
        donor, _ = _donor_key(rel, pattern)
        if donor is None:
            unassigned.append(rel)
        else:
            groups.setdefault(donor, []).append(path)

    body: list[str] = []
    total_problems = 0
    if not groups:
        total_problems += 1
        body += [
            "## No donors found",
            "",
            "- data-layer problem: no file name matched the donor regex, so nothing was checked. "
            "Check that the directory is the dataset folder, or pass `--donor-regex` with a "
            "pattern that matches your file names (group 1, if present, is the donor id).",
            "",
        ]
    total_warnings = 0
    for donor in sorted(groups):
        try:
            lines, n, w = _donor_section(donor, groups[donor], data_dir, out_dir, pattern)
        except Exception as exc:  # last resort: a donor must never prevent the report
            msg = f"- donor check FAILED: {_safe(exc, data_dir, out_dir)}"
            lines, n, w = [f"## {donor}", "", msg, ""], 1, 0
        body += lines
        total_problems += n
        total_warnings += w

    n_files = sum(map(len, groups.values())) + len(unassigned)
    head = [
        "# Quorum real-data check",
        "",
        f"- donors found: {len(groups)}; fcs files: {n_files}",
        f"- donor regex: `{donor_regex}`",
        f"- data-layer problems: {total_problems}",
        f"- matching warnings: {total_warnings}",
        "",
    ]
    if unassigned:
        head += ["Files that could not be assigned to a donor:", ""]
        head += [f"- `{u}`" for u in unassigned] + [""]
    report = out_dir / "real_check.md"
    report.write_text("\n".join(head + body) + "\n", encoding="utf-8")
    return CheckResult(report, total_problems, total_warnings)


def run_real_check(data_dir: Path, out_dir: Path, donor_regex: str = DEFAULT_DONOR_REGEX) -> Path:
    """Run :func:`check` and return the path of ``real_check.md``."""
    return check(data_dir, out_dir, donor_regex).report


class _UsageError(Exception):
    """Raised by the parser instead of exiting 2 (exit 2 means matching warnings)."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        print(f"error: {message}", file=sys.stderr)
        raise _UsageError(message)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Exit 0 all good, 1 data-layer problems, 2 matching warnings only,
    3 bad arguments."""
    ap = _Parser(description="Run the Phase 1 real-data check.")
    ap.add_argument("data_dir", type=Path, help="directory holding the Zenodo FCS files")
    ap.add_argument("--out", type=Path, default=Path("real-check-out"))
    ap.add_argument("--donor-regex", default=DEFAULT_DONOR_REGEX)
    try:
        args = ap.parse_args(argv)
    except _UsageError:
        return 3
    try:
        result = check(args.data_dir, args.out, args.donor_regex)
    except InvalidArgumentError as exc:
        print(f"error: {exc}")
        return 3
    print(f"wrote {result.report}")
    print(f"data-layer problems: {result.problems}; matching warnings: {result.warnings}")
    if result.problems:
        return 1
    return 2 if result.warnings else 0


if __name__ == "__main__":
    raise SystemExit(main())
