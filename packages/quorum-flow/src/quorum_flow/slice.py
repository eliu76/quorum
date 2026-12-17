"""Vertical slice: load, normalize, compensate, transform, gate, export (all formats), score.

``run_slice`` runs the whole Phase 1 data layer on one study with a fixed, hand-authored
gate file. Nothing is fitted here, so no subsampling is used. When ``<fcs>.truth.npz``
exists, each gated population whose id matches a truth key is scored with F1. A
``report.json`` in ``out_dir`` records scores, event counts, output paths, library
versions and the seed. ``python -m quorum_flow.slice`` is the command line entry point.
"""

from __future__ import annotations

import argparse
import json
from importlib import metadata
from pathlib import Path
from typing import cast

import flowkit as fk
import numpy as np

import quorum_flow
from quorum_flow.channels import normalize_channels
from quorum_flow.compensation import compensate
from quorum_flow.errors import InvalidArgumentError
from quorum_flow.export.flowjo import export_flowjo, population_name
from quorum_flow.export.gatingml import export_gatingml, gate_name_map
from quorum_flow.export.labeled_fcs import export_labeled_fcs, read_labels
from quorum_flow.gates import GatingTree
from quorum_flow.io.load import LoadedSample, load_sample
from quorum_flow.transforms import Instrument, default_transforms

_INSTRUMENTS = ("conventional", "spectral", "mass")
NO_MATRIX = "no spillover matrix in file; not compensated"


def score_membership(pred: dict[str, np.ndarray], truth: dict[str, np.ndarray]) -> dict[str, float]:
    """F1 per truth population; two empty masks score 1.0. A missing prediction raises."""
    scores: dict[str, float] = {}
    for name, t in truth.items():
        if name not in pred:
            raise InvalidArgumentError(f"no predicted membership for population {name!r}")
        p = np.asarray(pred[name], dtype=bool)
        t = np.asarray(t, dtype=bool)
        if p.shape != t.shape:
            raise InvalidArgumentError(
                f"population {name!r}: predicted {p.shape} events, truth {t.shape}"
            )
        tp = int(np.count_nonzero(p & t))
        fp = int(np.count_nonzero(p & ~t))
        fn = int(np.count_nonzero(~p & t))
        scores[name] = 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
    return scores


def _versions() -> dict[str, str]:
    return {
        "quorum_flow": quorum_flow.__version__,
        "flowkit": metadata.version("flowkit"),
        "flowio": metadata.version("flowio"),
        "numpy": np.__version__,
    }


def _verdict(expected: dict[str, np.ndarray], got: dict[str, np.ndarray]) -> dict[str, object]:
    bad = [g for g, m in expected.items() if g not in got or not np.array_equal(m, got[g])]
    return {"exact": not bad, "mismatched_gates": bad}


def _round_trips(
    tree: GatingTree,
    membership: dict[str, np.ndarray],
    sample: LoadedSample,
    paths: dict[str, Path],
) -> dict[str, dict[str, object]]:
    """Re-import each export and compare per-event membership with ``membership`` exactly."""
    fk_sample = fk.Sample(str(sample.path), preprocess=False, subsample=0)
    strategy = fk.parse_gating_xml(str(paths["gatingml"]))
    session = fk.Session(gating_strategy=strategy, fcs_samples=[fk_sample])
    session.analyze_samples(use_mp=False)
    gml = {
        gid: session.get_gate_membership(fk_sample.id, name)
        for gid, name in gate_name_map(tree).items()
    }
    ids = {g.id: g.id for g in tree.gates}
    ws = fk.Workspace(str(paths["flowjo"]), fcs_samples=[fk_sample])
    ws.analyze_samples(sample_id=fk_sample.id, use_mp=False)
    wsp = {gid: ws.get_gate_membership(fk_sample.id, population_name(gid, ids)) for gid in ids}
    return {
        "labeled_fcs": _verdict(membership, read_labels(paths["labeled_fcs"])),
        "gatingml": _verdict(membership, gml),
        "flowjo": _verdict(membership, wsp),
    }


def run_slice(
    fcs: Path, gates_yaml: Path, out_dir: Path, instrument: str, seed: int
) -> dict[str, float]:
    """Run the slice; return per-population F1 (empty when there is no truth file).

    ``instrument`` only affects the default transforms recorded in ``report.json``; the
    gates come from ``gates_yaml``. ``report.json`` also records, per export, whether
    re-importing it reproduced the membership exactly (``round_trip``). The check needs
    the FCS file loaded whole (no ``max_events``), as the exporters do.
    """
    if instrument not in _INSTRUMENTS:
        raise InvalidArgumentError(f"instrument must be one of {_INSTRUMENTS}, got {instrument!r}")
    fcs, gates_yaml, out_dir = Path(fcs), Path(gates_yaml), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sample = load_sample(fcs, seed=seed)
    channels = normalize_channels(sample.pnn, sample.pns)
    if sample.spillover is not None:
        sample = compensate(sample)
        compensation = "compensated with the file's spillover matrix"
    else:
        compensation = NO_MATRIX  # compensate() would warn on every call without a matrix
    defaults = default_transforms(sample, channels, cast(Instrument, instrument))
    tree = GatingTree.from_yaml(gates_yaml.read_text("utf-8"))
    membership = tree.membership(sample)

    paths = {
        "labeled_fcs": export_labeled_fcs(sample, membership, out_dir / "labeled.fcs"),
        "gatingml": export_gatingml(
            tree, sample, channels, out_dir / "gates.xml", spillover=sample.spillover
        ),
        "flowjo": export_flowjo(
            tree, sample, channels, out_dir / "workspace.wsp", spillover=sample.spillover
        ),
    }

    truth_path = fcs.with_name(fcs.name + ".truth.npz")
    scores: dict[str, float] = {}
    truth: dict[str, np.ndarray] = {}
    if truth_path.exists():
        with np.load(truth_path) as npz:
            truth = {k: npz[k].astype(bool) for k in npz.files}
        scores = score_membership(membership, truth)

    report = {
        "fcs": str(fcs),
        "gates_yaml": str(gates_yaml),
        "instrument": instrument,
        "seed": seed,
        "event_count": int(sample.events.shape[0]),
        "compensation": compensation,
        "default_transforms": {channels[i].pnn: spec.kind for i, spec in sorted(defaults.items())},
        "scored": bool(truth),
        "f1": scores,
        "event_counts": {
            gid: {
                "predicted": int(np.count_nonzero(mask)),
                **({"truth": int(np.count_nonzero(truth[gid]))} if gid in truth else {}),
            }
            for gid, mask in membership.items()
        },
        "round_trip": _round_trips(tree, membership, sample, paths),
        "paths": {k: str(v) for k, v in paths.items()},
        "versions": _versions(),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    return scores


def main(argv: list[str] | None = None) -> int:
    """Command line entry point (pixi task ``slice``)."""
    data = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "data"
    ap = argparse.ArgumentParser(description="Run the Phase 1 vertical slice.")
    ap.add_argument("--fcs", type=Path, default=data / "basic_31.fcs")
    ap.add_argument("--gates", type=Path, default=data / "basic_31.gates.yaml")
    ap.add_argument("--out", type=Path, default=Path("slice-out"))
    ap.add_argument("--instrument", choices=_INSTRUMENTS, default="conventional")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    scores = run_slice(args.fcs, args.gates, args.out, args.instrument, args.seed)
    for name, f1 in scores.items():
        print(f"{name}: F1 = {f1:.4f}")
    print(f"report: {args.out / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
