"""Channel normalization: map each FCS channel to antigen, fluorochrome, measurement, role."""

from __future__ import annotations

from pathlib import Path

import pytest

from quorum_flow.channels import ChannelInfo, normalize_antigen, normalize_channels
from quorum_flow.io.load import load_sample


def one(pnn: str, pns: str | None) -> ChannelInfo:
    return normalize_channels([pnn], [pns])[0]


# (pnn, pns, antigen, fluorochrome, measurement, role)
CASES = [
    # scatter and time, including vendor-specific names
    ("FSC-A", None, None, None, "A", "scatter"),
    ("SSC-H", None, None, None, "H", "scatter"),
    ("FS INT LIN", None, None, None, None, "scatter"),
    ("SS INT LIN", None, None, None, None, "scatter"),
    ("Time", None, None, None, None, "time"),
    ("Time (s)", None, None, None, None, "time"),
    # marker text in $PnS only, or only in $PnN
    ("FL1-A", "CD4 FITC", "CD4", "FITC", "A", "marker"),
    ("FL1-A", "CD4", "CD4", None, "A", "marker"),
    ("CD4-FITC", None, "CD4", "FITC", None, "marker"),
    ("CD8 PE", None, "CD8", "PE", None, "marker"),
    ("CD3 PE-Cy7-A", None, "CD3", "PE-Cy7", "A", "marker"),
    # detector with no marker anywhere stays usable as unknown
    ("FITC-A", None, None, "FITC", "A", "unknown"),
    ("FL3-A", None, None, None, "A", "unknown"),
    ("FL4-A", "", None, None, "A", "unknown"),
    # viability
    ("B2-A", "Live/Dead UV Blue", None, None, "A", "viability"),
    ("FL5-A", "Zombie Aqua", None, None, "A", "viability"),
    # area / height / width variants of one detector
    ("FL1-H", "CD4 FITC", "CD4", "FITC", "H", "marker"),
    ("FL1-W", "CD4 FITC", "CD4", "FITC", "W", "marker"),
    # already-unmixed spectral data: fluorochrome names, marker in $PnS
    ("BUV395-A", "CD3", "CD3", "BUV395", "A", "marker"),
    ("BV421-A", "CD19", "CD19", "BV421", "A", "marker"),
    # mouse -> human antigen names
    ("FL2-A", "CD3e", "CD3", None, "A", "marker"),
    ("FL2-A", "CD8a PerCP", "CD8", "PerCP", "A", "marker"),
    # clone / vendor codes used as names
    ("FL1-A", "OKT3 FITC", "CD3", "FITC", "A", "marker"),
    ("FL6-A", "RPA-T4", "CD4", None, "A", "marker"),
    # mass cytometry
    ("Ir191Di", "191Ir_DNA1", "DNA1", "Ir191", None, "marker"),
    ("Nd148Di", "CD16", "CD16", "Nd148", None, "marker"),
    ("Nd150Di", None, None, "Nd150", None, "unknown"),
]


@pytest.mark.parametrize(("pnn", "pns", "antigen", "fluor", "meas", "role"), CASES)
def test_channel(
    pnn: str, pns: str | None, antigen: str | None, fluor: str | None, meas: str | None, role: str
) -> None:
    info = one(pnn, pns)
    assert (info.antigen, info.fluorochrome, info.measurement, info.role) == (
        antigen,
        fluor,
        meas,
        role,
    )
    assert info.pnn == pnn
    assert info.pns == (pns or None)


def test_same_antigen_two_channels_keeps_both() -> None:
    infos = normalize_channels(["FL1-A", "FL2-A"], ["CD4 FITC", "CD4 PE"])
    assert [i.index for i in infos] == [0, 1]
    assert [i.antigen for i in infos] == ["CD4", "CD4"]
    assert [i.fluorochrome for i in infos] == ["FITC", "PE"]


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        normalize_channels(["A", "B"], [None])


def test_odd_names_fixture(fixture_dir: Path) -> None:
    s = load_sample(fixture_dir / "odd_names.fcs")
    infos = normalize_channels(s.pnn, s.pns)
    assert len(infos) == len(s.pnn)
    by_pnn = {i.pnn: i for i in infos}
    assert by_pnn["CD4-FITC"].antigen == "CD4"
    assert by_pnn["CD4-FITC"].fluorochrome == "FITC"
    assert by_pnn["CD8 PE"].antigen == "CD8"
    assert by_pnn["FITC-A"].role == "unknown"
    assert any(i.role == "unknown" for i in infos)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("HLA-DR", "HLADR"), ("TCRγδ", "TCRGD"), ("TCR Vδ2", "TCRVD2"), ("Vdelta2", "VD2")],
)
def test_normalize_antigen(raw: str, expected: str) -> None:
    assert normalize_antigen(raw) == expected
