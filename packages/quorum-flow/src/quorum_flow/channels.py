"""Channel normalization: map each FCS channel to antigen, fluorochrome, measurement and role."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Literal

import yaml

Measurement = Literal["A", "H", "W"]
Role = Literal["scatter", "time", "marker", "viability", "unknown"]


@dataclass(frozen=True)
class ChannelInfo:
    index: int
    pnn: str
    pns: str | None
    antigen: str | None
    fluorochrome: str | None
    measurement: Measurement | None
    role: Role


def normalize_antigen(name: str) -> str:
    """Upper-case, strip spaces and hyphens, spell gamma-delta as GD, lone delta as D.

    Deliberate copy of ``quorum_spike.schema.normalize_antigen`` (the packages stay
    independent); ``spike/tests/test_schema.py`` checks the two stay in parity.
    ``HLA-DR`` -> ``HLADR``; ``TCRγδ`` -> ``TCRGD``; ``Vδ2``/``Vdelta2``/``Vd2`` -> ``VD2``.
    """
    s = name.replace("γδ", "gd").replace("ΓΔ", "gd").replace("δ", "d").replace("Δ", "D")
    s = s.upper().replace(" ", "").replace("-", "")
    return re.sub(r"(?<=V)DELTA(?=\d)", "D", s)


_SCATTER = re.compile(r"^(FSC|SSC|FS|SS)([-_ .]|$)", re.IGNORECASE)
_TIME = re.compile(r"^time(?![a-z])", re.IGNORECASE)
_SUFFIX = re.compile(r"[-_ ]([AHW])$", re.IGNORECASE)
_MASS_PNN = re.compile(r"^([A-Z][a-z]?)(\d{2,3})Di$")
_MASS_PNS_PREFIX = re.compile(r"^\d{2,3}[A-Za-z]{1,2}_")
_DETECTOR_ID = re.compile(r"^(FL|UV|YG|BL|VL|RL|B|V|R|Y|G)\d{1,2}$", re.IGNORECASE)


@lru_cache(maxsize=1)
def _vocab() -> dict[str, object]:
    text = resources.files("quorum_flow").joinpath("channels_vocab.yaml").read_text("utf-8")
    raw = yaml.safe_load(text)
    fluors: list[tuple[str, re.Pattern[str]]] = []
    for name in sorted(raw["fluorochromes"], key=len, reverse=True):
        body = "".join(r"[-_ ]?" if c in "- " else re.escape(c) for c in name)
        fluors.append((name, re.compile(rf"(?<![A-Za-z0-9]){body}(?![A-Za-z0-9])", re.IGNORECASE)))
    return {
        "fluors": fluors,
        "viability": re.compile("|".join(raw["viability"])),
        "aliases": {normalize_antigen(k): v for k, v in raw["antigen_aliases"].items()},
        "clones": {normalize_antigen(k): v for k, v in raw["clones"].items()},
    }


def _find_fluorochrome(text: str) -> tuple[str | None, str]:
    """Return (canonical fluorochrome, text with it removed)."""
    for name, pat in _vocab()["fluors"]:  # type: ignore[attr-defined]
        m = pat.search(text)
        if m:
            return name, text[: m.start()] + " " + text[m.end() :]
    return None, text


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip(" -_/")


def _is_viability(text: str) -> bool:
    key = re.sub(r"[\s\-_/]", "", text).upper()
    return bool(_vocab()["viability"].search(key))  # type: ignore[attr-defined]


def _antigen(text: str) -> str | None:
    text = _clean(text)
    if not text or _DETECTOR_ID.match(text):
        return None
    key = normalize_antigen(text)
    v = _vocab()
    clones: dict[str, str] = v["clones"]  # type: ignore[assignment]
    aliases: dict[str, str] = v["aliases"]  # type: ignore[assignment]
    return clones.get(key) or aliases.get(key) or key


def _one(index: int, pnn: str, pns: str | None) -> ChannelInfo:
    pns = pns or None
    if _SCATTER.match(pnn):
        meas = _SUFFIX.search(pnn)
        m: Measurement | None = meas.group(1).upper() if meas else None  # type: ignore[assignment]
        return ChannelInfo(index, pnn, pns, None, None, m, "scatter")
    if _TIME.match(pnn):
        return ChannelInfo(index, pnn, pns, None, None, None, "time")

    mass = _MASS_PNN.match(pnn)
    measurement: Measurement | None = None
    if mass:
        fluor: str | None = mass.group(1) + mass.group(2)
        pnn_text = ""
        pns_text = _MASS_PNS_PREFIX.sub("", pns) if pns else ""
    else:
        suffix = _SUFFIX.search(pnn)
        pnn_text = pnn[: suffix.start()] if suffix else pnn
        if suffix:
            measurement = suffix.group(1).upper()  # type: ignore[assignment]
        fluor, pnn_text = _find_fluorochrome(pnn_text)
        pns_text = pns or ""
        if pns_text:
            pns_fluor, pns_text = _find_fluorochrome(pns_text)
            fluor = pns_fluor or fluor

    label = _clean(pns_text) or _clean(pnn_text)
    if _is_viability(pns or "") or (not pns and _is_viability(pnn)):
        return ChannelInfo(index, pnn, pns, None, fluor, measurement, "viability")
    antigen = _antigen(label)
    return ChannelInfo(
        index, pnn, pns, antigen, fluor, measurement, "marker" if antigen else "unknown"
    )


def normalize_channels(pnn: list[str], pns: list[str | None]) -> list[ChannelInfo]:
    """Describe every channel; a channel with no recognizable marker gets role ``unknown``."""
    if len(pnn) != len(pns):
        raise ValueError(f"pnn has {len(pnn)} names but pns has {len(pns)}")
    return [_one(i, n, s) for i, (n, s) in enumerate(zip(pnn, pns, strict=True))]
