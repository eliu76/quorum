"""Named errors for quorum_flow. Malformed input never loads silently."""

from __future__ import annotations

from pathlib import Path


class QuorumFlowError(Exception):
    """Base class for every error raised deliberately by quorum_flow."""


class InvalidArgumentError(QuorumFlowError, ValueError):
    """A caller passed an invalid argument (also a ValueError)."""


class FCSReadError(QuorumFlowError):
    """An FCS file could not be read."""

    def __init__(self, path: str | Path, reason: str) -> None:
        self.path = Path(path)
        self.reason = reason
        super().__init__(f"{self.path}: {reason}")


class NotFCSError(FCSReadError):
    """The file is not an FCS file."""


class TruncatedFCSError(FCSReadError):
    """The file is an FCS file but its data section is incomplete."""


class UnsupportedFCSVersionError(FCSReadError):
    """The FCS version is not one of 2.0, 3.0 or 3.1."""


class EmptySampleError(FCSReadError):
    """The FCS file contains zero events."""


class MissingKeywordError(FCSReadError):
    """A required FCS keyword is absent."""

    def __init__(self, path: str | Path, keyword: str) -> None:
        self.keyword = keyword
        super().__init__(path, f"required keyword {keyword!r} is missing")


class CompensationError(QuorumFlowError):
    """Compensation could not be applied."""


class TransformError(QuorumFlowError):
    """A transform could not be built or applied."""


class GateTreeError(QuorumFlowError):
    """A gate tree is invalid."""


class ExportError(QuorumFlowError):
    """Exporting gated populations failed."""


def safe_message(exc: BaseException, *roots: Path) -> str:
    """``Type: message`` with the offending file's directory and any given roots scrubbed.

    For reports that are shared or committed: absolute local paths never appear in the result.
    """
    msg = exc.reason if isinstance(exc, FCSReadError) else str(exc)
    for root in roots:
        for form in {str(root), root.as_posix(), str(root.resolve()), root.resolve().as_posix()}:
            msg = msg.replace(form, "<dir>")
    return f"{type(exc).__name__}: {msg}"
