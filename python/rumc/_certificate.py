"""Certificate data for compiled programs."""

from typing import Literal, NotRequired, TypedDict

from blake3 import blake3


class ProofCheck(TypedDict):
    proof: Literal["lean", "paper_and_tests", "tests_only"]
    statement: dict[str, str]
    epsilon: str


class WeakerTolerance(TypedDict):
    epsilon: str
    label: str


class Certificate(TypedDict):
    status: Literal["valid", "modified", "type_only", "pinned_exact"]
    hash: str
    ir_version: int
    loaded_ir_version: NotRequired[int]
    rumc_version: str
    max_abs_deviation: float | None
    externs: list[str]
    scope: Literal["paper_theorem", "beyond_paper_theorems"]
    proof: Literal["lean", "paper_and_tests", "tests_only"]
    derivation: NotRequired[bytes]
    proof_check: NotRequired[ProofCheck]
    weaker_tolerance: NotRequired[WeakerTolerance]


def certificate_hash(lir: bytes, derivation: bytes | None = None) -> str:
    """Hash canonical LIR and, if supplied, a canonical encoded derivation."""
    if derivation is None:
        return blake3(lir).hexdigest()
    data = len(lir).to_bytes(8, "little") + lir
    data += len(derivation).to_bytes(8, "little") + derivation
    return blake3(data).hexdigest()
