"""Small input snapshots can cross threads without carrying Qt objects."""

from dataclasses import dataclass, field
from .models import Cuts, DatasetMeta, ROI, DEFAULT_PORT_ROIS, validate_rois


@dataclass(frozen=True)
class Run:
    meta: DatasetMeta
    cuts: Cuts
    rois: tuple[ROI, ...]

    def __post_init__(self):
        self.cuts.validate(self.meta)
        validate_rois(self.rois)


@dataclass(frozen=True)
class QuantumOptions:
    resolution_ns: float = 1.5625
    largest_ms: float = 1.0
    points: int = 24
    offsets: int = 4
    energy_keV: float = 26.5
    beta: float = 1.58e-9
    blade_um: float = 150.0
    cdte_mm: float = 1.0
    other_transmission: float = 1.0
    tolerance: float = 0.0


@dataclass(frozen=True)
class IFMOptions:
    dark: int = 2
    pair: int = 5
    normalization: str = "duration"
    manual_scale: float = 1.0
    energy_keV: float = 26.5
    beta: float = 1.5829974e-9
    thickness_mm: float = 0.186
    angle_deg: float = 4.279


@dataclass
class Session:
    """Committed datasets and geometry. Results are owned by the receiving tab."""

    datasets: dict[str, DatasetMeta] = field(default_factory=dict)
    rois: dict = field(
        default_factory=lambda: {"out": list(DEFAULT_PORT_ROIS), "in": list(DEFAULT_PORT_ROIS)}
    )
    revision: int = 0
