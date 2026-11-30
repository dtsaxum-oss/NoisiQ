"""Hardware noise profiles for real devices.

A :class:`HardwareProfile` stores published device figures (T1, T2, gate
infidelities, readout error, gate durations) and turns them into a
:class:`~noisiq.noise.NoiseModel` with :meth:`HardwareProfile.noise_model`.

How the numbers become noise (see ``nq.explain("hardware_profile")``):

1. Every gate and idle period gets :class:`~noisiq.noise.ThermalRelaxation` for its
   duration (T1 and T2 combined correctly).
2. The reported gate infidelity ``r`` already *includes* that decoherence, so only the
   remainder ``r - r_thermal`` is added as depolarizing noise (optionally split into a
   coherent over-rotation via ``coherent_fraction``).
3. Readout error is a classical flip of the recorded bit.

The figures below come from the cited sources (independent measurements where available,
last audited November 2026); fields no source reports are flagged in ``estimated``.
Devices change quickly — please send a PR with newer numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .channels import CoherentRotation, ThermalRelaxation, depolarizing
from .model import Durations, NoiseModel

__all__ = [
    "HardwareProfile",
    "GHZResult",
    "register_hardware",
    "get_hardware",
    "list_hardware",
]


@dataclass(frozen=True)
class GHZResult:
    """A published GHZ-state experiment, for comparing simulations with hardware."""

    n_qubits: int
    fidelity: float | None
    year: int
    source: str
    notes: str = ""


@dataclass(frozen=True)
class HardwareProfile:
    """Published noise figures for one device.

    Args:
        name: Registry key, e.g. ``"ibm_heron_r3"``.
        vendor, system: Human-readable identification.
        t1, t2: Median relaxation / coherence times in seconds (``T2 <= 2 T1``).
        single_qubit_error: Average 1-qubit gate infidelity.
        two_qubit_error: Average 2-qubit gate infidelity.
        readout_error: Average measurement assignment error.
        durations: Gate/measurement durations.
        coherent_fraction: Fraction (0–1) of the non-thermal gate error modelled as a
            systematic over-rotation instead of depolarizing noise.
        notes, references: Provenance.
        ghz_results: Published GHZ fidelities for comparison plots.
        estimated: Fields that no source reports directly and are informed estimates
            (e.g. ``("t2", "durations.measure")``); ``notes`` explains the reasoning.
    """

    name: str
    vendor: str
    system: str
    t1: float
    t2: float
    single_qubit_error: float
    two_qubit_error: float
    readout_error: float
    durations: Durations
    coherent_fraction: float = 0.0
    notes: str = ""
    references: tuple[str, ...] = ()
    ghz_results: tuple[GHZResult, ...] = field(default_factory=tuple)
    estimated: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in self.estimated:
            head, _, sub = name.partition(".")
            obj = getattr(self, head, None) if head != "estimated" else None
            if obj is None or (sub and not hasattr(obj, sub)):
                raise ValueError(f"{self.name}: unknown field {name!r} in estimated.")
        if self.t1 <= 0 or self.t2 <= 0 or self.t2 > 2 * self.t1:
            raise ValueError(f"{self.name}: need 0 < T2 <= 2·T1 (got T1={self.t1}, T2={self.t2}).")
        for f in ("single_qubit_error", "two_qubit_error", "readout_error", "coherent_fraction"):
            v = getattr(self, f)
            if not 0 <= v <= 1:
                raise ValueError(f"{self.name}: {f} must be in [0, 1], got {v}.")

    # ------------------------------------------------------------------
    def thermal_infidelity(self, duration: float, num_qubits: int = 1) -> float:
        """Average gate infidelity caused by T1/T2 alone during ``duration``."""
        ch = ThermalRelaxation(self.t1, self.t2, duration)
        f_pro_1q = 1.0 - ch.error_probability
        d = 2**num_qubits
        f_pro = f_pro_1q**num_qubits
        return (1.0 - f_pro) * d / (d + 1)

    def noise_model(
        self,
        representation: str = "exact",
        *,
        idle: bool = True,
        readout: bool = True,
        gate_error: bool = True,
        decoherence: bool = True,
        coherent_fraction: float | None = None,
    ) -> NoiseModel:
        """Build a :class:`NoiseModel` for this device.

        Args:
            representation: ``"exact"`` keeps non-Pauli channels (statevector backend);
                ``"pauli"`` twirls everything (fast stabilizer backend).
            idle: Apply T1/T2 to idle qubits.
            readout: Include readout error.
            gate_error: Include depolarizing/coherent gate error.
            decoherence: Include T1/T2 during gates (and idle, if ``idle``).
            coherent_fraction: Override the profile's coherent fraction.
        """
        if representation not in ("exact", "pauli"):
            raise ValueError("representation must be 'exact' or 'pauli'.")
        f_coh = self.coherent_fraction if coherent_fraction is None else coherent_fraction
        nm = NoiseModel(f"{self.vendor} {self.system}", self.durations)
        if decoherence:
            nm.add_thermal_relaxation(self.t1, self.t2, on_gates=True, on_idle=idle)
        if gate_error:
            for k, r, dur in (
                (1, self.single_qubit_error, self.durations.single_qubit),
                (2, self.two_qubit_error, self.durations.two_qubit),
            ):
                r_rest = max(0.0, r - (self.thermal_infidelity(dur, k) if decoherence else 0.0))
                if r_rest <= 0:
                    continue
                d = 2**k
                p_total = min(1.0, r_rest * (d + 1) / d)
                p_dep = p_total * (1 - f_coh)
                if p_dep > 0:
                    nm.add_gate_error(depolarizing(p_dep, k), num_qubits=k)
                if f_coh > 0:
                    angle = 2 * np.arcsin(np.sqrt(min(1.0, p_total * f_coh)))
                    nm.add_gate_error(CoherentRotation("Z" * k, angle), num_qubits=k)
        if readout and self.readout_error > 0:
            nm.add_readout_error(self.readout_error)
        return nm.twirled() if representation == "pauli" else nm

    def with_overrides(self, **changes) -> HardwareProfile:
        """Copy with some fields changed, e.g. ``profile.with_overrides(t1=50e-6)``."""
        return replace(self, **changes)

    def describe(self) -> dict:
        """Summary dictionary in human units."""
        return {
            "name": self.name,
            "device": f"{self.vendor} {self.system}",
            "T1 (us)": round(self.t1 * 1e6, 3),
            "T2 (us)": round(self.t2 * 1e6, 3),
            "1q error": self.single_qubit_error,
            "2q error": self.two_qubit_error,
            "readout error": self.readout_error,
            "1q gate (ns)": self.durations.single_qubit * 1e9,
            "2q gate (ns)": self.durations.two_qubit * 1e9,
            "measure (ns)": self.durations.measure * 1e9,
            "estimated": list(self.estimated),
        }

    def __repr__(self) -> str:
        return (
            f"HardwareProfile({self.name!r}: T1={self.t1 * 1e6:.4g}µs, T2={self.t2 * 1e6:.4g}µs, "
            f"1q={self.single_qubit_error:.2g}, 2q={self.two_qubit_error:.2g}, ro={self.readout_error:.2g})"
        )


_REGISTRY: dict[str, HardwareProfile] = {}


def register_hardware(profile: HardwareProfile, *, overwrite: bool = False) -> None:
    """Add a profile to the registry (``overwrite=True`` to replace an existing one)."""
    if profile.name in _REGISTRY and not overwrite:
        raise ValueError(f"A profile named {profile.name!r} already exists (pass overwrite=True).")
    _REGISTRY[profile.name] = profile


def get_hardware(name: str) -> HardwareProfile:
    """Look up a registered profile by name."""
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"No hardware profile {name!r}. Available: {', '.join(list_hardware())}") from None


def list_hardware() -> list[str]:
    """Names of all registered profiles."""
    return sorted(_REGISTRY)


# =============================================================================
# Built-in profiles
# =============================================================================
#
# Each profile cites where its numbers come from. Values that no source reports directly
# are informed estimates: they are listed in ``estimated`` and explained in ``notes``.
# Independent (non-vendor) measurements are preferred where they exist.
#
# Caveat for trapped-ion and neutral-atom profiles: these machines have effectively
# unlimited T1, and their idle error is dominated by ion/atom transport rather than by the
# gate-time-based idling NoisiQ models. Idle error on deep circuits is therefore optimistic.

_GHZ_XPLAT = "arXiv:2611.14114"  # Cross-platform GHZ benchmark via cloud services (2026)

# ----------------------------------------------------------------------------- superconducting
register_hardware(
    HardwareProfile(
        name="ibm_heron_r3",
        vendor="IBM",
        system="Heron r3",
        t1=285e-6,
        t2=312e-6,
        single_qubit_error=1.9e-4,
        two_qubit_error=1.57e-3,
        readout_error=4.2e-3,
        durations=Durations(single_qubit=32e-9, two_qubit=88e-9, measure=2.18e-6, reset=2.18e-6),
        notes=(
            "156-qubit heavy-hex lattice, tunable couplers, native CZ. Medians for ibm_pittsburgh "
            "from an independent cross-platform benchmark (calibration of July 2026). IBM's own "
            "dashboard lists layered 2q error ~2-5e-3, higher than the isolated-pair median used "
            "here. Reset duration estimated as one measurement."
        ),
        references=(_GHZ_XPLAT, "https://quantum.cloud.ibm.com/computers?type=Heron"),
        estimated=("durations.reset",),
        ghz_results=(GHZResult(21, 0.510, 2026, _GHZ_XPLAT, "ibm_pittsburgh, largest size reported."),),
    )
)

register_hardware(
    HardwareProfile(
        name="ibm_eagle_r3",
        vendor="IBM",
        system="Eagle r3",
        t1=263e-6,
        t2=147e-6,
        single_qubit_error=5.49e-4,
        two_qubit_error=1.16e-2,
        readout_error=1.35e-2,
        durations=Durations(single_qubit=50e-9, two_qubit=561e-9, measure=1.2e-6, reset=1.2e-6),
        notes=(
            "127-qubit heavy-hex lattice, ECR two-qubit gate (ibm_kyiv 2024 means; means include "
            "outlier couplers, so they sit above the medians). Eagle devices have largely been "
            "retired from IBM's fleet; kept as a mid-NISQ reference point."
        ),
        references=("arXiv:2410.00916",),
        ghz_results=(
            GHZResult(27, 0.546, 2021, "arXiv:2101.08946", "Parity verification, heavy-hex embedding."),
            GHZResult(18, 0.5165, 2019, "arXiv:1905.05720", "Multiple-quantum-coherence verification."),
        ),
    )
)

register_hardware(
    HardwareProfile(
        name="google_willow",
        vendor="Google",
        system="Willow",
        t1=68e-6,
        t2=89e-6,
        single_qubit_error=3.5e-4,
        two_qubit_error=3.3e-3,
        readout_error=7.7e-3,
        durations=Durations(single_qubit=25e-9, two_qubit=42e-9, measure=500e-9, reset=160e-9),
        notes=(
            "105-qubit square lattice, tunable couplers, native CZ (QEC chip). Means, simultaneous "
            "operation; T2 is CPMG. Measurement and reset durations estimated from the 1.1 us "
            "surface-code cycle (published as a total, not split by operation)."
        ),
        references=(
            "arXiv:2408.13687",
            "https://quantumai.google/static/site-assets/downloads/willow-spec-sheet.pdf",
        ),
        estimated=("durations.measure", "durations.reset"),
    )
)

register_hardware(
    HardwareProfile(
        name="iqm_emerald",
        vendor="IQM",
        system="Emerald",
        t1=52e-6,
        t2=35e-6,
        single_qubit_error=3.4e-4,
        two_qubit_error=4.18e-3,
        readout_error=1.24e-2,
        durations=Durations(single_qubit=20e-9, two_qubit=40e-9, measure=1.5e-6, reset=1.5e-6),
        notes=(
            "54-qubit square lattice, tunable couplers, native CZ. T1, gate and readout errors "
            "are medians from an independent cross-platform benchmark (July 2026). Its T2 median "
            "(16 us) looks like a Ramsey T2*, which cannot coexist with the measured 1q RB error "
            "under Markovian T1/T2 noise, so an echo-type T2 of 35 us is used instead. Gate and "
            "readout durations are not published there and are estimates."
        ),
        references=(_GHZ_XPLAT,),
        estimated=(
            "t2",
            "durations.single_qubit",
            "durations.two_qubit",
            "durations.measure",
            "durations.reset",
        ),
        ghz_results=(GHZResult(20, 0.421, 2026, _GHZ_XPLAT, "Largest size reported."),),
    )
)

register_hardware(
    HardwareProfile(
        name="rigetti_cepheus",
        vendor="Rigetti",
        system="Cepheus-1-108Q",
        t1=24.8e-6,
        t2=9.3e-6,
        single_qubit_error=2.63e-3,
        two_qubit_error=1.312e-2,
        readout_error=3.1e-2,
        durations=Durations(single_qubit=40e-9, two_qubit=60e-9, measure=1.5e-6, reset=1.5e-6),
        notes=(
            "108-qubit multi-chip square lattice, native CZ. Medians from an independent "
            "cross-platform benchmark (calibration of 2026-07-11); gate times from vendor docs. "
            "Measurement/reset durations are estimates."
        ),
        references=(_GHZ_XPLAT,),
        estimated=("durations.measure", "durations.reset"),
        ghz_results=(GHZResult(4, 0.491, 2026, _GHZ_XPLAT, "Automatic qubit selection."),),
    )
)

# ----------------------------------------------------------------------------- trapped ions
register_hardware(
    HardwareProfile(
        name="ionq_forte",
        vendor="IonQ",
        system="Forte",
        t1=50.0,
        t2=1.0,
        single_qubit_error=2e-4,
        two_qubit_error=7e-3,
        readout_error=5e-3,
        durations=Durations(single_qubit=130e-6, two_qubit=950e-6, measure=300e-6, reset=50e-6),
        notes=(
            "36-qubit 171Yb+ chain, all-to-all. 2q error is the median direct-RB value reported by "
            "independent users (vendor quotes ~4e-3); SPAM 0.5% per qubit from IonQ's 30-qubit "
            "benchmark paper. T1 (hyperfine, effectively unlimited) and T2 (~1 s, typical with "
            "dynamical decoupling) are estimates, as are measure/reset durations."
        ),
        references=("arXiv:2506.07866", "arXiv:2308.05071"),
        estimated=("t1", "t2", "durations.measure", "durations.reset"),
    )
)

register_hardware(
    HardwareProfile(
        name="ionq_aria",
        vendor="IonQ",
        system="Aria",
        t1=50.0,
        t2=1.0,
        single_qubit_error=5e-4,
        two_qubit_error=6e-3,
        readout_error=3.9e-3,
        durations=Durations(single_qubit=135e-6, two_qubit=600e-6, measure=300e-6, reset=50e-6),
        notes=(
            "25-qubit 171Yb+ chain, all-to-all. 1q error, SPAM and gate times from IonQ's spec "
            "page. IonQ quotes 4e-3 for 2q; no independent median was found, so 6e-3 is an "
            "estimate matching the gap seen between vendor and independent Forte numbers. "
            "T1/T2 and measure/reset durations are estimates."
        ),
        references=("https://www.ionq.com/resources/ionq-aria-practical-performance",),
        estimated=("t1", "t2", "two_qubit_error", "durations.measure", "durations.reset"),
    )
)

register_hardware(
    HardwareProfile(
        name="quantinuum_h2",
        vendor="Quantinuum",
        system="H2-1",
        t1=100.0,
        t2=1.0,
        single_qubit_error=1.9e-5,
        two_qubit_error=1.05e-3,
        readout_error=1.47e-3,
        durations=Durations(single_qubit=5e-6, two_qubit=150e-6, measure=100e-6, reset=20e-6),
        notes=(
            "56-qubit 171Yb+ QCCD racetrack, all-to-all via transport. RB gate errors from "
            "arXiv:2506.14169, SPAM from arXiv:2406.02501. T1/T2 and all durations are estimates "
            "(the 2q value includes the cooling that accompanies each gate)."
        ),
        references=("arXiv:2506.14169", "arXiv:2406.02501"),
        estimated=(
            "t1",
            "t2",
            "durations.single_qubit",
            "durations.two_qubit",
            "durations.measure",
            "durations.reset",
        ),
    )
)

register_hardware(
    HardwareProfile(
        name="quantinuum_helios",
        vendor="Quantinuum",
        system="Helios",
        t1=100.0,
        t2=1.0,
        single_qubit_error=2.5e-5,
        two_qubit_error=7.9e-4,
        readout_error=4.8e-4,
        durations=Durations(single_qubit=5e-6, two_qubit=70e-6, measure=100e-6, reset=20e-6),
        notes=(
            "98-qubit 137Ba+ QCCD with Yb+ sympathetic cooling, all-to-all via transport. "
            "Gate errors (RB, include leakage), SPAM and the ~70 us 2q gate from the system paper. "
            "The paper reports memory error per transport layer (6e-4 at depth 1, ~55 ms per "
            "layer), not T1/T2, so T1/T2 and the other durations are estimates; NoisiQ's "
            "gate-time idling under-counts that transport memory error."
        ),
        references=("arXiv:2511.05465",),
        estimated=("t1", "t2", "durations.single_qubit", "durations.measure", "durations.reset"),
    )
)

register_hardware(
    HardwareProfile(
        name="aqt_ibex",
        vendor="AQT",
        system="IBEX Q1",
        t1=1.168,
        t2=0.1632,
        single_qubit_error=2.9e-4,
        two_qubit_error=1.57e-2,
        readout_error=2.2e-3,
        durations=Durations(single_qubit=45e-6, two_qubit=335e-6, measure=300e-6, reset=50e-6),
        notes=(
            "12-qubit 40Ca+ chain (optical qubit, so T1 is ~1 s), all-to-all via MS (XX) gates. "
            "Medians from an independent cross-platform benchmark (calibration of 2026-07-21). "
            "Measure/reset durations are estimates."
        ),
        references=(_GHZ_XPLAT,),
        estimated=("durations.measure", "durations.reset"),
        ghz_results=(
            GHZResult(12, 0.711, 2026, _GHZ_XPLAT, "All qubits."),
            GHZResult(7, 0.876, 2026, _GHZ_XPLAT),
        ),
    )
)

# ----------------------------------------------------------------------------- neutral atoms
register_hardware(
    HardwareProfile(
        name="quera_rb_array",
        vendor="Harvard/QuEra",
        system="87Rb Rydberg array",
        t1=10.0,
        t2=1.0,
        single_qubit_error=8.8e-4,
        two_qubit_error=5.0e-3,
        readout_error=2e-3,
        durations=Durations(single_qubit=5e-6, two_qubit=270e-9, measure=500e-6, reset=1e-3),
        notes=(
            "Reconfigurable 87Rb tweezer array (the architecture behind QuEra's gate-based "
            "machines); connectivity by atom movement. Parallel CZ at 99.5% (Evered 2023); local "
            "1q RB 99.91%, ~270 ns CZ, 500 us imaging at ~99.8% fidelity and T2 > 1 s with "
            "dynamical decoupling (Bluvstein 2024). T1 (bounded by the ~10 s vacuum lifetime) and "
            "reset duration are estimates. Atom loss and move time are not modelled."
        ),
        references=("arXiv:2304.05420", "arXiv:2312.03982"),
        estimated=("t1", "durations.reset"),
    )
)
