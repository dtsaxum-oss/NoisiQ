# Changelog

All notable changes are listed here. The project follows [Semantic Versioning](https://semver.org/);
before 1.0 minor versions may break the API.

## [Unreleased]

## [0.3.0] — 2026-12-01

First release published on PyPI. Tagged `v0.3.0`.

### Added
- Hardware profiles `google_willow`, `iqm_emerald`, `rigetti_cepheus`, `quantinuum_helios`,
  `aqt_ibex` and `quera_rb_array`.
- `HardwareProfile.estimated` lists values that are informed estimates rather than published
  figures; shown by `describe()`.

### Changed
- Audited the built-in profiles against independent benchmarks (November 2026).
  `ibm_heron_r3`: 2q error 3.0e-3 → 1.57e-3, CZ 200 → 88 ns, 1q 50 → 32 ns, measure 1.2 → 2.18 µs.
  `ionq_forte`: 2q error 4e-3 → 7e-3 (independent median), 2q gate 600 → 950 µs.
  `quantinuum_h2`: 1q 3e-5 → 1.9e-5, 2q 1.5e-3 → 1.05e-3, SPAM 2e-3 → 1.47e-3.
  `ionq_aria`: 1q 6e-4 → 5e-4. Simulated results with these profiles change accordingly.

### Changed (modelling)
- Hardware profiles charge gates by their native decomposition (`HardwareProfile.native_gate_costs`,
  default on): a gate needing `n` CX-type gates — counted exactly from its matrix by the new
  `noisiq.ir.gates.cx_count` (SWAP 3, iSWAP/CP 2, Toffoli 6, Fredkin 7) — gets `n` native
  two-qubit gates' error and duration, still attributed to the gate as written. Before, SWAP cost
  one CX and 3-qubit gates got no gate error at all and a fixed 600 ns duration.
- Hardware profiles treat 1-qubit diagonal gates (Z, S, T, RZ, P) as virtual: no time, no error
  (`HardwareProfile.virtual_z`, default on).
- Pauli (twirled) models replace quasi-static detuning by Markovian dephasing with
  `T_φ = √2/σ`. The old per-interval Gaussian twirl depended on how time was split (ten times
  more layers gave ten times less dephasing).
- Idle noise and detuning no longer act on a qubit before its first instruction (it sits in |0⟩,
  where T1/T2 do nothing but twirled T1 would flip it). `compile_program(..., idle_before_first_use=True)`
  restores the old behaviour.
- New `noise.PerOperation` gate-rule spec for noise that depends on the gate itself.

### Fixed
- `from_qasm` raises `QASMParseError` for recursive `gate` definitions (was a `RecursionError`),
  unevaluable or non-finite parameter expressions (`1/0`, `10^400`, `sqrt(-1)`) and a bare `reset`.
- `NoiseModel.uniform_depolarizing` rejects probabilities outside [0, 1] and NaN (a negative or NaN
  `p1` silently produced a model with no noise or `p2 = 1`). `ThermalRelaxation` and
  `add_quasistatic_detuning` reject NaN / infinite durations and σ.
- `Result.instruction_rates()` and the `"rate"` error budget counted a correlated multi-qubit
  fault once per qubit (a CX with 2-qubit depolarizing `p` reported ≈ 1.6 `p`). They now give the
  probability that the instruction had at least one fault, from the new
  `Result.instruction_fault_shots`. Per-qubit `fault_rates()` is unchanged.
- Several readout-error rules on one qubit with `p01 ≠ p10` combined incorrectly; their
  confusion matrices are now multiplied.
- `ibm_eagle_r3` no longer lists GHZ results measured on other devices (ibmq_montreal and a
  2019 IBM device).

### Tests
- New regression tests for `PhaseDamping.from_tphi`, idle noise after a qubit's last use, the
  quasi-static Ramsey decay law, the twirled detuning formula, Hellinger fidelity values,
  correlated and coherent instruction rates, and asymmetric readout composition. The datasheet
  infidelity check now covers every hardware profile for 1- and 2-qubit gates. Removed an
  always-true assertion and dead code.

## [0.2.0] — 2026-11-19

Complete overhaul for public release. **Breaking:** the API changed throughout.

### Added
- Arbitrary circuits: full gate library (SX, RX/RY/RZ, P, U, CY, CH, CP, CRX/CRY/CRZ, iSWAP, CCX,
  CCZ, CSWAP, multi-controlled X/Z, custom unitaries), `inverse`, `compose`, `repeat`,
  X/Y/Z-basis measurement, reset, delay, barrier, feed-forward on any gate and multi-bit conditions.
- Rule-based `NoiseModel` (gate/qubit/arity/predicate rules, idle noise from gate durations,
  readout and reset errors, quasi-static detuning, explicit error injection, `twirled()`).
- Channels: generic `PauliChannel`, `KrausChannel`, `ThermalRelaxation`, `PhaseDamping`,
  `CoherentRotation`, `ReadoutError`, exact Pauli twirling for every channel.
- `simulate()` with automatic backend selection; vectorized Pauli-frame backend (hundreds of
  qubits); shot-vectorized statevector backend; exact density-matrix backend; fixed Qiskit Aer backend.
- `Result` with fault statistics, error budget, output error rate, fidelity, save/load, compare.
- `propagate()` for exact error injection/propagation; `fault_spread()`.
- One layout engine + renderer; data-driven heatmaps; propagation plots/animations (GIF/HTML);
  error budget with percentages; counts vs ideal; comparisons; Bloch/density plots.
- `noisiq.algorithms` (Bell, GHZ incl. echo/uncompute, DJ, BV, QFT, Grover, QPE, repetition
  codes, teleportation); OpenQASM 2 import/export; Qiskit adapters.
- `nq.explain()` and generated `docs/math.md`; documentation, examples, tour notebook.
- ~430 tests incl. cross-backend physics checks and fuzzing; CI with lint and multiple Pythons.

### Fixed
- T1 double counting in idle T1/T2 noise; wrong Pauli-twirl formulas; `0.99` probability rescaling.
- Hardware profiles applied either T1 or T2 (never both) and ignored decoherence in gate error.
- Hahn-echo DD flipped the logical state; DD crashed on measurements.
- Gate angles were parsed from rounded gate names; custom Clifford gates were rejected.
- Trajectory backend ran out of memory at ~15 qubits.
- Heatmap halos ignored the simulated noise.

### Removed
- TSim backend and the `bloqade-tsim` dependency; unfinished magic-state-distillation scaffold;
  course notebooks and LaTeX build artifacts (still available in git history).

## [0.1.0] — 2026-04-05
- Initial package skeleton developed during the UCLA QNT SCI 412 lab course (Spring 2026).

[Unreleased]: https://github.com/dtsaxum-oss/NoisiQ/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/dtsaxum-oss/NoisiQ/releases/tag/v0.3.0
