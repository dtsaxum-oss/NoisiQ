import numpy as np
import pytest

import noisiq as nq
from noisiq.ir import gates as G
from noisiq.noise import (
    AmplitudeDamping,
    CoherentRotation,
    ComposedChannel,
    KrausChannel,
    NoiseModel,
    PauliChannel,
    PhaseDamping,
    ReadoutError,
    ThermalRelaxation,
    UnitaryChannel,
    bit_flip,
    bit_phase_flip,
    depolarizing,
    pauli_channel,
    phase_flip,
)

CHANNELS = [
    pauli_channel(0.01, 0.02, 0.03),
    depolarizing(0.1),
    depolarizing(0.2, 2),
    bit_flip(0.3),
    phase_flip(0.2),
    bit_phase_flip(0.1),
    AmplitudeDamping(0.4),
    PhaseDamping(0.3),
    ThermalRelaxation(50e-6, 70e-6, 5e-6),
    CoherentRotation("X", 0.3),
    CoherentRotation("ZZ", 0.2),
    PauliChannel({"ZZ": 0.05, "XI": 0.01}),
    ComposedChannel([AmplitudeDamping(0.1), phase_flip(0.05)]),
]


@pytest.mark.parametrize("ch", CHANNELS, ids=repr)
def test_channels_are_cptp(ch):
    ks = ch.kraus()
    d = 2**ch.num_qubits
    assert np.allclose(sum(K.conj().T @ K for K in ks), np.eye(d), atol=1e-10)


@pytest.mark.parametrize("ch", CHANNELS, ids=repr)
def test_twirl_is_a_distribution_and_preserves_process_fidelity(ch):
    tw = ch.pauli_twirl()
    assert tw.is_pauli
    total = tw.p_identity + sum(tw.probabilities.values())
    assert total == pytest.approx(1.0, abs=1e-9)
    # process fidelity |Tr K|²/d² summed is invariant under twirling
    d = 2**ch.num_qubits
    f_pro = sum(abs(np.trace(K)) ** 2 for K in ch.kraus()) / d**2
    assert tw.p_identity == pytest.approx(f_pro, abs=1e-9)


def test_twirl_superoperator_matches_twirled_channel(rng):
    from noisiq.noise.channels import pauli_matrix

    ch = AmplitudeDamping(0.3)
    rho = np.array([[0.6, 0.2 - 0.1j], [0.2 + 0.1j, 0.4]])
    twirled = (
        sum(
            pauli_matrix(P) @ ch.superoperator_apply(pauli_matrix(P) @ rho @ pauli_matrix(P)) @ pauli_matrix(P)
            for P in "IXYZ"
        )
        / 4
    )
    assert np.allclose(twirled, ch.pauli_twirl().superoperator_apply(rho))


def test_amplitude_damping_closed_form():
    ch = AmplitudeDamping.from_t1(100e-6, 20e-6)
    g = 1 - np.exp(-0.2)
    assert ch.gamma == pytest.approx(g)
    out = ch.superoperator_apply(np.array([[0, 0], [0, 1]], complex))
    assert out[1, 1].real == pytest.approx(np.exp(-0.2))
    tw = ch.pauli_twirl().probabilities
    assert tw["X"] == pytest.approx(g / 4) and tw["Y"] == pytest.approx(g / 4)
    assert tw["Z"] == pytest.approx((1 - np.sqrt(1 - g)) ** 2 / 4)


@pytest.mark.parametrize("t1,t2,t", [(100e-6, 80e-6, 1e-6), (50e-6, 100e-6, 30e-6), (1.0, 0.3, 0.01)])
def test_thermal_relaxation_decay_rates(t1, t2, t):
    ch = ThermalRelaxation(t1, t2, t)
    plus = np.full((2, 2), 0.5, complex)
    one = np.array([[0, 0], [0, 1]], complex)
    assert 2 * ch.superoperator_apply(plus)[0, 1].real == pytest.approx(np.exp(-t / t2), rel=1e-9)
    assert ch.superoperator_apply(one)[1, 1].real == pytest.approx(np.exp(-t / t1), rel=1e-9)


def test_thermal_relaxation_rejects_unphysical_t2():
    with pytest.raises(ValueError):
        ThermalRelaxation(10e-6, 25e-6, 1e-6)


def test_phase_damping_equivalent_phase_flip():
    lam = 0.36
    pd = PhaseDamping(lam)
    p = (1 - np.sqrt(1 - lam)) / 2
    assert pd.pauli_twirl().probabilities["Z"] == pytest.approx(p)
    rho = np.full((2, 2), 0.5, complex)
    assert np.allclose(pd.superoperator_apply(rho), phase_flip(p).superoperator_apply(rho))


def test_coherent_rotation_twirl_and_unitarity():
    ch = CoherentRotation("Y", 0.4)
    assert ch.is_unitary
    assert ch.pauli_twirl().probabilities["Y"] == pytest.approx(np.sin(0.2) ** 2)
    with pytest.raises(ValueError):
        CoherentRotation("II", 0.1)


def test_depolarizing_conventions():
    ch = depolarizing(0.15, 2)
    assert len(ch.probabilities) == 15
    assert ch.error_probability == pytest.approx(0.15)
    r = 0.01
    assert NoiseModel.depolarizing_from_infidelity(r, 1).error_probability == pytest.approx(1.5 * r)
    assert NoiseModel.depolarizing_from_infidelity(r, 2).error_probability == pytest.approx(1.25 * r)


@pytest.mark.parametrize(
    "bad",
    [
        lambda: pauli_channel(-0.1),
        lambda: pauli_channel(0.6, 0.6),
        lambda: PauliChannel({"Q": 0.1}),
        lambda: PauliChannel({"X": 0.1, "ZZ": 0.1}),
        lambda: depolarizing(1.5),
        lambda: AmplitudeDamping(2),
        lambda: KrausChannel([np.eye(2) * 2]),
        lambda: KrausChannel([]),
        lambda: UnitaryChannel(np.ones((2, 2))),
        lambda: ComposedChannel([bit_flip(0.1), depolarizing(0.1, 2)]),
        lambda: ReadoutError(1.2),
    ],
)
def test_invalid_channels_raise(bad):
    with pytest.raises((ValueError, TypeError)):
        bad()


def test_composed_pauli_channels_combine_exactly():
    c = ComposedChannel([bit_flip(0.1), bit_flip(0.2)]).pauli_twirl()
    assert c.probabilities["X"] == pytest.approx(0.1 * 0.8 + 0.9 * 0.2)


def test_pauli_sampling_statistics():
    ch = pauli_channel(0.1, 0.05, 0.2)
    rng = np.random.default_rng(0)
    hit, x, z = ch.sample_bits(rng, 200_000)
    px = np.mean((x[:, 0] == 1) & (z[:, 0] == 0))
    py = np.mean((x[:, 0] == 1) & (z[:, 0] == 1))
    pz = np.mean((x[:, 0] == 0) & (z[:, 0] == 1))
    assert (px, py, pz) == pytest.approx((0.1, 0.05, 0.2), abs=0.004)
    assert hit.mean() == pytest.approx(0.35, abs=0.004)


def test_readout_error_confusion_matrix():
    e = ReadoutError(0.1, 0.3)
    assert np.allclose(e.confusion_matrix.sum(axis=0), 1)
    assert e.error_probability == pytest.approx(0.2)


# ----------------------------------------------------------------------------- NoiseModel
def _faults(nm, circuit, idx, d=50e-9):
    return nm.gate_faults(idx, circuit[idx], d)


def test_gate_rules_match_by_name_object_qubits_arity_and_predicate():
    c = nq.Circuit(3).h(0).cx(0, 1).x(2).cx(1, 2)
    nm = NoiseModel()
    nm.add_gate_error(bit_flip(0.1), gates="cnot")  # alias
    nm.add_gate_error(phase_flip(0.1), gates=G.H)  # gate object
    nm.add_gate_error(bit_phase_flip(0.1), qubits=[2])  # only gates fully on qubit 2
    nm.add_gate_error(depolarizing(0.1, 2), num_qubits=2, where=lambda op: op.qubits == (1, 2))
    assert [f.channel.name for f in _faults(nm, c, 0)] == ["PhaseFlip"]
    assert [f.qubits for f in _faults(nm, c, 1)] == [(0,), (1,)]
    assert [f.channel.name for f in _faults(nm, c, 2)] == ["BitPhaseFlip"]
    assert {f.channel.name for f in _faults(nm, c, 3)} == {"BitFlip", "Depolarizing"}


def test_channel_arity_mismatch_raises():
    c = nq.Circuit(3).ccx(0, 1, 2)
    nm = NoiseModel().add_gate_error(depolarizing(0.1, 2))
    with pytest.raises(ValueError, match="2-qubit channel"):
        nm.gate_faults(0, c[0], 1e-7)


def test_noise_survives_circuit_edits():
    """Rules are resolved per gate, so inserting gates never shifts noise."""
    nm = NoiseModel().add_gate_error(bit_flip(1.0), gates="CX")
    c = nq.Circuit(2).cx(0, 1)
    c2 = nq.Circuit(2).h(0).h(1).cx(0, 1)
    for circ in (c, c2):
        r = nq.simulate(circ.copy().measure_all(), nm, shots=50, seed=1)
        assert r.fault_rates()[[i for i, x in enumerate(circ) if x.name == "CX"][0]].sum() == pytest.approx(2.0)


def test_thermal_relaxation_on_gates_and_idles_uses_durations():
    nm = NoiseModel(durations=nq.noise.Durations(single_qubit=1e-6, two_qubit=4e-6))
    nm.add_thermal_relaxation(t1=100e-6, t2=100e-6)
    c = nq.Circuit(2).x(1).h(0).h(0).cx(0, 1)  # qubit 1 idles in layer 1 (after its first use)
    f = nm.gate_faults(3, c[3], 4e-6)
    assert len(f) == 2 and all(x.channel.duration == 4e-6 for x in f)
    prog = nq.backends.compile_program(c, nm)
    idle = [s for s in prog.steps if getattr(s, "kind", None) == "idle"]
    assert len(idle) == 1 and idle[0].qubits == (1,) and idle[0].channel.duration == pytest.approx(1e-6)


def test_per_qubit_thermal_parameters():
    nm = NoiseModel().add_thermal_relaxation({0: 10e-6, 1: 20e-6}, {0: 5e-6, 1: 30e-6})
    c = nq.Circuit(2).h(0).h(1)
    assert nm.gate_faults(0, c[0], 1e-6)[0].channel.t1 == 10e-6
    assert nm.gate_faults(1, c[1], 1e-6)[0].channel.t1 == 20e-6


def test_readout_errors_compose_and_reset_errors():
    nm = NoiseModel().add_readout_error(0.1).add_readout_error(0.2, qubits=[1]).add_reset_error(0.05)
    assert nm.readout_error(0).p01 == pytest.approx(0.1)
    assert nm.readout_error(1).p01 == pytest.approx(0.1 + 0.2 - 2 * 0.02)
    assert nm.reset_faults(0)[0].channel.probabilities["X"] == 0.05


def test_twirled_model_is_all_pauli():
    nm = nq.get_hardware("ibm_eagle_r3").noise_model(coherent_fraction=0.5).copy()
    nm.add_quasistatic_detuning(1e5)
    c = nq.algorithms.ghz(4)
    prog = nq.backends.compile_program(c, nm.twirled())
    assert prog.all_pauli and not prog.has_detuning


def test_explicit_error_after_instruction():
    c = nq.Circuit(2).h(0).cx(0, 1)
    nm = NoiseModel().add_error_after(0, PauliChannel({"X": 1.0}))
    assert _faults(nm, c, 0)[0].qubits == (0,)
    assert _faults(nm, c, 1) == []


def test_empty_model_is_noiseless():
    assert NoiseModel().is_empty
    r = nq.simulate(nq.Circuit(1).x(0), NoiseModel(), shots=10)
    assert r.counts == {"1": 10}


def test_uniform_depolarizing_and_repr():
    nm = NoiseModel.uniform_depolarizing(0.001)
    assert "depolarizing" in repr(nm)
    c = nq.Circuit(3).h(0).cx(0, 1).ccx(0, 1, 2)
    assert nm.gate_faults(1, c[1], 1)[0].channel.num_qubits == 2
    assert len(nm.gate_faults(2, c[2], 1)) == 3


# ----------------------------------------------------------------------------- hardware
@pytest.mark.parametrize("name", nq.list_hardware())
def test_hardware_profiles_build_models(name):
    prof = nq.get_hardware(name)
    for rep in ("exact", "pauli"):
        nm = prof.noise_model(representation=rep)
        prog = nq.backends.compile_program(nq.algorithms.ghz(3), nm)
        assert prog.channels()
        if rep == "pauli":
            assert prog.all_pauli
    assert prof.describe()["name"] == name


@pytest.mark.parametrize("name", nq.list_hardware())
def test_hardware_profiles_are_self_consistent(name):
    """T1/T2 decoherence alone must not exceed the quoted gate error, and provenance is recorded."""
    prof = nq.get_hardware(name)
    assert prof.thermal_infidelity(prof.durations.single_qubit, 1) < prof.single_qubit_error
    assert prof.thermal_infidelity(prof.durations.two_qubit, 2) < prof.two_qubit_error
    assert prof.references


def test_hardware_estimated_fields_are_validated():
    prof = nq.get_hardware("ionq_aria")
    assert "t1" in prof.describe()["estimated"]
    with pytest.raises(ValueError):
        prof.with_overrides(estimated=("not_a_field",))
    with pytest.raises(ValueError):
        prof.with_overrides(estimated=("durations.nope",))


@pytest.mark.parametrize("name", nq.list_hardware())
@pytest.mark.parametrize("k", [1, 2])
def test_hardware_gate_error_matches_datasheet_infidelity(name, k):
    """Thermal + depolarizing contributions must add up to the quoted average gate infidelity."""
    prof = nq.get_hardware(name)
    nm = prof.noise_model(idle=False, readout=False)
    c = nq.Circuit(2).h(0) if k == 1 else nq.Circuit(2).cx(0, 1)
    dur = prof.durations.single_qubit if k == 1 else prof.durations.two_qubit
    f_pro = 1.0
    for f in nm.gate_faults(0, c[0], dur):  # independent faults: process fidelities multiply
        f_pro *= 1 - f.channel.error_probability
    d = 2**k
    quoted = prof.single_qubit_error if k == 1 else prof.two_qubit_error
    assert (1 - f_pro) * d / (d + 1) == pytest.approx(quoted, rel=0.02)


def test_hardware_registry():
    prof = nq.get_hardware("ionq_aria").with_overrides(name="my_device", t1=10.0)
    nq.noise.register_hardware(prof, overwrite=True)
    assert nq.get_hardware("my_device").t1 == 10.0
    with pytest.raises(ValueError):
        nq.noise.register_hardware(prof)
    with pytest.raises(KeyError):
        nq.get_hardware("nope")
    with pytest.raises(ValueError):
        prof.with_overrides(t2=100.0)


# ----------------------------------------------------------------------------- audit regressions
def test_phase_damping_from_tphi_gives_exponential_coherence_decay():
    tphi, t = 40e-6, 15e-6
    ch = PhaseDamping.from_tphi(tphi, t)
    plus = np.full((2, 2), 0.5, complex)
    assert 2 * ch.superoperator_apply(plus)[0, 1].real == pytest.approx(np.exp(-t / tphi), rel=1e-12)


def test_asymmetric_readout_rules_compose_as_confusion_matrices():
    """A later rule sees the bit already flipped by earlier ones: M = M_b @ M_a."""
    nm = NoiseModel().add_readout_error(0.1, 0.3).add_readout_error(0.2, 0.05)
    e = nm.readout_error(0)
    assert e.p01 == pytest.approx(0.1 * (1 - 0.05) + 0.9 * 0.2)  # P(report 1 | true 0)
    assert e.p10 == pytest.approx(0.3 * (1 - 0.2) + 0.7 * 0.05)  # P(report 0 | true 1)
    # end to end, exactly: |1> read out through both rules
    p = nq.simulate(nq.Circuit(1).x(0).measure(0), nm, shots=1, backend="density_matrix").probabilities()
    assert p["0"] == pytest.approx(e.p10)


def test_twirled_quasistatic_detuning_is_markovian_dephasing():
    """Pauli models use T_phi = sqrt(2)/sigma: matches the exact Gaussian decay at its 1/e time."""
    sigma, tau = 2 * np.pi * 50e3, 3e-6
    nm = NoiseModel().add_quasistatic_detuning(sigma).twirled()
    (fault,) = nm.idle_faults(0, tau)
    assert fault.channel.probabilities["Z"] == pytest.approx(0.5 * (1 - np.exp(-sigma * tau / np.sqrt(2))))
    t_e = np.sqrt(2) / sigma
    (fault,) = nm.idle_faults(0, t_e)
    assert 1 - 2 * fault.channel.probabilities["Z"] == pytest.approx(np.exp(-0.5 * (sigma * t_e) ** 2))


@pytest.mark.parametrize("backend_opts", [dict(model="twirled"), dict(model="approximate")])
def test_twirled_detuning_does_not_depend_on_how_time_is_split(backend_opts):
    sigma, total = 1.0 / 10e-6, 10e-6
    probs = []
    for pieces in (1, 10, 50):
        c = nq.Circuit(1).h(0)
        for _ in range(pieces):
            c.delay(0, total / pieces)
        c.h(0).measure(0)
        nm = NoiseModel().add_quasistatic_detuning(sigma)
        if backend_opts["model"] == "twirled":
            r = nq.simulate(c, nm.twirled(), shots=1, backend="density_matrix")
            probs.append(r.probabilities().get("1", 0))
        else:  # frame backend twirling on the fly, exact frame statistics need many shots
            r = nq.simulate(c, nm, shots=40000, backend="frame", approximate=True, seed=pieces)
            probs.append(r.probabilities().get("1", 0))
    tol = 1e-12 if backend_opts["model"] == "twirled" else 0.012
    assert max(probs) - min(probs) < tol


def test_idle_noise_stops_after_last_use_and_waits_for_terminal_measurement():
    nm = NoiseModel().add_idle_error(lambda d: phase_flip(0.1))
    c = nq.Circuit(2).h(0).h(1).h(1).h(1)  # qubit 0 is done after layer 0
    idle = [s for s in nq.backends.compile_program(c, nm).steps if getattr(s, "kind", None) == "idle"]
    assert idle == []  # no idle noise on a qubit with nothing left to do
    c.measure_all()  # the barrier makes qubit 0 wait for the joint readout
    idle = [s for s in nq.backends.compile_program(c, nm).steps if getattr(s, "kind", None) == "idle"]
    assert sorted(s.layer for s in idle if s.qubits == (0,)) == [1, 2]


# ----------------------------------------------------------------------------- native costs & virtual Z
def test_cx_count_of_library_and_custom_gates():
    from tests.conftest import random_unitary

    rng = np.random.default_rng(0)
    expected = {
        G.CX: 1,
        G.CZ: 1,
        G.CY: 1,
        G.CH: 1,
        G.cp(np.pi): 1,
        G.ISWAP: 2,
        G.cp(0.3): 2,
        G.crx(0.4): 2,
        G.crz(0.4): 2,
        G.SWAP: 3,
        G.unitary(random_unitary(4, rng), "R"): 3,
        G.unitary(G.SWAP.matrix @ G.CX.matrix, "SWAP·CX"): 2,
        G.unitary(np.kron(G.H.matrix, G.S.matrix), "H⊗S"): 0,
        G.CCX: 6,
        G.CCZ: 6,
        G.CSWAP: 7,
        G.controlled(G.X, 3): 14,
        G.unitary(random_unitary(8, rng), "R3"): 14,
    }
    for gate, n in expected.items():
        assert G.cx_count(gate) == n, gate.name


def test_virtual_z_detection():
    assert all(G.is_virtual_z(g) for g in (G.Z, G.S, G.SDG, G.T, G.rz(0.3), G.p(0.1)))
    assert not any(G.is_virtual_z(g) for g in (G.I, G.X, G.H, G.SX, G.rx(0.3)))


@pytest.mark.parametrize("name", nq.list_hardware())
def test_hardware_native_costs_and_virtual_z(name):
    """Gate error = n native CX-type gates' depolarizing error; T1/T2 act for the whole native duration."""
    prof = nq.get_hardware(name)
    nm = prof.noise_model(idle=False, readout=False)
    t1, t2 = prof.durations.single_qubit, prof.durations.two_qubit

    def cost(gate, qubits):
        op = nq.Circuit(3).append(gate, qubits)[0]
        d = nm.durations.of(op)
        faults = nm.gate_faults(0, op, d)
        gate_err = 1 - np.prod(
            [1 - f.channel.error_probability for f in faults if f.channel.name != "ThermalRelaxation"]
        )
        thermal = [f.channel for f in faults if f.channel.name == "ThermalRelaxation"]
        assert len(thermal) == op.gate.num_qubits * (d > 0) and all(ch.duration == d for ch in thermal)
        return d, gate_err

    d_rz, e_rz = cost(G.rz(0.3), [0])
    assert d_rz == 0 and e_rz == 0  # frame update: free
    d_cx, e_cx = cost(G.CX, [0, 1])
    assert d_cx == pytest.approx(t2) and e_cx > 0
    d_sw, e_sw = cost(G.SWAP, [0, 1])
    assert d_sw == pytest.approx(3 * t2 + 2 * t1)
    assert e_sw == pytest.approx(1 - (1 - e_cx) ** 3, rel=1e-9)
    d_ccx, e_ccx = cost(G.CCX, [0, 1, 2])
    assert d_ccx == pytest.approx(6 * t2 + 5 * t1)
    assert e_ccx == pytest.approx(1 - (1 - e_cx) ** 6, rel=1e-9)


def test_hardware_cost_model_can_be_switched_off():
    prof = nq.get_hardware("ibm_heron_r3").with_overrides(native_gate_costs=False, virtual_z=False)
    nm = prof.noise_model(idle=False, readout=False)
    op = nq.Circuit(2).swap(0, 1)[0]
    assert nm.durations.of(op) == prof.durations.two_qubit
    rz = nq.Circuit(1).rz(0.3, 0)[0]
    assert nm.durations.of(rz) == prof.durations.single_qubit and nm.gate_faults(0, rz, 1e-9)


def test_twirled_t1_leaves_untouched_qubits_alone():
    """Pauli-twirled T1 would flip a waiting |0> qubit; qubits are not idled before first use."""
    prof = nq.get_hardware("ibm_eagle_r3")
    c = nq.Circuit(2).x(1).delay(1, 200e-6).measure_all()
    for rep in ("exact", "pauli"):
        r = nq.simulate(c, prof.noise_model(rep, readout=False, gate_error=False), shots=4000, seed=1)
        assert r.marginal_counts([0]) == {"0": 4000}, rep
    prog = nq.backends.compile_program(c, prof.noise_model(), idle_before_first_use=True)
    assert any(getattr(s, "kind", None) == "idle" and s.qubits == (0,) for s in prog.steps)


@pytest.mark.parametrize(
    "kwargs",
    [{"p1": -0.1}, {"p1": float("nan")}, {"p1": 1.5}, {"p1": 0.01, "p2": -0.1}, {"p1": 0.01, "readout": 2}],
)
def test_uniform_depolarizing_rejects_invalid_probabilities(kwargs):
    with pytest.raises(ValueError):
        NoiseModel.uniform_depolarizing(**kwargs)


def test_non_finite_durations_rejected():
    with pytest.raises(ValueError):
        ThermalRelaxation(1e-6, 1e-6, float("nan"))
    with pytest.raises(ValueError):
        ThermalRelaxation(float("nan"), 1e-6, 1e-7)
    with pytest.raises(ValueError):
        NoiseModel().add_quasistatic_detuning(float("nan"))
