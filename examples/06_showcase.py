"""Build the NoisiQ feature-tour page: every figure, animation and number it shows.

Run:  python examples/06_showcase.py [output_dir]

Writes ``index.html`` (from ``examples/showcase/page.html``), ``facts.json`` and ``img/``
to ``examples/output/showcase/`` by default. Open ``index.html`` in a browser, or publish
the folder as a static site. Takes about a minute.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import noisiq as nq  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "output" / "showcase"
IMG = OUT / "img"
IMG.mkdir(parents=True, exist_ok=True)
facts: dict = {}


def save(fig, name: str, dpi: int = 110) -> None:
    fig.savefig(IMG / name, bbox_inches="tight", dpi=dpi, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ 1. arbitrary circuits
custom = nq.Circuit(4, name="Anything goes")
custom.h(range(3)).cx(0, 3).rz(np.pi / 4, 1).ccx(0, 1, 2)
custom.unitary(nq.ir.gates.rx(0.7).matrix @ nq.ir.gates.S.matrix, [3], name="MyGate")
custom.cp(np.pi / 8, 2, 3).swap(0, 1).measure(2, basis="X")
custom.c_if(0).z(3)
custom.reset(2).delay(1, 2e-6).measure_all()
save(nq.draw_circuit(custom).fig, "circuit_custom.png")
save(nq.draw_circuit(nq.algorithms.qft(4)).fig, "circuit_qft.png")
save(nq.draw_circuit(nq.algorithms.grover(3, "101")).fig, "circuit_grover.png")
save(nq.draw_circuit(nq.algorithms.teleportation()).fig, "circuit_teleport.png")
save(nq.draw_circuit(nq.algorithms.repetition_code(3, 1)).fig, "circuit_repetition.png")

# ------------------------------------------------------------------ 2. propagation stepper
echo = nq.algorithms.ghz(5, uncompute=True)
for pauli in ("X", "Z"):
    trace = nq.propagate(echo, pauli, qubit=2, after=2)
    facts[f"echo_{pauli}"] = trace.pauli_strings()
    for step in range(trace.n_layers + 1):
        save(nq.plot_propagation(trace, step).fig, f"prop_{pauli}_{step:02d}.png", dpi=95)
facts["echo_layers"] = trace.n_layers

# ------------------------------------------------------------------ 3. noisy run + trace
code = nq.algorithms.repetition_code(3, 1)
noise = nq.NoiseModel.uniform_depolarizing(0.01, 0.03, readout=0.01)
noise.add_idle_error(lambda d: nq.noise.phase_flip(0.004))
r = nq.simulate(code, noise, shots=20000, seed=4, trace_shots=40)
shot = r.trace.first_faulty_shot(harmful=True)
facts["noisy_shot"] = shot
facts["noisy_events"] = [(e.kind, e.pauli, e.qubit, e.layer) for e in r.trace.events_for(shot)]
nq.save_animation(nq.animate_propagation(r, shot=shot), IMG / "noisy_trace.gif", fps=2)
save(nq.plot_propagation(r, shot=shot).fig, "noisy_final.png")
save(nq.plot_error_heatmap(r, annotate=True).fig, "heat_rate.png")
save(nq.plot_error_heatmap(r, metric="burden").fig, "heat_burden.png")
save(nq.plot_error_budget(r, metric="burden"), "budget.png")
save(nq.plot_qubit_errors(r), "qubit_errors.png")
facts["rep_fault_free"] = round(r.fault_free_fraction.value, 4)
facts["rep_output_error"] = round(r.output_error_rate().value, 4)

tele = nq.algorithms.teleportation(measure_basis="X")
last_h = [i for i, inst in enumerate(tele) if inst.name == "H"][-1]
save(nq.plot_propagation(nq.propagate(tele, "X", 0, after=last_h)).fig, "teleport_wrong_correction.png")

# same circuit, different noise -> different halos
g4 = nq.algorithms.ghz(4, measure=True)
only_h = nq.NoiseModel("errors on H only").add_gate_error(nq.noise.depolarizing(0.05), gates="H")
only_cx = nq.NoiseModel("errors on CX only").add_gate_error(nq.noise.depolarizing(0.05, 2), gates="CX")
save(nq.plot_error_heatmap(nq.simulate(g4, only_h, shots=5000, seed=1), vmax=0.08).fig, "heat_H.png")
save(nq.plot_error_heatmap(nq.simulate(g4, only_cx, shots=5000, seed=1), vmax=0.08).fig, "heat_CX.png")

# ------------------------------------------------------------------ 4. hardware + coherent errors
qft = nq.algorithms.qft(4, input_state="0101")
rq = nq.simulate(qft, nq.get_hardware("ibm_eagle_r3").noise_model(), shots=600, seed=1, trace_shots=40)
facts["qft_fidelity"] = [round(rq.fidelity.value, 3), round(rq.fidelity.stderr, 3)]
save(nq.plot_error_heatmap(rq).fig, "qft_heat.png")
save(nq.plot_propagation(rq).fig, "qft_deviation.png")
save(nq.plot_bloch(rq), "qft_bloch.png", dpi=90)
save(nq.visualization.plot_hardware_comparison(nq.algorithms.bernstein_vazirani("1011011"), shots=5000), "hardware.png")

over = nq.NoiseModel().add_gate_error(nq.noise.CoherentRotation("X", 0.05))
ns = list(range(0, 61, 4))
coh, tw = [], []
for n in ns:
    c = nq.Circuit(1)
    for _ in range(n):
        c.i(0)
    c.measure(0)
    coh.append(nq.simulate(c, over, shots=1, backend="density_matrix").probabilities().get("1", 0))
    tw.append(nq.simulate(c, over.twirled(), shots=1, backend="density_matrix").probabilities().get("1", 0))
fig, ax = plt.subplots(figsize=(6, 3.2), dpi=110)
ax.plot(ns, coh, "o-", color="#c2410c", label="coherent (exact)")
ax.plot(ns, tw, "s--", color="#2563eb", label="Pauli-twirled")
ax.set_xlabel("number of gates with a 0.05 rad over-rotation")
ax.set_ylabel("P(wrong outcome)")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
save(fig, "coherent.png")
facts["coherent_28"] = [round(coh[ns.index(28)], 3), round(tw[ns.index(28)], 3)]

# ------------------------------------------------------------------ 5. dynamical decoupling
ramsey = nq.Circuit(1, name="Ramsey, 20 µs wait").h(0).delay(0, 20e-6).h(0).measure(0)
drift = nq.NoiseModel("30 kHz quasi-static drift").add_quasistatic_detuning(2 * np.pi * 30e3)
dd = {}
for seq in (None, "X2", "XY4"):
    circ = ramsey if seq is None else nq.suppression.apply_dd(ramsey, seq)
    dd[seq or "no DD"] = nq.simulate(circ, drift, shots=4000, seed=1, backend="statevector")
dd["X2, Markovian model"] = nq.simulate(
    nq.suppression.apply_dd(ramsey, "X2"), drift.twirled(), shots=4000, seed=1, backend="statevector"
)
facts["dd"] = {k: round(v.probabilities().get("1", 0), 3) for k, v in dd.items()}
save(nq.draw_circuit(nq.suppression.apply_dd(ramsey, "XY4")).fig, "dd_circuit.png")

# ------------------------------------------------------------------ 6. error correction payoff
qec = {}
for p in (0.01, 0.03, 0.06, 0.1):
    encode = nq.Circuit(5).i([0, 1, 2])
    nm = nq.NoiseModel().add_gate_error(nq.noise.bit_flip(p), gates="I")
    rr = nq.simulate(encode.compose(nq.algorithms.repetition_code(3, 1)), nm, shots=20000, seed=1)
    data = rr.marginal_counts(range(rr.n_clbits - 3, rr.n_clbits))
    qec[str(p)] = round(sum(v for k, v in data.items() if k.count("1") >= 2) / rr.shots, 4)
facts["qec"] = qec

# ------------------------------------------------------------------ 7. scale
big = nq.algorithms.ghz(300, layout="tree", measure=True)
t0 = time.time()
rb = nq.simulate(big, nq.NoiseModel.uniform_depolarizing(1e-3), shots=10000, seed=0)
facts["big"] = {"qubits": 300, "shots": 10000, "seconds": round(time.time() - t0, 2)}

# ------------------------------------------------------------------ page
(OUT / "facts.json").write_text(json.dumps(facts, indent=1), encoding="utf-8")
template = (HERE / "showcase" / "page.html").read_text(encoding="utf-8")
page = "<!doctype html>\n" + template.replace("__FACTS__", json.dumps(facts))
(OUT / "index.html").write_text(page, encoding="utf-8")
print(f"wrote {OUT / 'index.html'} and {len(list(IMG.iterdir()))} figures")
