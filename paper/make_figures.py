"""Regenerate every figure, table and quoted number in the NoisiQ paper.

Run from the repository root:

    python paper/make_figures.py

Outputs (all overwritten):
    paper/figures/*.pdf             figures included by main.tex
    paper/generated/numbers.tex     \\newcommand macros for every number quoted in the text
    paper/generated/profiles.tex    the hardware-profile table (from the live registry)
    paper/generated/facts.json      the same numbers, machine-readable

Every simulation is seeded, so reruns reproduce the paper exactly for a given NoisiQ
version. Timings (Fig. 8) depend on the machine.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import noisiq as nq  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
GEN = HERE / "generated"
FIG.mkdir(exist_ok=True)
GEN.mkdir(exist_ok=True)

# ----------------------------------------------------------------------------- style
# Categorical slots in fixed order (colorblind-validated palette).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#6250d6",
    "#e34948",
)
INK, MUTED, GRID = "#222222", "#666666", "#e3e3e3"
COL_W, PAGE_W = 3.4, 7.0  # inches (revtex two-column)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.5,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    }
)
nq.visualization.set_style(fontsize=9, dpi=150)

facts: dict = {"noisiq_version": nq.__version__}


def save(fig, name: str) -> None:
    fig.savefig(FIG / name)
    plt.close(fig)
    print("  wrote", name, flush=True)


def ghz_state_fidelity(result) -> tuple[float, float]:
    """GHZ fidelity from Pauli error frames: F = P(E is in ±stabilizer group of |GHZ>).

    E = X^x Z^z (up to phase) leaves |GHZ> invariant iff x is all-0 or all-1 and z has
    even weight; every other Pauli maps |GHZ> to an orthogonal GHZ-basis state.
    """
    x, z = result.final_errors
    ok = (x.all(axis=0) | ~x.any(axis=0)) & (z.sum(axis=0) % 2 == 0)
    p = float(ok.mean())
    return p, float(np.sqrt(p * (1 - p) / ok.size))


# ============================================================================= 1. propagation
def fig_propagation() -> None:
    print("propagation", flush=True)
    echo = nq.algorithms.ghz(5, uncompute=True)
    echo.name = "GHZ(5) compute-uncompute"
    tx = nq.propagate(echo, "X", qubit=2, after=2)
    tz = nq.propagate(echo, "Z", qubit=2, after=2)
    facts["echo_X"] = tx.pauli_strings()
    facts["echo_Z"] = tz.pauli_strings()
    steps = [3, 5, tx.n_layers]
    fig, axes = plt.subplots(3, 2, figsize=(PAGE_W, 4.6))
    for col, (tr, p) in enumerate(((tx, "X"), (tz, "Z"))):
        for row, s in enumerate(steps):
            ax = axes[row, col]
            nq.plot_propagation(
                tr, s, ax=ax, title=f"{p} injected on $q_2$; after layer {s}/{tr.n_layers}: {tr.pauli_string(s)}"
            )
            ax.title.set_fontsize(8)
            ax.text(
                -0.01,
                1.0,
                "abcdef"[2 * row + col],
                transform=ax.transAxes,
                fontweight="bold",
                fontsize=9,
                va="top",
                ha="right",
            )
    fig.tight_layout(h_pad=0.3, w_pad=0.6)
    save(fig, "propagation.pdf")


# ============================================================================= 2. repetition code
def fig_repetition() -> None:
    print("repetition code", flush=True)
    code = nq.algorithms.repetition_code(3, 1)
    code.name = "d=3 bit-flip code"
    noise = nq.NoiseModel.uniform_depolarizing(0.01, 0.03, readout=0.01)
    noise.name = "p1=1%, p2=3%, readout 1%, idle Z 0.4%"
    noise.add_idle_error(lambda d: nq.noise.phase_flip(0.004))
    r = nq.simulate(code, noise, shots=50_000, seed=4, trace_shots=60)
    facts["rep_backend"] = r.backend
    facts["rep_fault_free"] = r.fault_free_fraction.value
    facts["rep_output_error"] = r.output_error_rate().value
    facts["rep_output_error_err"] = r.output_error_rate().stderr
    budget_rate = r.error_budget()
    budget_burden = r.error_budget(metric="burden")
    facts["rep_top_rate"] = [(b["label"], round(b["share"], 4)) for b in budget_rate[:4]]
    facts["rep_top_burden"] = [(b["label"], round(b["share"], 4)) for b in budget_burden[:4]]

    fig, axes = plt.subplots(2, 1, figsize=(PAGE_W * 0.85, 4.3))
    nq.plot_error_heatmap(r, ax=axes[0], annotate=True, title="(a) fault rate")
    nq.plot_error_heatmap(r, metric="burden", ax=axes[1], title="(b) error burden")
    for ax in axes:
        ax.title.set_fontsize(9)
    fig.tight_layout(h_pad=0.8)
    save(fig, "repetition_heatmaps.pdf")

    shot = r.trace.first_faulty_shot(harmful=True)
    facts["rep_shot_events"] = [(e.kind, e.pauli, e.qubit, e.layer) for e in r.trace.events_for(shot)]
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W, 2.5), gridspec_kw={"width_ratios": [1.45, 1]})
    nq.plot_propagation(r, shot=shot, ax=axes[0], title="(c) one shot ending in a logical error")
    axes[0].title.set_fontsize(9)
    nq.plot_error_budget(r, metric="burden", top=6, ax=axes[1])
    axes[1].set_title("(d) error budget by burden", fontsize=9)
    axes[1].grid(axis="y", visible=False)
    fig.tight_layout(w_pad=1.5)
    save(fig, "repetition_shot_budget.pdf")

    # logical vs physical error rate, error only on data qubits before the syndrome round
    ps = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
    rows = {}
    for basis, err in (("bit", nq.noise.bit_flip), ("phase", nq.noise.phase_flip)):
        vals = []
        for p in ps:
            c3 = nq.algorithms.repetition_code(3, rounds=1, basis=basis)
            enc = nq.Circuit(5)
            if basis == "bit":
                enc.i([0, 1, 2])
            else:
                enc.h([0, 1, 2]).i([0, 1, 2]).h([0, 1, 2])
            nm = nq.NoiseModel().add_gate_error(err(p), gates="I")
            rr = nq.simulate(enc.compose(c3), nm, shots=100_000, seed=1 if basis == "bit" else 2)
            data = rr.marginal_counts(range(rr.n_clbits - 3, rr.n_clbits))
            vals.append(sum(v for k, v in data.items() if k.count("1") >= 2) / rr.shots)
        rows[basis] = vals
    facts["rep_logical"] = {"p": ps, **rows}


# ============================================================================= 3. coherent vs twirled
def fig_coherent() -> None:
    print("coherent vs twirled", flush=True)
    theta = 0.05
    over = nq.NoiseModel().add_gate_error(nq.noise.CoherentRotation("X", theta))
    ns = list(range(0, 81, 4))
    coh, tw = [], []
    for n in ns:
        c = nq.Circuit(1)
        for _ in range(n):
            c.i(0)
        c.measure(0)
        coh.append(nq.simulate(c, over, shots=1, backend="density_matrix").probabilities().get("1", 0.0))
        tw.append(nq.simulate(c, over.twirled(), shots=1, backend="density_matrix").probabilities().get("1", 0.0))
    nn = np.linspace(0, 80, 300)
    p = np.sin(theta / 2) ** 2
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    ax.plot(nn, np.sin(nn * theta / 2) ** 2, color=ORANGE, lw=1.0, alpha=0.6)
    ax.plot(nn, (1 - (1 - 2 * p) ** nn) / 2, color=BLUE, lw=1.0, alpha=0.6)
    ax.plot(ns, coh, "o", color=ORANGE, label=r"coherent $R_X(\theta)$ (exact)")
    ax.plot(ns, tw, "s", color=BLUE, label="Pauli twirl")
    ax.set_xlabel(r"number of gates $N$ with over-rotation $\theta = 0.05$")
    ax.set_ylabel(r"$P(\mathrm{outcome}\ 1)$")
    ax.set_xlim(0, 81)
    ax.set_ylim(0, None)
    ax.legend(loc="upper left")
    save(fig, "coherent.pdf")
    facts["coh_N40"] = [coh[ns.index(40)], tw[ns.index(40)]]
    facts["coh_N80"] = [coh[ns.index(80)], tw[ns.index(80)]]


# ============================================================================= 4. dynamical decoupling
def fig_dd() -> None:
    print("dynamical decoupling", flush=True)
    sigma = 2 * np.pi * 30e3
    drift = nq.NoiseModel("quasi-static detuning").add_quasistatic_detuning(sigma)
    taus = np.arange(0, 41, 4) * 1e-6
    series = {"none": [], "X2": [], "XY4": [], "X2 (Markovian model)": []}
    for tau in taus:
        c = nq.Circuit(1).h(0)
        if tau > 0:
            c.delay(0, float(tau))
        c.h(0).measure(0)
        for key in series:
            circ = c
            if key != "none" and tau > 0:
                circ = nq.suppression.apply_dd(c, key.split()[0])
            model = drift.twirled() if "Markov" in key else drift
            r = nq.simulate(circ, model, shots=8000, seed=3, backend="statevector")
            series[key].append(r.probabilities().get("1", 0.0))
    tt = np.linspace(0, 40e-6, 300)
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    ax.plot(
        tt * 1e6,
        (1 - np.exp(-(sigma**2) * tt**2 / 2)) / 2,
        color=MUTED,
        lw=0.9,
        ls="--",
        label="theory, free (Gaussian)",
    )
    ax.plot(
        tt * 1e6, (1 - np.exp(-sigma * tt / np.sqrt(2))) / 2, color=MUTED, lw=0.9, ls=":", label="theory, Markovian"
    )
    styles = {"none": (RED, "o"), "X2": (BLUE, "s"), "XY4": (AQUA, "^"), "X2 (Markovian model)": (YELLOW, "D")}
    labels = {"none": "no DD", "X2": "X2 echo", "XY4": "XY4", "X2 (Markovian model)": "X2, twirled model"}
    for key, vals in series.items():
        col, mk = styles[key]
        ax.plot(taus * 1e6, vals, mk, color=col, label=labels[key], ls="-", lw=1.0)
    ax.set_xlabel(r"idle time $\tau$ ($\mu$s)")
    ax.set_ylabel(r"$P(\mathrm{error})$")
    ax.set_ylim(-0.01, 0.53)
    ax.legend(loc="center right", ncol=1, fontsize=6.5)
    save(fig, "dd.pdf")
    i20 = list(np.round(taus * 1e6).astype(int)).index(20)
    facts["dd_tau20"] = {k: v[i20] for k, v in series.items()}
    facts["dd_sigma_khz"] = 30


# ============================================================================= 5. GHZ across hardware
GHZ_PUBLISHED = {  # arXiv:2611.14114, largest GHZ passing the GME test (Table 2)
    "ibm_heron_r3": [(21, 0.510)],
    "iqm_emerald": [(20, 0.421)],
    "rigetti_cepheus": [(4, 0.491)],
    "aqt_ibex": [(12, 0.711)],
}


def fig_ghz() -> None:
    print("GHZ across hardware", flush=True)
    profs = [
        ("ibm_heron_r3", BLUE, 30),
        ("iqm_emerald", ORANGE, 30),
        ("rigetti_cepheus", AQUA, 12),
        ("aqt_ibex", VIOLET, 12),
    ]
    out = {}
    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    for name, col, nmax in profs:
        prof = nq.get_hardware(name)
        nm = prof.noise_model("pauli")
        ns = list(range(2, nmax + 1, 1 if nmax <= 12 else 2))
        ns = sorted(set(ns) | {n for n, _ in GHZ_PUBLISHED.get(name, [])})
        fs, es = [], []
        for n in ns:
            r = nq.simulate(nq.algorithms.ghz(n), nm, shots=20_000, seed=n)
            f, e = ghz_state_fidelity(r)
            fs.append(f)
            es.append(e)
        out[name] = {"n": ns, "F": fs}
        ax.plot(ns, fs, "-", color=col, lw=1.4, label=f"{prof.vendor} {prof.system}")
        for n, f in GHZ_PUBLISHED.get(name, []):
            ax.plot([n], [f], marker="*", ms=10, color=col, mec="white", mew=0.6, ls="none", zorder=5)
            sim = fs[ns.index(n)] if n in ns else None
            out[name]["published"] = [n, f, sim]
    ax.axhline(0.5, color=MUTED, lw=0.8, ls="--")
    ax.text(29.5, 0.51, "GME threshold", ha="right", va="bottom", fontsize=6.5, color=MUTED)
    ax.set_xlabel("number of qubits $N$")
    ax.set_ylabel("GHZ state fidelity")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(1.5, 30.5)
    ax.legend(loc="lower left", fontsize=6.5)
    save(fig, "ghz_hardware.pdf")
    facts["ghz"] = out

    # Which uniform two-qubit error would make the profile reproduce the published point?
    match = {}
    for name, pts in GHZ_PUBLISHED.items():
        n, target = pts[0]
        prof = nq.get_hardware(name)
        c = nq.algorithms.ghz(n)

        def fid(p2: float, prof=prof, c=c) -> float:
            nm = prof.with_overrides(two_qubit_error=p2).noise_model("pauli")
            return ghz_state_fidelity(nq.simulate(c, nm, shots=40_000, seed=11))[0]

        lo, hi = prof.two_qubit_error, 0.5
        for _ in range(22):
            mid = np.sqrt(lo * hi)
            lo, hi = (mid, hi) if fid(mid) > target else (lo, mid)
        match[name] = [prof.two_qubit_error, float(np.sqrt(lo * hi))]
        print("   match", name, match[name], flush=True)
    facts["ghz_match"] = match

    # validation of the twirled frame estimate against exact (non-Pauli) noise
    prof = nq.get_hardware("ibm_heron_r3")
    val = []
    for n in (3, 5, 7, 9):
        c = nq.algorithms.ghz(n)
        dm = nq.simulate(c, prof.noise_model("exact"), shots=1, backend="density_matrix").fidelity.value
        sv = nq.simulate(c, prof.noise_model("exact"), shots=4000, seed=5, backend="statevector").fidelity
        fr, fe = ghz_state_fidelity(nq.simulate(c, prof.noise_model("pauli"), shots=200_000, seed=5))
        val.append({"n": n, "dm_exact": dm, "sv_exact": [sv.value, sv.stderr], "frame_twirled": [fr, fe]})
    facts["ghz_validation"] = val


# ============================================================================= 6. non-Clifford circuits on hardware
def fig_qft() -> None:
    print("QFT heatmap + deviation", flush=True)
    qft = nq.algorithms.qft(4, input_state="0101")
    qft.name = "QFT(4), input |0101>"
    prof = nq.get_hardware("ibm_heron_r3")
    r = nq.simulate(qft, prof.noise_model(), shots=4000, seed=1, trace_shots=400)
    facts["qft_backend"] = r.backend
    facts["qft_fid"] = [r.fidelity.value, r.fidelity.stderr]
    facts["qft_reason"] = r.metadata.get("backend_reason", "")
    # show the recorded trajectory whose state deviates most from the ideal one
    shot = int(np.argmax(r.trace.deviation[-1].sum(axis=0)))
    facts["qft_shot"] = shot
    facts["qft_shot_events"] = [(e.kind, e.pauli, e.qubit, e.layer) for e in r.trace.events_for(shot)]
    fig, axes = plt.subplots(2, 1, figsize=(PAGE_W, 4.6))
    nq.plot_error_heatmap(r, ax=axes[0], title="(a) fault rate, IBM Heron r3 (exact noise)")
    nq.plot_propagation(
        r,
        shot=shot,
        ax=axes[1],
        title="(b) per-qubit deviation $1-F(\\rho_q,\\rho_q^{\\mathrm{ideal}})$, one trajectory",
    )
    for ax in axes:
        ax.title.set_fontsize(9)
    fig.tight_layout(h_pad=0.6)
    save(fig, "qft.pdf")


def fig_hardware_bars() -> None:
    print("hardware comparison (non-Clifford)", flush=True)
    circuits = {
        "QFT(4)": nq.algorithms.qft(4, input_state="0101"),
        "Grover(3)": nq.algorithms.grover(3, "101"),
    }
    names = nq.list_hardware()
    res = {k: {} for k in circuits}
    for cname, c in circuits.items():
        for name in names:
            r = nq.simulate(c, nq.get_hardware(name).noise_model(), shots=2000, seed=7, backend="statevector")
            res[cname][name] = [r.fidelity.value, r.fidelity.stderr]
    facts["hw_bars"] = res
    order = sorted(names, key=lambda n: -res["QFT(4)"][n][0])
    labels = [f"{nq.get_hardware(n).vendor} {nq.get_hardware(n).system}" for n in order]
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W, 2.7), sharey=True)
    for ax, (cname, col) in zip(axes, (("QFT(4)", BLUE), ("Grover(3)", ORANGE))):
        v = [res[cname][n][0] for n in order]
        e = [res[cname][n][1] for n in order]
        y = np.arange(len(order))
        ax.barh(y, v, xerr=e, color=col, height=0.62, error_kw={"lw": 0.7, "capsize": 1.5, "ecolor": INK})
        for yi, vi in zip(y, v):
            ax.text(vi + 0.03, yi, f"{vi:.3f}", va="center", fontsize=6.5, color=INK)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.12)
        ax.set_xlabel("fidelity to ideal state")
        ax.set_title(cname, fontsize=8.5)
        ax.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=1.0)
    save(fig, "hardware_bars.pdf")

    # native gate costs: Grover's CCZ gates charged as 6 CZ vs. one 2q gate
    prof = nq.get_hardware("ibm_heron_r3")
    g = circuits["Grover(3)"]
    on = nq.simulate(g, prof.noise_model(), shots=4000, seed=9, backend="statevector").fidelity
    off = nq.simulate(
        g, prof.with_overrides(native_gate_costs=False).noise_model(), shots=4000, seed=9, backend="statevector"
    ).fidelity
    facts["native_costs_grover"] = {"on": [on.value, on.stderr], "off": [off.value, off.stderr]}


# ============================================================================= 7. scaling
def fig_scaling() -> None:
    print("scaling", flush=True)
    noise = nq.NoiseModel.uniform_depolarizing(1e-3, 1e-2, readout=1e-2)
    frame = []
    for n in (10, 30, 100, 300, 1000):
        c = nq.algorithms.ghz(n, measure=True)
        nq.simulate(c, noise, shots=100, seed=0)  # warm-up
        t = time.perf_counter()
        nq.simulate(c, noise, shots=10_000, seed=0)
        frame.append((n, time.perf_counter() - t))
        print("   frame", frame[-1], flush=True)
    sv = []
    prof = nq.get_hardware("ibm_heron_r3").noise_model()
    for n in (4, 6, 8, 10, 12, 14, 16, 18):
        c = nq.algorithms.qft(n)
        shots = 20
        t = time.perf_counter()
        nq.simulate(c, prof, shots=shots, seed=0, backend="statevector")
        sv.append((n, (time.perf_counter() - t) / shots))
        print("   statevector", sv[-1], flush=True)
    facts["scaling"] = {"frame_10k_shots": frame, "statevector_qft_per_trajectory": sv}
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.9))
    axes[0].loglog(*zip(*frame), "o-", color=BLUE)
    axes[0].set_xlabel("qubits (GHZ)")
    axes[0].set_ylabel("time (s)")
    axes[0].set_title("frame, $10^4$ shots", fontsize=7.5)
    axes[1].semilogy(*zip(*sv), "s-", color=ORANGE)
    axes[1].set_xlabel("qubits (QFT)")
    axes[1].set_title("statevector, per trajectory", fontsize=7.5)
    fig.tight_layout(w_pad=1.2)
    save(fig, "scaling.pdf")


# ============================================================================= tables & macros
def fmt_sci(v: float) -> str:
    if v == 0:
        return "0"
    e = int(np.floor(np.log10(abs(v))))
    m = v / 10**e
    ms = f"{m:.3g}"
    return f"${ms}\\times10^{{{e}}}$" if e != 0 else f"${ms}$"


def fmt_time(t: float) -> str:
    if t >= 1:
        return f"{t:.3g}\\,s"
    if t >= 1e-3:
        return f"{t * 1e3:.3g}\\,ms"
    if t >= 1e-6:
        return f"{t * 1e6:.3g}\\,$\\mu$s"
    return f"{t * 1e9:.3g}\\,ns"


def profiles_table() -> None:
    print("profiles table", flush=True)
    rows = []
    for name in nq.list_hardware():
        p = nq.get_hardware(name)
        est = set(p.estimated)

        def mark(field: str, text: str, est=est) -> str:
            return text + ("$^{\\dagger}$" if field in est else "")

        rows.append(
            " & ".join(
                [
                    f"{p.vendor} {p.system}".replace("87Rb", "$^{87}$Rb"),
                    mark("t1", fmt_time(p.t1)),
                    mark("t2", fmt_time(p.t2)),
                    mark("single_qubit_error", fmt_sci(p.single_qubit_error)),
                    mark("two_qubit_error", fmt_sci(p.two_qubit_error)),
                    mark("readout_error", fmt_sci(p.readout_error)),
                    mark("durations.single_qubit", fmt_time(p.durations.single_qubit)),
                    mark("durations.two_qubit", fmt_time(p.durations.two_qubit)),
                    mark("durations.measure", fmt_time(p.durations.measure)),
                    "\\cite{" + ",".join(CITE[name]) + "}",
                ]
            )
            + r" \\"
        )
    (GEN / "profiles.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    facts["n_profiles"] = len(rows)


CITE = {  # bibliography keys backing each profile (see the profile's `references`)
    "ibm_heron_r3": ["hernandez2026ghz"],
    "ibm_eagle_r3": ["abughanem2024"],
    "google_willow": ["acharya2025below", "willowspec"],
    "iqm_emerald": ["hernandez2026ghz"],
    "rigetti_cepheus": ["hernandez2026ghz"],
    "ionq_forte": ["chen2024benchmarking", "romero2025protein"],
    "ionq_aria": ["ionq_aria"],
    "quantinuum_h2": ["daguerre2025magic", "decross2025computational"],
    "quantinuum_helios": ["ransford2025helios"],
    "aqt_ibex": ["hernandez2026ghz"],
    "quera_rb_array": ["evered2023high", "bluvstein2024logical"],
}


def macros() -> None:
    def m(name: str, val) -> str:
        return f"\\newcommand{{\\{name}}}{{{val}}}"

    f = facts
    lines = [
        "% Generated by paper/make_figures.py. Do not edit by hand.",
        m("nqVersion", f["noisiq_version"]),
        m("nqTests", f["n_tests"]),
        m("nqProfiles", f["n_profiles"]),
        m("repFaultFree", f"{f['rep_fault_free']:.3f}"),
        m("repOutputError", f"{f['rep_output_error']:.4f}"),
        m("cohNfortyC", f"{f['coh_N40'][0]:.3f}"),
        m("cohNfortyT", f"{f['coh_N40'][1]:.3f}"),
        m("cohNeightyC", f"{f['coh_N80'][0]:.3f}"),
        m("cohNeightyT", f"{f['coh_N80'][1]:.3f}"),
        m("ddNone", f"{f['dd_tau20']['none']:.3f}"),
        m("ddXtwo", f"{f['dd_tau20']['X2']:.3f}"),
        m("ddXYfour", f"{f['dd_tau20']['XY4']:.3f}"),
        m("ddMarkov", f"{f['dd_tau20']['X2 (Markovian model)']:.3f}"),
        m("qftFid", f"{f['qft_fid'][0]:.3f}"),
        m("qftFidErr", f"{f['qft_fid'][1]:.3f}"),
        m("groverOn", f"{f['native_costs_grover']['on'][0]:.3f}"),
        m("groverOff", f"{f['native_costs_grover']['off'][0]:.3f}"),
    ]
    for name, key in (
        ("ibm_heron_r3", "Heron"),
        ("iqm_emerald", "Emerald"),
        ("rigetti_cepheus", "Cepheus"),
        ("aqt_ibex", "Ibex"),
    ):
        n, pub, sim = f["ghz"][name]["published"]
        lines += [m(f"ghz{key}N", n), m(f"ghz{key}Pub", f"{pub:.3f}"), m(f"ghz{key}Sim", f"{sim:.3f}")]
        p2, p2x = f["ghz_match"][name]
        lines += [
            m(f"ghz{key}Ptwo", f"{p2:.2g}"),
            m(f"ghz{key}Pmatch", f"{p2x:.2g}"),
            m(f"ghz{key}Ratio", f"{p2x / p2:.1f}"),
        ]
    fr = {int(a): b for a, b in f["scaling"]["frame_10k_shots"]}
    sv = {int(a): b for a, b in f["scaling"]["statevector_qft_per_trajectory"]}
    lines += [
        m("frameThousand", f"{fr[1000]:.1f}"),
        m("frameThreeHundred", f"{fr[300]:.1f}"),
        m("svTwelve", f"{sv[12] * 1e3:.0f}"),
        m("svEighteen", f"{sv[18]:.0f}"),
        m("cpuName", f["machine"]),
    ]
    v = f["ghz_validation"]
    for row, word in zip(v, ("Three", "Five", "Seven", "Nine")):
        lines += [
            m(f"val{word}Dm", f"{row['dm_exact']:.4f}"),
            m(f"val{word}Sv", f"{row['sv_exact'][0]:.4f}"),
            m(f"val{word}SvErr", f"{row['sv_exact'][1]:.4f}"),
            m(f"val{word}Fr", f"{row['frame_twirled'][0]:.4f}"),
            m(f"val{word}FrErr", f"{row['frame_twirled'][1]:.4f}"),
        ]
    lg = f["rep_logical"]
    for i in range(len(lg["p"])):
        tag = "abcdef"[i]
        lines += [m(f"repBit{tag}", f"{lg['bit'][i]:.5f}"), m(f"repPhase{tag}", f"{lg['phase'][i]:.5f}")]
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def count_tests() -> int:
    import subprocess

    out = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
        cwd=HERE.parent,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    ).stdout
    for line in out.splitlines()[::-1]:
        if "tests collected" in line or "test collected" in line:
            return int(line.split()[0])
    raise RuntimeError("could not count tests:\n" + out[-2000:])


def machine_name() -> str:
    try:
        import subprocess

        name = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        if name:
            return name
    except OSError:
        pass
    return platform.processor() or platform.machine()


if __name__ == "__main__":
    only = set(sys.argv[1:])
    steps = [fig_propagation, fig_repetition, fig_coherent, fig_dd, fig_ghz, fig_qft, fig_hardware_bars, fig_scaling]
    old = json.loads((GEN / "facts.json").read_text()) if (GEN / "facts.json").exists() else {}
    if only:
        facts = {**old, **facts}
    for step in steps:
        if not only or step.__name__ in only:
            step()
    profiles_table()
    facts["n_tests"] = count_tests()
    facts["machine"] = machine_name()
    facts["python"] = platform.python_version()
    (GEN / "facts.json").write_text(json.dumps(facts, indent=1, default=float), encoding="utf-8")
    macros()
    print("done")
