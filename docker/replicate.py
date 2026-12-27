"""Headless runner for the scripts of the repository.

The authors' files are not edited. The protocol code rewrites its own config.py and
writes ff_log.txt in the current directory, so every run works on a private copy.
Applied from outside, and only here:
  * matplotlib.use("TkAgg") is ignored (no display);
  * ProtocolBase.s is defined: acrlnc_run_n() needs it even for the BEC channel and
    otherwise stops with NameError;
  * erasure_generator.py is run with one channel in place of ten (the paper has one hop;
    the first channel is the same with both) and, for new series, with another seed;
  * DataStorage.save_to_files writes only the newest repetition, not all of them again;
  * the erasure estimate over the whole feedback history is kept as a running sum, not
    summed again in every slot (same numbers, about three times faster; --plain disables it).
"""
import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import matplotlib

matplotlib.use("Agg")
matplotlib.use = lambda *a, **k: None

import numpy as np  # noqa: E402

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STORED = "stored"
EPS = [0.2, 0.4, 0.6, 0.8]
SIM_TYPES = {"UDP": "All together-UDP constant delay",
             "SR-ARQ": "All together-SR-ARQ", "AC-RLNC": "All together-ACRLNC"}
# Values of the paper, read from its vector figures: Fig. 3a (mean of slots 500 to 2000),
# medians of Fig. 3b for erasure rates 0 to 1, Fig. 4 at slot 110.
PAPER_3A = {"Ideal world": 0.806, "Delayed message": 2.967, "No communication": 1.707, "I-ReE": 0.809}
PAPER_3B = {"UDP": [0.804, 0.868, 0.965, 1.083, 1.279, 1.701],
            "SR-ARQ": [0.804, 0.818, 0.978, 1.591, 1.701, 1.701],
            "AC-RLNC": [0.804, 0.804, 0.805, 0.808, 0.831, 1.701]}
PAPER_4 = {"SR-ARQ": 0.628, "AC-RLNC": 0.848}


def private_copy():
    tree = os.path.join(tempfile.mkdtemp(prefix="ncmrs_"), "repo")
    shutil.copytree(SRC, tree, ignore=shutil.ignore_patterns("PastResults", "docker"))
    os.symlink(os.path.join(SRC, "MH_NC", "PastResults"),
               os.path.join(tree, "MH_NC", "PastResults"))
    os.chdir(tree)
    sys.path.insert(0, tree)
    return tree


def stored_series(store):
    """The erasure series behind MH_NC/PastResults.

    The stored erasure logs are the authors' generator with seed 0 and r = 1000 series per
    rate, not the published r = 100. Only the 90 series that the links use are written.
    """
    os.makedirs(os.path.join(store, "ch_0"))
    rng = np.random.RandomState(0)
    for eps in np.arange(0, 1, 0.1):
        draws = rng.random_sample(1000 * 50000)[:90 * 50000].reshape(90, 50000)
        for i, row in enumerate(draws if eps > 0 else []):
            name = f"BEC_series_eps_{eps:.2f}_series_{i}.csv"
            np.savetxt(os.path.join(store, "ch_0", name), np.where(row < eps, 0, 1), fmt="%d")


def make_erasures(tree, seed, out):
    """Run the authors' generator once per seed; later calls link the same files."""
    store = os.path.join(out, f"erasures_seed{seed}")
    data = os.path.join(tree, "MH_NC", "Data", "BEC")
    if seed == STORED and not os.path.isdir(store):
        stored_series(store)
    if not os.path.isdir(store):
        gen = os.path.join(tree, "MH_NC", "acrlnc_node", "erasure_generator.py")
        with open(gen, encoding="utf-8") as f:
            text = f.read()
        for old, new in (("channels_num = 10 ", "channels_num = 1 "),
                         ("np.random.seed(0)", f"np.random.seed({seed})")):
            if text.count(old) != 1:
                raise RuntimeError(f"unexpected erasure_generator.py: {old}")
            text = text.replace(old, new)
        with open(gen, "w", encoding="utf-8") as f:
            f.write(text)
        t0 = time.time()
        subprocess.run([sys.executable, gen], check=True, stdout=subprocess.DEVNULL)
        print(f"[erasures] seed {seed}: 10 x 100 series in {time.time() - t0:.0f} s", flush=True)
        shutil.move(data, store)
    os.symlink(store, data)


def patch_protocol(plain=False):
    base = importlib.import_module("ProtocolBase")
    base.s = 0.1
    storage = importlib.import_module("MH_NC.run.data_storage").DataStorage
    original = storage.save_to_files

    def save_newest(self, folder):
        newest = max(r for r, _ in self.data)
        full = self.data
        self.data = {k: v for k, v in full.items() if k[0] == newest}
        original(self, folder)
        self.data = full

    storage.save_to_files = save_newest
    if not plain:
        estimator = importlib.import_module("MH_NC.acrlnc_node.esp_est").EpsEstimator
        full_stat = estimator.stat

        def running_stat(self):
            if self.feedback_mem_factor != 0:  # limited memory (overtaking): authors' code
                return full_stat(self)
            if not hasattr(self, "run_sum"):
                self.run_sum, self.run_n = 0, 0
                put = self.update_acks_tracker

                def count(ack):
                    if ack.shape != (1,):
                        raise RuntimeError("the running estimate is for one hop only")
                    self.run_sum += 1 - ack[0]
                    self.run_n += 1
                    put(ack)
                for ack in self.acks_tracker.fifo_items():
                    self.run_sum += 1 - ack[0]
                    self.run_n += 1
                self.update_acks_tracker = count
            return np.array([self.run_sum / self.run_n]) if self.run_n else full_stat(self)

        estimator.stat = running_stat
    return base


def localization(sim_types, run_mode, style, comms, only_eps=None):
    stats = importlib.import_module("PlotStatisticsLocalization")
    stats.comms_dict = comms
    if only_eps is not None:
        original = stats.SimulationDefs

        def defs(sim_type):
            d = original(sim_type)
            d.communication_errors = list(only_eps)
            return d
        stats.SimulationDefs = defs
    return stats.PlotStatistics(sim_types, comms, run_mode, plot_style=style)


def comms_dict(load):
    return {"channel_type": "BEC", "load_protocol_sim": load, "number_of_hops": 1}


def summary(values):
    tail = values[99:]
    return {"median": float(np.median(tail)), "mean": float(tail.mean()),
            "q1": float(np.percentile(tail, 25)), "q3": float(np.percentile(tail, 75))}


def cmd_estimator(args):
    private_copy()
    kinds = ["Ideal world", "Delayed message", "No communication", "I-ReE"]
    plot = localization(kinds, "four_cases", "curves", comms_dict(True))
    plot.fig.savefig(os.path.join(args.out, "fig3a.png"), dpi=130, bbox_inches="tight")
    curves = np.array([v[0] for v in plot.mae_trajectory_values])
    np.save(os.path.join(args.out, "fig3a_curves.npy"), curves)
    for kind, curve in zip(kinds, curves):
        print(f"[fig3a] {kind:18s} mean error, slots 500-2000: {curve[500:].mean():.4f} m "
              f"(paper {PAPER_3A[kind]:.3f})")


def cmd_protocols(args):
    tag = f"_seed{args.seed}"
    make_erasures(private_copy(), args.seed, args.out)
    plot = localization(list(SIM_TYPES.values()), "IReE_and_Protocols", "box", comms_dict(True))
    plot.fig.savefig(os.path.join(args.out, f"fig3b{tag}.png"), dpi=130, bbox_inches="tight")
    out = {}
    for _, traj, eps, protocol, _ in plot.mae_trajectory_values:
        out[f"{protocol}_{eps}"] = summary(traj)
        np.save(os.path.join(args.out, f"fig3b_{protocol}_{eps}{tag}.npy"), traj)
        note = " (stored protocol result)" if protocol == "AC-RLNC" and 0 < eps < 1 else ""
        paper = PAPER_3B[protocol][round(eps * 5)]
        print(f"[fig3b] {protocol:8s} eps={eps:<4} median {out[f'{protocol}_{eps}']['median']:.4f} m "
              f"(paper {paper:.3f}){note}")
    with open(os.path.join(args.out, f"fig3b{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


def protocol_rtt(eps):
    beta = max(2, int(np.ceil(1 / max(1 - eps - 0.11, 0.15))))
    return beta * 4 - 2


def cmd_links(args):
    """New AC-RLNC simulation of the links [first, last) on the series of --seed."""
    tree = private_copy()
    make_erasures(tree, args.seed, args.out)
    base = patch_protocol(args.plain)
    run_all = importlib.import_module("MH_NC.run.run_all")
    # run_all() loops over range(rep); give it a part of the 90 links, with their own numbers
    run_all.range = lambda *a: range(args.first, args.last) if a == (90,) else range(*a)
    name = f"New_seed{args.seed}_eps{args.eps}" + ("_plain" if args.plain else "")
    comms = dict(comms_dict(False), filename=name)
    t0 = time.time()
    try:
        base.acrlnc_run_n(T=2001, RTT=4, erasure_probability=args.eps, comms_dict=comms, n=10)
    except FileNotFoundError:
        pass  # the loader at the end wants all 90 links; "fresh" joins them
    sub = os.path.join("MIXALL", f"RTT={protocol_rtt(args.eps)}_ER_I=0")
    dest = os.path.join(args.out, name, sub)
    os.makedirs(dest, exist_ok=True)
    for r in range(args.first, args.last):
        shutil.copy(os.path.join(tree, "MH_NC", "Results", name, sub, f"dec_times_rep={r}_ch=1.npy"), dest)
    print(f"[links] {name} links {args.first}-{args.last - 1}: {(time.time() - t0) / 60:.1f} min", flush=True)


def cmd_fresh(args):
    """Localization with the three protocols on the series of --seed, AC-RLNC from "links"."""
    tree = private_copy()
    make_erasures(tree, args.seed, args.out)
    past = os.path.join(tree, "MH_NC", "PastResults")
    os.unlink(past)
    os.mkdir(past)
    tag = f"seed{args.seed}_eps{args.eps}"
    os.symlink(os.path.join(args.out, f"New_{tag}"), os.path.join(past, "Demo0_BEC"))
    result = {}
    for protocol, sim_type in SIM_TYPES.items():
        plot = localization([sim_type], "single", "curves", comms_dict(True), [args.eps])
        traj = plot.mae_trajectory_values[0][1]
        np.save(os.path.join(args.out, f"fresh_{protocol}_{tag}.npy"), traj)
        result[protocol] = summary(traj)
        print(f"[fresh] {protocol:8s} {tag} median {result[protocol]['median']:.4f} m", flush=True)
    with open(os.path.join(args.out, f"fresh_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


def cmd_erasures(args):
    make_erasures(private_copy(), args.seed, args.out)


def cmd_overtake(args):
    private_copy()
    base = patch_protocol()
    stats = importlib.import_module("PlotStatisticsOvertake")
    setting = {"T": 160, "RTT": 8, "p_num": 25, "n": args.runs, "steps": 10}
    np.random.seed(args.seed)
    t0 = time.time()
    ac = base.acrlnc_overtake(filename="OT_new", load=False, **setting)
    print(f"[fig4] AC-RLNC: {args.runs} runs in {(time.time() - t0) / 60:.1f} min", flush=True)
    np.random.seed(args.seed)  # the same erasures for both protocols, as in the authors' comment
    sr = base.sr_arq_overtake(**setting)
    np.save(os.path.join(args.out, f"overtake_ac_seed{args.seed}.npy"), ac)
    np.save(os.path.join(args.out, f"overtake_sr_seed{args.seed}.npy"), sr)
    metrics, figs = stats.compare_protocols(sr, ac, Tslots=160, k_required=25, danger_last=50)
    figs[0].savefig(os.path.join(args.out, f"fig4_seed{args.seed}.png"), dpi=130, bbox_inches="tight")
    prob = {}
    for name, m in metrics.items():
        prob[name] = float(m["cdf_values"][110])
        print(f"[fig4] {name:8s} Pr[T25<=110] = {prob[name]:.3f} (paper, 1000 runs: {PAPER_4[name]:.3f}), Pr[T25<110] = "
              f"{m['reliability_at_deadline']:.3f}")
    return prob


def cmd_deadline(_args):
    private_copy()
    arc = importlib.import_module("ArcOvertakeSim")
    found = []
    original = arc.compute_deadline_slot

    def record(**kw):
        found.append(original(**kw))
        return found[-1]

    arc.compute_deadline_slot = record
    params = arc.AbortParams(  # the values of the script's own __main__ block
        decel_stage1=10.0, early_merge_offset=1.5, max_steer_deg=10.0, steering_ramp_time=0.1,
        r_margin=0, lookahead=15.0, require_all_corners_inner=True, lane_boundary_margin=0.10,
        extra_time=4.0)
    arc.DemoProtocols(protocol="SR-ARQ", msg_required=25, abort_params=params)
    print(f"[deadline] abort deadline: slot {found[0]} (paper: 110)")
    return found[0]


def cmd_demo(args):
    deadline = cmd_deadline(args)
    prob = cmd_overtake(args)
    criteria = [(f"abort deadline is slot 110 (here {deadline})", deadline == 110),
                (f"Pr[T25<=110] is higher with AC-RLNC ({prob['AC-RLNC']:.3f}) than with SR-ARQ "
                 f"({prob['SR-ARQ']:.3f})", prob["AC-RLNC"] > prob["SR-ARQ"])]
    for text, met in criteria:
        print(f"[demo] {'met    ' if met else 'NOT MET'} {text}")
    good = all(met for _, met in criteria)
    print(f"[demo] RESULT: {'PASS' if good else 'FAIL'}")
    return 0 if good else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["demo", "estimator", "protocols", "erasures", "links", "fresh",
                                       "overtake", "deadline"])
    p.add_argument("--out", default=None)
    p.add_argument("--seed", type=lambda s: s if s == STORED else int(s), default=None,
                   help="random seed; 'stored' = the erasure series of the stored results")
    p.add_argument("--eps", type=float, default=0.4)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--last", type=int, default=90)
    p.add_argument("--plain", action="store_true")
    p.add_argument("--runs", type=int, default=200)
    args = p.parse_args()
    if args.seed is None:
        args.seed = {"protocols": STORED, "demo": 5, "overtake": 5}.get(args.command, 2026)
    args.out = args.out or tempfile.mkdtemp(prefix="ncmrs_out_")
    commands = {"demo": cmd_demo, "estimator": cmd_estimator, "protocols": cmd_protocols,
                "fresh": cmd_fresh, "links": cmd_links,
                "erasures": cmd_erasures, "overtake": cmd_overtake, "deadline": cmd_deadline}
    outcome = commands[args.command](args)
    sys.exit(outcome if args.command == "demo" else 0)


if __name__ == "__main__":
    main()
