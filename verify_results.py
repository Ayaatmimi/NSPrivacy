"""Rebuild the manuscript's CIC-IDS2017 tables from public aggregate fit records."""
import argparse
import csv
import difflib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "NSPrivacy/experiments/cicids2017_service_signatures"
DATA = SRC / "evidence"
SEEDS = {42, 123, 456, 789, 1024}
PUBLIC = ("Random forest", "XGBoost", "MLP")
PRIVATE = ("DP-SGD", "Adaptive DP-SGD", "Auto-S", "DP-RandP", "DPSUR", "DiSK",
           "PATE (1,024 teachers)", "Tab-PE + RF", "NSPrivacy")
SMALL_PATE = "PATE (10 teachers)"
SUPPORT = (209649, 195, 915, 12802, 19375, 3, 9082, 215)
ORDER = (0, 4, 3, 6, 2, 1, 7, 5)
BUDGETS = ("1.0", "0.114")
STEPS = (0, 120, 240, 600, 900, 1200)
SETTINGS = ("full", "no_gate", "no_perturbation", "no_norm_penalty", "frozen_mask")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def groups(rows, keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    for group, values in result.items():
        if len(values) != len(SEEDS) or {int(r["seed"]) for r in values} != SEEDS:
            raise ValueError(f"Missing or duplicate fit in {group}")
    return result


def average(rows, name):
    return mean(float(r[name]) for r in rows)


def table(lines, title, columns):
    lines.extend(["", "## " + title, "", "| " + " | ".join(columns) + " |",
                  "|" + "---|" * len(columns)])


def entry(lines, *values):
    lines.append("| " + " | ".join(map(str, values)) + " |")


def reconstruct():
    records = [json.loads(s) for s in (DATA / "fits.jsonl").read_text().splitlines()]
    for r in records:
        cm = r["cm"]
        if (len(cm) != 8 or any(len(row) != 8 for row in cm)
                or any(type(x) != int or x < 0 for row in cm for x in row)
                or tuple(map(sum, cm)) != SUPPORT):
            raise ValueError(f"Invalid test confusion matrix for {r['method']}, seed {r['seed']}")
        r["recall"] = [cm[i][i] / SUPPORT[i] for i in range(8)]
        r["BA"] = mean(r["recall"]) * 100
        r["F1"] = mean(2 * cm[i][i] / (SUPPORT[i] + sum(col)) for i, col in enumerate(zip(*cm)))
        if not all(0 <= r[k] <= 1 for k in ("MIA_AUC", "macro_AUROC")):
            raise ValueError("AUC outside its domain")
        r["P"] = 1 - 2 * abs(r["MIA_AUC"] - .5)
        r["PUE"] = .4 * (r["BA"] / 100 + r["P"])
    data = groups(records, ("method", "epsilon"))
    main = [(m, "inf") for m in PUBLIC] + [(m, e) for e in BUDGETS for m in PRIVATE]
    if set(data) != set(main) | {(SMALL_PATE, e) for e in BUDGETS}:
        raise ValueError("Unexpected methods or budgets")
    out = ["# CIC-IDS2017 manuscript measurements", "",
           "Generated with `python verify_results.py --print`. Balanced accuracy (BA) is in percent. "
           "Each row averages five fits on the same 252,236 flows. SD uses four degrees of freedom."]
    table(out, "Table III. Held-out utility and privacy", ["Method", "ε", "BA ± SD", "Macro-F1",
                                                         "Macro-AUROC", "MIA AUC", "PUE LB"])
    for method, eps in main:
        rows = data[method, eps]
        ba = [r["BA"] for r in rows]
        entry(out, method, eps, f"{mean(ba):.2f} ± {stdev(ba):.2f}",
              *(f"{average(rows, k):.4f}" for k in ("F1", "macro_AUROC", "MIA_AUC", "PUE")))
    table(out, "Table IV. Class recalls", ["Method", "ε", "Benign", "DoS", "DDoS", "PortScan",
                                          "Brute Force", "Botnet", "Web Attack", "Infiltration", "BA fraction"])
    for m, e in main:
        rows = data[m, e]
        entry(out, m, e, *(f"{mean(r['recall'][i] for r in rows):.4f}" for i in ORDER),
              f"{average(rows,'BA') / 100:.4f}")
    table(out, "Figure 2. Budget reduction", ["Method", "BA at 1", "BA at 0.114", "Change (points)"])
    for m in PRIVATE:
        hi, lo = (average(data[m, e], "BA") for e in BUDGETS)
        entry(out, m, f"{hi:.2f}", f"{lo:.2f}", f"{lo-hi:+.2f}")
    table(out, "Table VI. Membership inference", ["Method", *BUDGETS])
    for m in (*PRIVATE, SMALL_PATE):
        entry(out, m, *(f"{average(data[m,e],'MIA_AUC'):.4f}" for e in BUDGETS))
    table(out, "Table VII. Zero audit credit", ["Method", "ε", "U", "P", "PUE LB"])
    for e in BUDGETS:
        for m in ("DP-SGD", "NSPrivacy"):
            rows = data[m, e]
            entry(out, m, e, f"{average(rows,'BA')/100:.4f}", f"{average(rows,'P'):.4f}", f"{average(rows,'PUE'):.4f}")

    steps = read_csv(SRC / "test_training_steps.csv")
    for record in steps:
        record["step"] = format(float(record["step"]), "g")
    history = groups(steps, ("epsilon", "setting", "step"))
    expected = {(e, cfg, str(step)) for e in BUDGETS for cfg in (SETTINGS if e == "0.114" else ("full",)) for step in STEPS}
    if set(history) != expected:
        raise ValueError("Incomplete training history")
    for e in BUDGETS:
        by_seed = {r["seed"]: r for r in data["NSPrivacy", e]}
        for row in history[e, "full", "1200"]:
            if not math.isclose(float(row["BA_pct"]), by_seed[int(row["seed"])]["BA"], abs_tol=1e-10):
                raise ValueError("Final trajectory and Table III disagree")
    table(out, "Table VIII. Matched ablations at ε = 0.114", ["Setting", "BA", "MIA AUC", "Dispersion"])
    for cfg in SETTINGS:
        entry(out, cfg, *(f"{average(history['0.114', cfg, '1200'], k):.4f}" for k in ("BA_pct", "MIA_AUC", "dispersion")))
    table(out, "Figure 3. Matched training trajectory at ε = 0.114", ["Update", "BA", "Dispersion", "PUE LB", "Per-fit ε bound"])
    accounting = json.loads((DATA / "count_accounting.json").read_text())
    bound = max(accounting["partition_epsilon"].values())
    if bound != accounting["per_fit_bound"] or bound > .114 or accounting["delta"] != 0:
        raise ValueError("Inconsistent count-release accounting record")
    for step in STEPS:
        rows = history["0.114", "full", str(step)]
        pue = mean(.4 * (float(r["BA_pct"]) / 100 + 1 - 2 * abs(float(r["MIA_AUC"]) - .5)) for r in rows)
        entry(out, step, f"{average(rows,'BA_pct'):.4f}", f"{average(rows,'dispersion'):.4f}", f"{pue:.4f}", f"{bound:.8f}")
    table(out, "Figure 4. One-parameter sweeps", ["Parameter", "Setting", "BA"])
    sweep = groups(read_csv(DATA / "sensitivity.csv"), ("parameter", "value"))
    grid = {"sparse": (1e-6,1e-5,1e-4,1e-3,1e-2), "design": (1e-5,1e-4,1e-3,1e-2,1e-1),
            "warm": (0,60,120,180,240,300,360,480)}
    if {(k,float(v)) for k,v in sweep} != {(k,v) for k,values in grid.items() for v in values}:
        raise ValueError("Incomplete sensitivity grid")
    for (name, value), rows in sorted(sweep.items(), key=lambda pair:(pair[0][0],float(pair[0][1]))):
        entry(out, name, value, f"{average(rows,'BA_pct'):.4f}")
    table(out, "Table IX. Profiled configurations", ["Method", "ε", "min/fit", "Peak GB", "ms/batch", "Model size"])
    costs = groups(read_csv(DATA / "cost.csv"), ("method", "epsilon"))
    for m,e in main:
        label = "Compact MLP" if m == "MLP" else m
        rows = costs[label,e]
        sizes = {r["neural_parameters"] for r in rows}
        if len(sizes) != 1:
            raise ValueError("Inconsistent parameter counts")
        size = sizes.pop()
        if not size:
            size = {"Random forest": "100 trees", "XGBoost": "150 rounds",
                    "PATE (1,024 teachers)": "150 trees", "Tab-PE + RF": "150 trees"}[label]
        entry(out, label, e, f"{average(rows,'fit_seconds')/60:.3f}", f"{average(rows,'peak_rss_bytes')/1e9:.2f}",
              f"{average(rows,'median_ms_per_batch'):.3f}", size)
    return "\n".join(out) + "\n"


def compare_local(work):
    """Read the public launcher's outputs and report complete five-seed groups."""
    if not work.is_dir():
        raise ValueError(f"Missing work directory: {work}")
    rows = []
    def add(method, eps, seed, ba):
        value = float(ba)
        if not 0 <= value <= 100:
            raise ValueError(f"Invalid balanced accuracy for {method}")
        rows.append(dict(method=method, epsilon=str(float(eps)), seed=int(seed), BA=value))

    for path in sorted((work / "logs").glob("full-*.txt")):
        for line in path.read_text().splitlines():
            if not line.startswith("{"):
                continue
            r = json.loads(line)
            if r.get("event") == "evaluation" and r["step"] == 1200 and r["setting"] == "full":
                add("NSPrivacy", r["epsilon"], r["seed"], r["BA_pct"])
    aliases = {"DP-SGD": "DP-SGD", "Adaptive_DP-SGD": "Adaptive DP-SGD", "Auto-S": "Auto-S",
               "DP-RandP_adaptation": "DP-RandP", "DPSUR_adaptation": "DPSUR", "DiSK": "DiSK",
               "Standard_MLP": "MLP", "PATE_1024": "PATE (1,024 teachers)",
               "XGBoost_balanced": "XGBoost", "DPSDA_TabPE_RF": "Tab-PE + RF"}
    for directory in ("baseline_results", "outputs"):
        for path in sorted((work / directory).glob("*.json")):
            r = json.loads(path.read_text())
            if isinstance(r, dict) and r.get("method") in aliases:
                add(aliases[r["method"]], r["epsilon"], r["seed"], r["BA_pct"])
    rf = work / "baseline_results/rf_test.csv"
    if rf.exists():
        for r in read_csv(rf):
            add("Random forest", "inf", r["seed"], r["BA_pct"])
    report = defaultdict(list)
    for line in (DATA / "fits.jsonl").read_text().splitlines():
        r = json.loads(line)
        report[r["method"], r["epsilon"]].append(100*mean(row[i]/sum(row) for i,row in enumerate(r["cm"])))
    actual = defaultdict(list)
    for r in rows:
        actual[r["method"], r["epsilon"]].append(r)
    out = ["# Local run comparison", "", "BA is balanced accuracy in percent. Deltas use unrounded means."]
    table(out, "Table III coverage", ["Method","ε","Completed seeds","Local BA ± SD","Manuscript BA","Δ (points)"])
    for key in [(m,"inf") for m in PUBLIC] + [(m,e) for e in BUDGETS for m in PRIVATE]:
        values = actual[key]
        seeds = [r["seed"] for r in values]
        if len(seeds) != len(set(seeds)) or not set(seeds) <= SEEDS:
            raise ValueError(f"Unexpected trial IDs in {key}")
        ref = mean(report[key])
        if set(seeds) == SEEDS:
            ba = [r["BA"] for r in values]
            entry(out, *key, "5/5", f"{mean(ba):.2f} ± {stdev(ba):.2f}", f"{ref:.2f}", f"{mean(ba)-ref:+.2f}")
        else:
            entry(out, *key, f"{len(seeds)}/5", "incomplete", f"{ref:.2f}", "—")
    print("\n".join(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--runs", type=Path, help="Compare local five-seed groups with Table III")
    mode.add_argument("--print", action="store_true", help="Print the reconstructed tables")
    args = parser.parse_args()
    if args.runs:
        compare_local(args.runs)
        raise SystemExit(0)
    report = reconstruct()
    if args.print:
        print(report, end="")
    else:
        snapshot = (DATA / "MANUSCRIPT_RESULTS.md").read_text()
        if report != snapshot:
            raise SystemExit("".join(difflib.unified_diff(snapshot.splitlines(True), report.splitlines(True),
                                                           fromfile="reported", tofile="recomputed")))
        print("PASS: CIC-IDS2017 Tables III, IV, VI–IX and numerical series for Figures 2–4.")
        print("Checked aggregate run records. See REPRODUCIBILITY.md for training and Table V coverage.")
