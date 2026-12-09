"""Retrain synthetic students on fixed releases and score the held-out CIC-IDS2017 flows."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from dependency_distillation import metrics, sample_members
from paired_study import encode, make_tree, net
from routed_model import corrected, key

SETTINGS = {
    "full": {},
    "no_gate": {"use_mask": False},
    "no_perturbation": {"perturbation": 0.},
    "no_norm_penalty": {"design": 0.},
    "frozen_mask": {"mask_updates": 0},
}
STEPS = (0, 120, 240, 600, 900, 1200)


def record(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def trajectory(args):
    manifest = args.release / "config.json"
    if manifest.exists():
        cfg = json.loads(manifest.read_text())
        if cfg["epsilon_target"] != args.epsilon:
            raise ValueError("Requested budget differs from the saved release")
        for path, field in [(args.data, "data_sha256"), (args.extra, "extra_sha256")]:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != cfg[field]:
                    raise ValueError(f"Prepared input does not match release: {path}")
    with np.load(args.data) as data, np.load(args.extra) as extra, np.load(args.test_extra) as test:
        labels = data["y_test"]
        names = data["classes"].tolist()
        members, nonmembers = sample_members(data["y_train"], labels)
        ids = np.concatenate(members)
        raw = np.vstack([data["x_test"], data["x_train"][ids]])
        fields = np.vstack([test["extra"], extra["train"][ids]])
    targets = np.full(len(raw), names.index("Botnet"))
    for ports, label in [((21, 22), "Brute Force"), ((80, 443), "Web Attack")]:
        targets[np.isin(raw[:, 0], np.log1p(np.array(ports, float)).astype("f"))] = names.index(label)
    keys = key(raw, fields, targets, names, "service_2048", 2048)
    codes, widths = encode(raw, False)
    options = SETTINGS[args.setting].copy()
    varied = {}
    if args.sweep:
        name, value = args.sweep
        value = float(value)
        if args.setting != "full" or name not in ("sparse", "design", "warm"):
            raise ValueError("--sweep requires full and one of sparse, design, warm")
        if not np.isfinite(value) or value < 0 or (name == "warm" and (not value.is_integer() or value > net.STEPS)):
            raise ValueError("Invalid sweep value")
        options["mask_updates" if name == "warm" else name] = value
        varied = dict(parameter=name, value=value)
    record(event="start", split="test", support=np.bincount(labels).tolist(),
           epsilon=args.epsilon, setting=args.setting, seed=args.seed)
    base = args.release / "base"
    with np.load(base / f"common_{args.seed}.npz") as common, np.load(base / f"pairs_{args.seed}.npz") as pairs:
        tree = make_tree(dict(common), dict(pairs), names, widths, False, args.epsilon)
    with np.load(args.release / "evaluation" / f"service_2048_{args.seed}.npz") as lookup:
        counts, totals = lookup["table"], lookup["totals"]

    def observe(step, weights):
        if step not in STEPS or (varied and step != net.STEPS):
            return
        scores = []
        first = np.zeros(64)
        second = np.zeros(64)
        offset = 0
        for chunk in np.array_split(codes, 1 + len(codes)//2048):
            inputs = tree.evidence(chunk)[0]
            logits, cache = net.forward(weights, inputs, use_mask=options.get("use_mask", True))
            scores.append(logits)
            test_rows = max(0, min(len(chunk), len(labels) - offset))
            representation = cache[-1][:test_rows].astype(np.float64)
            first += representation.sum(axis=0)
            second += np.square(representation).sum(axis=0)
            offset += len(chunk)
        prob = corrected(np.concatenate(scores), targets, keys, counts, totals, names)
        summary, cm = metrics(prob, labels, nonmembers, names)
        variance = second/len(labels) - np.square(first/len(labels))
        disp = np.sqrt(np.maximum(0, variance)).mean()
        record(event="evaluation", step=step, seed=args.seed, setting=args.setting,
               epsilon=args.epsilon, BA_pct=summary["BA_pct"], MIA_AUC=summary["MIA_AUC"],
               dispersion=float(disp), confusion=cm.tolist(), macro_F1=summary["macro_F1"],
               macro_AUROC=summary["macro_AUROC"], **varied)

    weights = net.fit(tree, args.seed, draw_batch=lambda model, rng: model.draw(rng),
                      on_step=observe, **options)
    if args.setting == "full" and not varied:
        with np.load(base / f"model_{args.seed}.npz") as saved:
            maximum = max(float(np.max(np.abs(weights[k] - saved[k]))) for k in saved.files)
        record(event="checkpoint_comparison", seed=args.seed, max_abs_parameter_difference=maximum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "extra", "test-extra", "release"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--epsilon", type=float, choices=(1., .114), required=True)
    parser.add_argument("--setting", choices=SETTINGS, required=True)
    parser.add_argument("--sweep", nargs=2, metavar=("PARAMETER", "VALUE"),
                        help="Vary one sensitivity setting and score the final student")
    parser.add_argument("--seed", choices=net.SEEDS, type=int, required=True)
    with threadpool_limits(limits=1):
        trajectory(parser.parse_args())
