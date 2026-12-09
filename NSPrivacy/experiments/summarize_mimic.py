"""Summarize five locally supplied NSPrivacy mortality fits and replay their RDP accountant."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from opacus.accountants import RDPAccountant


def summarize(directory):
    if not directory.is_dir():
        raise ValueError(f"Missing run directory: {directory}")
    files = sorted(directory.glob("seed_*/run_record.json"))
    if len(files) != 5:
        raise ValueError(f"Expected five seed_*/run_record.json files, found {len(files)}")
    rows = []
    seeds = set()
    for path in files:
        record = json.loads(path.read_text())
        config, audit, metrics = record["config"], record["privacy_audit"], record["evaluation"]
        seed = config["public_seed"]
        if path.parent.name != f"seed_{seed}" or seed in seeds:
            raise ValueError(f"Inconsistent seed in {path}")
        seeds.add(seed)
        if config["num_classes"] != 2 or config["input_dim"] != 29:
            raise ValueError(f"Expected binary classification on 29 variables in {path}")
        if audit["private_rng_mode"] != "operating-system-seeded":
            raise ValueError(f"Debug randomness recorded in {path}")
        target, delta = audit["target_epsilon"], audit["delta"]
        if target != config["target_epsilon"] or delta != config["target_delta"]:
            raise ValueError(f"Inconsistent accountant configuration in {path}")
        steps = audit["completed_steps"]
        if (type(steps) != int or steps <= 0 or not 0 < delta < 1
                or not 0 < audit["sample_rate"] <= 1 or audit["noise_multiplier"] <= 0):
            raise ValueError(f"Invalid accountant inputs in {path}")
        accountant = RDPAccountant()
        accountant.history = [(audit["noise_multiplier"], audit["sample_rate"], steps)]
        spent = accountant.get_epsilon(delta)
        if not math.isclose(spent, audit["achieved_epsilon"], abs_tol=1e-8) or spent > target + 1e-6:
            raise ValueError(f"Accountant mismatch in {path}")
        if not metrics or "accuracy" not in metrics or "macro_auroc" not in metrics:
            raise ValueError(f"Missing ordinary test accuracy or binary AUROC in {path}")
        acc, auc = metrics["accuracy"], metrics["macro_auroc"]
        if not all(isinstance(v, (float, int)) and 0 <= v <= 1 for v in (acc, auc)):
            raise ValueError(f"Invalid performance metrics in {path}")
        rows.append(dict(seed=seed, target=target, delta=delta, epsilon=spent, accuracy=acc, AUROC=auc))
    if len({(r["target"], r["delta"]) for r in rows}) != 1:
        raise ValueError("Cannot pool runs with different privacy settings")
    return dict(per_fit=rows, mean_accuracy_pct=100*mean(r["accuracy"] for r in rows),
                mean_AUROC=mean(r["AUROC"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run_directory), indent=2, allow_nan=False))
