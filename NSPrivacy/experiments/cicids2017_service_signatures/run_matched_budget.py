"""Fit and replay the fixed service_2048 classifier at either benchmark budget."""
import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from routed_model import run
from train_base import net, train


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def rounded_budget(epsilon):
    cutoff = math.ceil(65536 * math.exp(-epsilon))
    return math.log(65536 / cutoff)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('cic7.npz'))
    parser.add_argument('--extra', type=Path, default=Path('transport.npz'))
    parser.add_argument('--epsilon', type=float, choices=(.114, 1.), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    start = time.monotonic()
    epsilon = args.epsilon
    cfg = dict(method='service_2048', seeds=list(net.SEEDS), split='validation',
               epsilon_target=epsilon, delta=0, synthetic_updates=net.STEPS,
               synthetic_batch=net.BATCH, data_sha256=digest(args.data),
               extra_sha256=digest(args.extra))
    partitions = dict(common=4*rounded_budget(epsilon/4),
                      rare=2*rounded_budget(epsilon/2),
                      calibration=sum(rounded_budget(epsilon*w/114) for w in (94, 20)))
    cfg.update(partition_epsilon=partitions, per_fit_bound=max(partitions.values()))
    if cfg['per_fit_bound'] > epsilon:
        raise ValueError('Rounded mechanism exceeds the specified budget')
    args.base = args.output / 'base'
    args.root = args.output / 'evaluation'
    manifest = args.output / 'config.json'
    if args.verify:
        if json.loads(manifest.read_text()) != cfg:
            raise ValueError('Checkpoint configuration or input hash mismatch')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        manifest.write_text(json.dumps(cfg, indent=2) + '\n')
    print(json.dumps(cfg, sort_keys=True), flush=True)
    print('Python', platform.python_version(), 'NumPy', np.__version__, 'SciPy',
          scipy.__version__, 'scikit-learn', sklearn.__version__, flush=True)
    with threadpool_limits(limits=1):
        if not args.verify:
            train(args.data, args.base, epsilon)
        print('method seed validation_BA_pct macro_F1', flush=True)
        run(args, epsilon, variants=[('service_2048', 2048)])
    action = 'Verified five saved fits' if args.verify else 'Completed five fits'
    print(f'{action} in {time.monotonic()-start:.1f} seconds', flush=True)


if __name__ == '__main__':
    main()
