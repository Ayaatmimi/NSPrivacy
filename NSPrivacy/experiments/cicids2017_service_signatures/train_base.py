"""Train five base students on the model-training partition for the service study."""
import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from dependency_distillation import CONDITIONAL_CLASSES, privatize, table_counts
from paired_study import encode, geometric, make_tree, net, release_pairs, split_ids


def train(data, output, epsilon=.114):
    with np.load(data, allow_pickle=False) as arrays:
        if arrays['features'].tolist() != net.FIELDS:
            raise ValueError('Expected the seven benchmark fields in their saved order')
        names = arrays['classes'].tolist()
        use = ~split_ids(arrays['source_row_train'])
        labels = arrays['y_train'][use].astype(int)
        codes, widths = encode(arrays['x_train'][use], False)

    raw = table_counts(codes, labels, names, widths)
    common_counts = {
        key: counts for key, counts in raw.items()
        if names[int(key.split('_')[1])] in CONDITIONAL_CLASSES
    }
    output.mkdir(parents=True, exist_ok=False)
    for seed in net.SEEDS:
        pairs = release_pairs(codes, labels, names, widths, epsilon)
        common = privatize(common_counts, noise=lambda shape: geometric(shape, epsilon / 4))
        tree = make_tree(common, pairs, names, widths, False, epsilon)
        weights = net.fit(tree, seed, draw_batch=lambda model, rng: model.draw(rng))
        np.savez_compressed(output / f'pairs_{seed}.npz', **pairs)
        np.savez_compressed(output / f'common_{seed}.npz', **common)
        np.savez_compressed(output / f'model_{seed}.npz', **weights)
        print(f'Saved base model for seed {seed}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('cic7.npz'))
    parser.add_argument('--out', type=Path, default=Path('base'))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        train(args.data, args.out)
