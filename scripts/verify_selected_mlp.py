"""Verify the committed single-model checkpoint and reproduce its test metrics."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Proposal_Code'))
import mlp


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def main():
    provenance = json.loads((mlp.SELECTED_RUN / 'selected_model.json').read_text())
    for name, expected in provenance['data_sha256'].items():
        if digest(mlp.DATA / name) != expected:
            raise ValueError(f'Dataset checksum mismatch: {name}; run git lfs pull')
    if digest(mlp.SELECTED_CHECKPOINT) != provenance['checkpoint_sha256']:
        raise ValueError('Selected checkpoint checksum mismatch')
    config = json.loads((mlp.SELECTED_RUN / 'best_config.json').read_text())
    current = mlp.build_config()
    for key, value in config.items():
        if key != 'torch_version' and current.get(key) != value:
            raise ValueError(f'Training defaults differ from the selected run: {key}')
    checkpoint = torch.load(mlp.SELECTED_CHECKPOINT, map_location='cpu', weights_only=True)
    if checkpoint['epoch'] != provenance['best_epoch'] or checkpoint['config'] != config:
        raise ValueError('Checkpoint provenance/configuration mismatch')
    with np.load(mlp.DATA / 'mlp_splits.npz') as prepared, np.load(mlp.SELECTED_RUN / 'split_ids.npz') as saved:
        for split in ['train', 'validation', 'test']:
            np.testing.assert_array_equal(prepared[split], saved[split])
    with (mlp.SELECTED_RUN / 'test_metrics.csv').open() as handle:
        recorded = {row['target']: row for row in csv.DictReader(handle) if row['method'] == 'MLP'}
    output = Path(tempfile.mkdtemp(prefix='selected-mlp-verification-'))
    rows = mlp.test_checkpoint(mlp.SELECTED_CHECKPOINT, output, 'cpu')
    for row in rows:
        for metric in ['MAE', 'RMSE', 'R2', 'bias']:
            np.testing.assert_allclose(row[metric], float(recorded[row['target']][metric]),
                                       rtol=1e-5, atol=1e-6,
                                       err_msg=f'{row["target"]} {metric}')
    print('PASS: selected configuration, data, checkpoint, splits, and test metrics verified.')
    print('Verification artifacts:', output)


if __name__ == '__main__':
    main()
