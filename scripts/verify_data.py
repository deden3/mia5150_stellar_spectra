"""Verify prepared MLP inputs against the recorded SHA-256 manifest."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1] / 'Data' / 'stellar_data'
manifest = json.loads((root / 'manifest.json').read_text())
required = ['X_mlp.npy', 'y_mlp.npy', 'mlp_splits.npz', 'mlp_scalers.npz', 'mlp_preparation.json']
for name in required + (['X.npy', 'y.npy'] if (root / 'X.npy').exists() else []):
    path = root / name
    if not path.is_file():
        raise SystemExit(f'Missing {path}. Copy the required data file; see README.md.')
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    expected = manifest[name]
    if path.stat().st_size != expected['bytes'] or digest.hexdigest() != expected['sha256']:
        raise SystemExit(f'Checksum mismatch: {path}')
    print(f'OK: {name}')
