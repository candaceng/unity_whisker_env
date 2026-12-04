"""Validate paired archives; retain and quantify observational ambiguity."""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--partial', action='store_true', help='Audit only completed archives during generation')
    args = parser.parse_args()
    root = args.root
    with (root / 'trials.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    by_id = {int(row['trial_id']): row for row in rows}
    assert len(by_id) == len(rows)
    assert len({row['configuration_key'] for row in rows}) == len(rows)
    hashes = {kind: defaultdict(lambda: Counter()) for kind in ('image', 'tactile', 'pair')}
    seen = set()
    contact_rows = []
    for split in ('train', 'holdout'):
        for path in sorted((root / split).glob('batch_*.zip')):
            with zipfile.ZipFile(path) as archive:
                assert archive.testzip() is None
                fmt = json.loads(archive.read('dataset_format.json'))
                assert fmt['formatVersion'] == 2 and fmt['whiskerCount'] == 30
                assert len(set(fmt['whiskerNames'])) == 30
                names = archive.namelist()
                folders = {name.split('/')[0] for name in names if name.startswith('trial_')}
                assert len(folders) == fmt['trialsPerBatch']
                for folder in folders:
                    trial_id = int(folder.split('_')[1])
                    assert trial_id not in seen
                    seen.add(trial_id)
                    assert by_id[trial_id]['split'] == split
                    assert {n for n in names if n.startswith(folder + '/')} == {
                        folder + '/frame_right_0000.png', folder + '/whiskers.csv'}
                    image = Image.open(io.BytesIO(archive.read(folder + '/frame_right_0000.png')))
                    assert image.size == (64, 64)
                    gray = np.asarray(image.convert('L'))
                    raw = archive.read(folder + '/whiskers.csv')
                    tactile = np.loadtxt(io.BytesIO(raw), delimiter=',', dtype=np.float32)
                    assert tactile.shape == (1530, 2) and np.isfinite(tactile).all()
                    poses = tactile.reshape(51, 30, 2)
                    assert np.allclose(poses[:, :, 1], np.arange(-10, 41)[:, None])
                    assert ((tactile[:, 0] >= 0) & (tactile[:, 0] <= 1)).all()
                    contacts = int((tactile[:, 0] > 0).sum())
                    assert contacts > 0 and contacts == int(by_id[trial_id]['contact_rows'])
                    contact_rows.append(contacts)
                    image_hash = hashlib.sha256(gray.tobytes()).hexdigest()
                    tactile_hash = hashlib.sha256(tactile.tobytes()).hexdigest()
                    for kind, key in [('image', image_hash), ('tactile', tactile_hash), ('pair', image_hash + tactile_hash)]:
                        hashes[kind][key][split] += 1
    if args.partial:
        rows = [r for r in rows if int(r['trial_id']) in seen]
    else:
        assert seen == set(by_id)
        assert (root / 'dataset_complete.txt').exists()
    report = {'generation_complete': (root / 'dataset_complete.txt').exists(), 'trial_count': len(rows), 'split_counts': dict(Counter(r['split'] for r in rows)),
              'contact_rows': {'min': min(contact_rows), 'median': float(np.median(contact_rows)), 'max': max(contact_rows)},
              'ambiguity': {}}
    for kind, groups in hashes.items():
        report['ambiguity'][kind] = {
            'unique': len(groups),
            'duplicate_groups': sum(sum(c.values()) > 1 for c in groups.values()),
            'largest_group': max(sum(c.values()) for c in groups.values()),
            'cross_split_groups': sum(len(c) > 1 for c in groups.values()),
        }
    train = np.array([[float(r['pixel_x']), float(r['pixel_y'])] for r in rows if r['split'] == 'train'])
    hold = np.array([[float(r['pixel_x']), float(r['pixel_y'])] for r in rows if r['split'] == 'holdout'])
    report['nearest_train_distance_pixels'] = {}
    for n in (1000, 5000, 10000, 25000, 50000, 100000):
        if len(train) < n:
            continue
        if not args.partial:
            ids = [int(s) for s in (root / f'train_{n}.txt').read_text().splitlines()]
            assert ids == list(range(1, n + 1))
        if not len(hold):
            continue
        nearest = []
        for start in range(0, len(hold), 64):
            distances = ((hold[start:start + 64, None, :] - train[None, :n, :]) ** 2).sum(-1)
            nearest.extend(np.sqrt(distances.min(axis=1)))
        report['nearest_train_distance_pixels'][str(n)] = dict(zip(('min', 'median', 'p95', 'max'), map(float, np.percentile(nearest, [0, 50, 95, 100]))))
    (root / ('validation_partial.json' if args.partial else 'validation_report.json')).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
