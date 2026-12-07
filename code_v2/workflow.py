"""Bounded command editing, contact placement and strict replay comparison."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[3]
HUMANO = ROOT / 'HUMANO'
SOURCE = ROOT/'experiments/2026-12/02/20261202_1107_humano_basic18'


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    pending = path.with_suffix(path.suffix + '.tmp')
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    pending.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def edit(source, direction, start, full, end, gain):
    if not 0 < start < full < end <= len(source):
        raise ValueError('Expected a preserved prefix and an in-range edit window')
    frame = np.arange(start, end)
    rise = (frame - start + 1) / (full - start)
    release = (end - frame) / max(1, min(12, end - full))
    alpha = np.clip(np.minimum(rise, release), 0, 1)
    alpha = alpha**3 * (10 - 15 * alpha + 6 * alpha**2)
    edited = source.copy()
    edited[start:end] += alpha[:, None] * gain * direction
    if not np.isfinite(edited).all() or np.array_equal(edited, source):
        raise ValueError('Edit produced no finite new command')
    return edited


def offsets(samples, limit=.12):
    """Project fixed-height XY from phase-matched contact displacements."""
    center = np.round(np.median(samples, axis=0), 2)
    candidates = [(center + np.asarray(shift), rank)
                  for rank, shift in enumerate([(0, 0), (.01, 0), (-.01, 0), (0, .01), (0, -.01),
                                                (.01, .01), (-.01, .01), (.01, -.01), (-.01, -.01)])]
    def residual(xy):
        return float(np.mean(np.linalg.norm(samples - xy, axis=1)))
    neighbors = sorted(candidates[1:], key=lambda row: (residual(row[0]), row[1]))
    result = []
    for candidate, _ in [candidates[0], *neighbors]:
        candidate = np.round(candidate, 2)
        if np.any(candidate) and np.max(np.abs(candidate)) <= limit:
            result.append(candidate.tolist())
    return result[:3]


def compare(first, second):
    details = {}
    for key in sorted(set(first) | set(second)):
        if key not in first or key not in second:
            details[key] = {'exact': False, 'reason': 'missing field'}
            continue
        a, b = first[key], second[key]
        same_layout = a.shape == b.shape and a.dtype == b.dtype
        exact = same_layout and a.tobytes() == b.tobytes()
        error = None
        if same_layout and np.issubdtype(a.dtype, np.floating) and a.size:
            error = float(np.max(np.abs(a - b)))
        details[key] = {'exact': exact, 'max_abs_error': error}
    return {'exact': bool(details) and all(x['exact'] for x in details.values()), 'fields': details}
