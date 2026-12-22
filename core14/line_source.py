"""Measured-line baseline from ScrollJoin b14ab90. See SCROLLJOIN-MIT.txt."""

import numpy as np

STEP=4

LENGTH=1024

OFFSETS=np.arange(0,LENGTH+1,STEP)

def arc(line):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]

def observed(field, lines, tip, tail):
    """Use the reference for the requested position and the direction sign only."""
    tree = field.trees[2]
    d, i = tree.query(tip)
    sizes = np.array(list(map(len, lines)))
    stops = np.cumsum(sizes)
    rows = np.searchsorted(stops, i, side='right')
    forward = ((tip-tail)*field.tangents[2][i]).sum(axis=1) >= 0
    j = i - 8*np.where(forward, 1, -1)
    valid = (d <= 6) & (j >= stops[rows]-sizes[rows]) & (j < stops[rows])
    p = tree.data[i]
    t = tree.data[np.where(valid, j, i)]
    valid &= np.linalg.norm(p-t, axis=1) > 0
    # Invalid pairs use finite padding to preserve section alignment and are excluded.
    return np.where(valid[:, None], t, tail), np.where(valid[:, None], p, tip), valid

def chord_length(path, s):
    """Estimate progress in blocks of eight edges without altering the polyline.

    Assign the block its end-to-end length, distributed over the original
    edges in proportion to their lengths. A zero chord with nonzero travel
    retains its original length so a closed loop cannot be silently skipped.
    """
    knots = np.r_[np.arange(0, len(path)-1, 8), len(path)-1]
    span = np.diff(s[knots])
    chord = np.linalg.norm(np.diff(path[knots], axis=0), axis=1)
    length = np.where(chord > 0, np.minimum(chord, span), span)
    return np.interp(s, s[knots], np.r_[0., np.cumsum(length)])

def follow(line, index, sign, calibrated=False):
    """Take one directed subarc, with no bridging, wrapping or extrapolation."""
    if sign not in (-1, 1) or not 0 <= index < len(line):
        raise ValueError('Invalid track position or direction')
    path = line[index::sign]
    s = arc(path)
    if s[-1] < LENGTH:
        return None
    if calibrated:
        s = chord_length(path, s)
        if s[-1] < LENGTH:
            return None
    keep = np.r_[True, np.diff(s) > 0]
    return np.column_stack([np.interp(OFFSETS, s[keep], x[keep]) for x in path.T])

def _raw(field, lines, tip, tail, t, p, valid, calibrated=False):
    # Query the reference position, not the snapped point. The latter may be
    # shared between tracks and change which row owns the initial chord.
    idx = field.trees[2].query(tip)[1]
    sign = np.where(((tip-tail)*field.tangents[2][idx]).sum(axis=1) >= 0, 1, -1)
    edges = np.cumsum([0]+list(map(len, lines)))
    row = np.searchsorted(edges[1:], idx, side='right')
    long = np.zeros(len(tip), bool)
    # Finite padding preserves the reference seed order. The mask excludes it.
    path = np.zeros((len(tip), len(OFFSETS), 2))
    for h in np.flatnonzero(valid):
        line = lines[row[h]]
        i = idx[h]-edges[row[h]]
        j = i-8*sign[h]
        if (not 0 <= j < len(line) or not np.array_equal(line[i], p[h])
                or not np.array_equal(line[j], t[h])):
            raise ValueError('Mismatched observed seed')
        result = follow(line, i, sign[h], calibrated)
        if result is not None:
            path[h] = result
            long[h] = True
    return path, long
