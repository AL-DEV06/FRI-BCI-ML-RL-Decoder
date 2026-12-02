"""Reproducible continuous surrogates from labeled development EEG snippets."""

import numpy as np


def continuous_surrogate(pool, labels, subjects, fs, seconds=600, seed=97, hold_seconds=1.5):
    """Keep subject/class templates and residual spectra; schedule demo states.

    Input snippets contain only the original cue-to-cue+3s task interval.
    Conditions schedule the simulation; no signal classifier runs here.
    """
    pool = np.asarray(pool)
    labels, subjects = np.asarray(labels), np.asarray(subjects)
    if (pool.ndim != 3 or min(pool.shape) < 1 or not np.isfinite(pool).all()
            or labels.shape != (len(pool),) or subjects.shape != labels.shape
            or set(labels) != {0, 1, 2}
            or not np.isfinite(fs) or fs <= 80
            or not np.isfinite(seconds) or not 15 <= seconds <= 3600):
        raise ValueError("Use finite EEG snippets, matching labels/subjects and 15-3600 seconds.")
    if not np.isfinite(hold_seconds) or not 0 < hold_seconds < 6 or round(hold_seconds * fs) < 1:
        raise ValueError("Choose a positive HOLD duration below 6 seconds and at least one sample.")
    # Remove per-snippet electrode offsets so switching trials/people does not
    # turn their arbitrary DC baselines into an artificial movement feature.
    pool = pool.astype(float) - pool.mean(axis=-1, keepdims=True)
    groups = {}
    for subject in np.unique(subjects):
        for condition in range(3):
            indices = np.flatnonzero((subjects == subject) & (labels == condition))
            if not len(indices):
                raise ValueError("Every subject needs REST, OPEN and CLOSE snippets.")
            groups[int(subject), condition] = (indices, pool[indices].mean(axis=0))
    rng = np.random.default_rng(seed)
    total, fade = round(seconds * fs), round(.25 * fs)
    signal = np.empty((pool.shape[1], total), dtype=np.float32)
    events, segments = [], []
    start, previous = 0, -1
    while start < total:
        condition = int(rng.choice([c for c in range(3) if c != previous]))
        subject = int(rng.choice(np.unique(subjects)))
        stop = min(total, start + round(rng.uniform(6, 12) * fs))
        indices, template = groups[subject, condition]
        segment = {"start_seconds": start / fs, "stop_seconds": stop / fs,
                   "source_condition": condition, "source_subject": subject, "tiles": []}
        events.append({"seconds": start / fs, "command": 0})
        if start + round(hold_seconds * fs) < stop:
            events.append({"seconds": (start + round(hold_seconds * fs)) / fs, "command": condition})
        cursor = start
        while cursor < stop:
            index = int(rng.choice(indices))
            residual = pool[index] - template
            fft = np.fft.rfft(residual, axis=-1)
            phase = rng.uniform(-np.pi, np.pi, fft.shape[-1])
            phase[0] = 0
            if pool.shape[-1] % 2 == 0:
                phase[-1] = 0
            randomized = np.fft.irfft(fft * np.exp(1j * phase), n=pool.shape[-1], axis=-1)
            gain = float(rng.uniform(.8, 1.2))
            tile = gain * (template + randomized) + rng.normal(size=template.shape) * (.05 * residual.std(axis=-1, keepdims=True))
            length = min(tile.shape[-1], stop - cursor)
            tile = tile[:, :length].copy()
            if cursor:
                n = min(fade, length)
                weight = .5 - .5 * np.cos(np.linspace(0, np.pi, n))
                tile[:, :n] = signal[:, cursor - 1, None] * (1 - weight) + tile[:, :n] * weight
            signal[:, cursor:cursor + length] = tile
            segment["tiles"].append({"source_index": index, "gain": gain,
                                      "start_sample": cursor, "samples": length})
            cursor += length
        segments.append(segment)
        start, previous = stop, condition
    # A smooth wrap removes the amplitude jump when the saved stream repeats.
    weight = .5 - .5 * np.cos(np.linspace(0, np.pi, fade))
    signal[:, -fade:] = signal[:, -fade:] * (1 - weight) + signal[:, :1] * weight
    return signal[None], events, segments
