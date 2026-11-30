"""Compute the source flat-task neural readouts from native iteration traces."""

import numpy as np

SAMPLE_HZ = 64
FREQUENCIES = np.arange(4, 33)


def flat_firing_blocks(frames):
    """Return context activity using each observation's final policy weights."""
    for row in frames:
        conditional = np.asarray(row["state_iterations"]["context"])
        stored = np.einsum("p,ipts->its", row["policy_posterior"], conditional[1:])
        yield stored.reshape(len(stored), -1)


def flat_neural_readouts(frames):
    """Return context rates, within-epoch gradients and spectral magnitudes."""
    rates = list(flat_firing_blocks(frames))
    field = np.concatenate([np.gradient(channels, axis=0) for channels in rates])
    time = np.arange(len(field)) / SAMPLE_HZ
    window_size = SAMPLE_HZ // 4
    window = np.hanning(window_size + 2)[1:-1]
    window /= window.sum()
    start = window_size // 2
    spectrum = []
    for frequency in FREQUENCIES:
        carrier = np.exp(-2j * np.pi * frequency * time)
        smoothed = [
            np.convolve(carrier * channel, window)[start : start + len(field)]
            for channel in field.T
        ]
        spectrum.append(np.sum(np.abs(smoothed), axis=0))
    return np.concatenate(rates), field, np.asarray(spectrum)
