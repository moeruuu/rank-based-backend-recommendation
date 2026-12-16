"""Benchmark dataset builder: synthetic devices, a wider circuit catalog, and labels.

Modules
-------
devices
    Perturbed copies of the four real fake backends, so one circuit can be ranked
    against twenty candidates instead of four.
circuits
    The circuit catalog (GHZ / QFT / random) reused by the dataset builder.
dataset
    Runs every compatible circuit/device pair through Aer and writes the labels.
"""
