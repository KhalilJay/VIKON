"""Load the selected TCD/SEASON batch method after GPU isolation and preflight."""
from importlib import import_module

MODULES = {'TCD': 'cd.tcd.method', 'SEASON': 'cd.season.method'}


def get_method(method):
    if method not in MODULES:
        raise ValueError('Tensor batch execution requires TCD or SEASON')
    return import_module(MODULES[method])
