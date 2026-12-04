"""Minimal mmcv shim: only what DrugOOD's curation pipeline needs
(Config.fromfile with _base_ inheritance, print_log).  Avoids building
mmcv on Python 3.13.
"""
import copy
import os

__version__ = "1.4.0"


class ConfigDict(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v


def _wrap(d):
    """Recursively convert dicts to ConfigDict for attribute access."""
    if isinstance(d, dict):
        return ConfigDict({k: _wrap(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_wrap(v) for v in d]
    return d


def _recursive_merge(base, new):
    for k, v in new.items():
        if k in base and isinstance(base[k], dict) and isinstance(v, dict) \
                and not k.startswith("_"):
            _recursive_merge(base[k], v)
        else:
            base[k] = v


class Config:
    def __init__(self, d):
        self._d = _wrap(d)

    # dict protocol (data_saving does dict(self.cfg))
    def __getitem__(self, k):
        return self._d[k]

    def __iter__(self):
        return iter(self._d)

    def keys(self):
        return self._d.keys()

    def items(self):
        return self._d.items()

    def __getattr__(self, k):
        return getattr(self._d, k)

    def get(self, k, default=None):
        return self._d.get(k, default)

    @property
    def pretty_text(self):
        import pprint
        return pprint.pformat(dict(self._d), depth=4)

    def to_dict(self):
        return self._d

    @staticmethod
    def fromfile(path):
        d = {}
        cfg_dir = os.path.dirname(os.path.abspath(path))
        text = open(path).read()
        base_names = []
        scope = {}
        exec(compile(text, path, "exec"), scope)
        for name, val in scope.items():
            if name == "_base_":
                for b in (val if isinstance(val, list) else [val]):
                    base_names.append(os.path.join(cfg_dir, b))
            elif name.startswith("_"):
                continue
            else:
                d[name] = copy.deepcopy(val)
        for b in base_names:
            bd = Config.fromfile(b).to_dict()
            _recursive_merge(bd, d)
            d = bd
        return Config(d)


def print_log(msg, *args, **kwargs):
    print(msg, flush=True)
