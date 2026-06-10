"""Lightweight local shim for `munch.Munch` to support incremental migration.
This file only exists to avoid adding external deps during the split; replace with the real
`munch` package when stabilizing the common package.
"""

class Munch(dict):
    def __getattr__(self, item):
        try:
            val = self[item]
        except KeyError:
            raise AttributeError(item)
        if isinstance(val, dict):
            return Munch(val)
        return val

    def __setattr__(self, key, value):
        self[key] = value

    def __repr__(self):
        return f"Munch({dict.__repr__(self)})"
