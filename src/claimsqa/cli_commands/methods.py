"""`list-methods`: registered methods and their settings with defaults."""

from __future__ import annotations

import argparse


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("list-methods", help="show registered methods and settings")
    p.set_defaults(func=cmd_list)


def cmd_list(args) -> int:
    from claimsqa.methods import get_method, list_methods

    for name in list_methods():
        cls = get_method(name)
        print(f"{name}  ({cls.__module__}.{cls.__name__}; needs_retrieval={cls.needs_retrieval})")
        for fname, f in cls.Settings.model_fields.items():
            print(f"    {fname}: {f.annotation} = {f.default!r}")
    return 0
