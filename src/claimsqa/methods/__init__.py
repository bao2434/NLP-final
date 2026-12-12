"""Method registry with automatic discovery (research R13).

Every module in this package is imported on package import, so a new method file registers itself
with `@register_method` and needs no edits elsewhere. Extra modules come from `--plugins` or the
config's `plugins:` list (module path or path to a `.py` file).
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import pkgutil
import sys
from pathlib import Path

from claimsqa.methods.base import (  # noqa: F401
    Method,
    MethodSettings,
    WorkUnitView,
    get_method,
    list_methods,
    register_method,
)

log = logging.getLogger(__name__)
_SKIP = {"base", "toolkit"}
_loaded_plugins: set[str] = set()


def _discover() -> None:
    for mod in pkgutil.walk_packages(__path__, prefix=f"{__name__}."):
        short = mod.name.rsplit(".", 1)[-1]
        if short in _SKIP or short.startswith("_"):
            continue
        importlib.import_module(mod.name)


class PluginError(ImportError):
    pass


def load_plugins(modules: list[str] | None) -> None:
    for spec in modules or []:
        spec = spec.strip()
        if not spec or spec in _loaded_plugins:
            continue
        try:
            if spec.endswith(".py") or Path(spec).exists():
                path = Path(spec).resolve()
                name = f"claimsqa_plugin_{path.stem}"
                mspec = importlib.util.spec_from_file_location(name, path)
                if mspec is None or mspec.loader is None:
                    raise PluginError(f"cannot load plugin file {spec}")
                module = importlib.util.module_from_spec(mspec)
                sys.modules[name] = module
                mspec.loader.exec_module(module)
            else:
                importlib.import_module(spec)
        except PluginError:
            raise
        except Exception as e:
            raise PluginError(f"failed to load plugin {spec!r}: {e}") from e
        _loaded_plugins.add(spec)
        log.info("loaded plugin %s", spec)


_discover()
