"""Third-party plugin auto-discovery via ``importlib.metadata.entry_points``."""

from __future__ import annotations

import importlib.metadata
import logging
import os
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

ENTRY_POINT_GROUPS: dict[str, str] = {
    "model_families": "orbit_x2v.model_families",
    "lora_mappers": "orbit_x2v.lora_mappers",
    "hardware_probes": "orbit_x2v.hardware_probes",
    "policy_strategies": "orbit_x2v.policy_strategies",
    "backends": "orbit_x2v.backends",
}

_DISCOVERY_LOCK = threading.RLock()
_DISCOVERY_DONE = False
_DISCOVERING = False
_DISCOVERY_THREAD_ID: int | None = None
_LAST_REPORT: "PluginDiscoveryReport | None" = None


@dataclass
class PluginDiscoveryReport:
    """Summary of external entry-point plugins discovered and any isolated load errors."""

    loaded: list[tuple[str, str]] = field(default_factory=list)
    errors: list[tuple[str, str, str]] = field(default_factory=list)
    disabled: bool = False


def _entry_points_disabled() -> bool:
    raw = os.environ.get("ORBIT_X2V_DISABLE_ENTRY_POINTS", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _iter_group_entry_points(eps: Any, group_name: str) -> Iterable[Any]:
    select = getattr(eps, "select", None)
    if callable(select):
        return select(group=group_name)
    if isinstance(eps, dict):
        return eps.get(group_name, ())
    return ()


def _is_plugin_instance(obj: Any) -> bool:
    from .hardware_probe import AcceleratorProbePlugin
    from .model_registry import LoRAMapperPlugin, ModelFamilyPlugin
    from .recommender import PolicyStrategyPlugin
    from ..backends.runtime import DeviceRuntime, HostMemoryManager

    return isinstance(
        obj,
        (
            ModelFamilyPlugin,
            LoRAMapperPlugin,
            AcceleratorProbePlugin,
            PolicyStrategyPlugin,
            DeviceRuntime,
            HostMemoryManager,
        ),
    )


def _materialize_plugin_items(loaded_obj: Any) -> list[Any]:
    if _is_plugin_instance(loaded_obj):
        obj = loaded_obj
    else:
        obj = loaded_obj() if isinstance(loaded_obj, type) or callable(loaded_obj) else loaded_obj
    if obj is None:
        return []
    if isinstance(obj, (list, tuple)):
        out: list[Any] = []
        for item in obj:
            if _is_plugin_instance(item):
                out.append(item)
            else:
                out.append(item() if isinstance(item, type) or callable(item) else item)
        return out
    return [obj]


def _register_discovered_item(group_key: str, item: Any) -> None:
    if group_key == "model_families":
        from .model_registry import ModelFamilyPlugin, register_model_family

        if not isinstance(item, ModelFamilyPlugin):
            raise TypeError(f"Expected ModelFamilyPlugin, got {type(item).__name__}")
        register_model_family(item)
    elif group_key == "lora_mappers":
        from .model_registry import LoRAMapperPlugin, register_lora_mapper

        if not isinstance(item, LoRAMapperPlugin):
            raise TypeError(f"Expected LoRAMapperPlugin, got {type(item).__name__}")
        register_lora_mapper(item)
    elif group_key == "hardware_probes":
        from .hardware_probe import AcceleratorProbePlugin, register_accelerator_probe

        if not isinstance(item, AcceleratorProbePlugin):
            raise TypeError(f"Expected AcceleratorProbePlugin, got {type(item).__name__}")
        register_accelerator_probe(item)
    elif group_key == "policy_strategies":
        from .recommender import PolicyStrategyPlugin, register_policy_strategy

        if not isinstance(item, PolicyStrategyPlugin):
            raise TypeError(f"Expected PolicyStrategyPlugin, got {type(item).__name__}")
        register_policy_strategy(item)
    elif group_key == "backends":
        from ..backends.runtime import (
            DeviceRuntime,
            HostMemoryManager,
            register_device_runtime,
            register_host_memory_manager,
        )

        if isinstance(item, DeviceRuntime):
            register_device_runtime(item)
        elif isinstance(item, HostMemoryManager):
            register_host_memory_manager(item)
        else:
            raise TypeError(f"Expected DeviceRuntime or HostMemoryManager, got {type(item).__name__}")
    else:
        raise ValueError(f"Unknown plugin discovery group: {group_key!r}")


def discover_external_plugins(
    *,
    force: bool = False,
    groups: Sequence[str] | None = None,
) -> PluginDiscoveryReport:
    """Discover and register external OrbitX2V plugins from Python package entry points."""
    global _DISCOVERY_DONE, _DISCOVERING, _DISCOVERY_THREAD_ID, _LAST_REPORT

    if _entry_points_disabled():
        return PluginDiscoveryReport(disabled=True)

    with _DISCOVERY_LOCK:
        cur_tid = threading.get_ident()
        if _DISCOVERING and _DISCOVERY_THREAD_ID == cur_tid:
            return _LAST_REPORT or PluginDiscoveryReport()
        if _DISCOVERY_DONE and not force and groups is None and _LAST_REPORT is not None:
            return _LAST_REPORT

        _DISCOVERING = True
        _DISCOVERY_THREAD_ID = cur_tid
        try:
            selected_keys = list(ENTRY_POINT_GROUPS.keys()) if groups is None else [
                g for g in groups if g in ENTRY_POINT_GROUPS
            ]
            report = PluginDiscoveryReport(disabled=False)
            eps = importlib.metadata.entry_points()
            for gkey in selected_keys:
                group_name = ENTRY_POINT_GROUPS[gkey]
                for ep in _iter_group_entry_points(eps, group_name):
                    ep_name = getattr(ep, "name", repr(ep))
                    try:
                        raw_obj = ep.load()
                        for item in _materialize_plugin_items(raw_obj):
                            _register_discovered_item(gkey, item)
                        report.loaded.append((group_name, str(ep_name)))
                    except Exception as exc:
                        err_msg = f"{type(exc).__name__}: {exc}"
                        report.errors.append((group_name, str(ep_name), err_msg))
                        logging.warning(
                            "OrbitX2V failed loading external plugin entry_point %s[%s]: %s",
                            group_name,
                            ep_name,
                            err_msg,
                        )
            if groups is None:
                _DISCOVERY_DONE = True
                _LAST_REPORT = report
            return report
        finally:
            _DISCOVERING = False
            _DISCOVERY_THREAD_ID = None


def ensure_plugins_discovered() -> None:
    """Lazily run entry-point plugin discovery once unless disabled by environment."""
    if _DISCOVERY_DONE or _entry_points_disabled():
        return
    if _DISCOVERING and _DISCOVERY_THREAD_ID == threading.get_ident():
        return
    discover_external_plugins()
