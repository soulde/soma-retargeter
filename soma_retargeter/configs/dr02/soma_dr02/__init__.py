"""Project-loadable DR02 robot target package."""

from __future__ import annotations

import sysconfig
from pathlib import Path

_SOURCE_CONFIG_ROOT = Path(__file__).resolve().parent.parent
if (_SOURCE_CONFIG_ROOT / "soma_to_dr02_retargeter_config.json").is_file():
    _CONFIG_ROOT = _SOURCE_CONFIG_ROOT
    _ASSET_ROOT = _CONFIG_ROOT.parents[1] / "assets" / "robotics" / "dr02"
else:
    _DATA_ROOT = Path(sysconfig.get_path("data")) / "share" / "soma-dr02"
    _CONFIG_ROOT = _DATA_ROOT / "configs" / "dr02"
    _ASSET_ROOT = _DATA_ROOT / "assets" / "robotics" / "dr02"
_RETARGETER_CONFIGS = {
    source: f"../../../configs/dr02/{source}_to_dr02_retargeter_config.json"
    for source in ("soma", "smplx", "lafan1")
}


def register(register_target, TargetRobot) -> None:
    """Register DR02 and keep its existing configs and MJCF in the fork checkout."""
    register_target(
        TargetRobot(
            name="dr02",
            retargeter_config=_RETARGETER_CONFIGS["soma"],
            get_config_base=lambda: _ASSET_ROOT,
            get_mjcf_path=lambda: _CONFIG_ROOT / "mjcf" / "dr02_robot.xml",
            retargeter_configs=_RETARGETER_CONFIGS,
        )
    )


__all__ = ["register"]
