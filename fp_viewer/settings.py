"""Small local preferences file, separate from all recording data."""
import json
import os
from dataclasses import asdict, fields, replace
from pathlib import Path

from .infusions import InfusionParameters
from .infusion_bleach import InfusionBleachComparisonParameters, InfusionBleachParameters
from .licks import LickParameters
from .processing import Parameters
from .rewards import RewardParameters
from .tones import ToneParameters

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_settings(path: Path | None = None) -> tuple[Parameters, Path]:
    path = path or PROJECT_ROOT / "settings.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(Parameters)}
        params = Parameters(**{k: v for k, v in value.get("parameters", {}).items() if k in known})
        # Validate preferences independently of a particular acquisition rate.
        validation_fs = max(20000., params.output_hz, 2 * (max(params.carrier_hz, params.green_carrier_hz) + params.lowpass_hz) + 1)
        params.validate(validation_fs)
        root = Path(value.get("data_root", str(PROJECT_ROOT / "MTH171")))
        return params, root
    except (OSError, ValueError, TypeError, AttributeError):
        return Parameters(), PROJECT_ROOT / "MTH171"


def load_view_settings(path: Path | None = None):
    path = path or PROJECT_ROOT / "settings.json"
    reward, selected = RewardParameters(), [1, 2]
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(RewardParameters)}
        saved = {k: v for k, v in value.get("reward_analysis", {}).items() if k in known}
        if saved.get("signal") in ("delta_f", "envelope"):
            saved["signal"] = "dff"
        candidate = RewardParameters(**saved)
        candidate.validate()
        reward = replace(candidate, source="auto") if candidate.source == "none" else candidate
        channels = value.get("visible_channels", selected)
        if isinstance(channels, list) and all(type(x) is int and 1 <= x <= 256 for x in channels):
            selected = list(dict.fromkeys(channels))
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return reward, selected


def load_lick_settings(path: Path | None = None) -> LickParameters:
    path = path or PROJECT_ROOT / "settings.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(LickParameters)}
        params = LickParameters(**{k: v for k, v in value.get("lick_analysis", {}).items() if k in known})
        params.validate()
        return params
    except (OSError, ValueError, TypeError, AttributeError):
        return LickParameters()


_LEGACY_INFUSION_MODELS = ("bleach", "exp1_offset", "exp1")


def load_infusion_settings(path: Path | None = None) -> InfusionParameters:
    path = path or PROJECT_ROOT / "settings.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(InfusionParameters)}
        saved = {k: v for k, v in value.get("infusion_analysis", {}).items() if k in known}
        if saved.get("baseline_mode") in _LEGACY_INFUSION_MODELS:
            saved["baseline_mode"] = "exp2_offset"
        params = InfusionParameters(**saved)
        params.validate()
        return params
    except (OSError, ValueError, TypeError, AttributeError):
        return InfusionParameters()


def load_infusion_bleach_settings(path: Path | None = None) -> InfusionBleachParameters:
    path = path or PROJECT_ROOT / "settings.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(InfusionBleachParameters)}
        saved = {k: v for k, v in value.get("infusion_bleach_analysis", {}).items() if k in known}
        if saved.get("model") in _LEGACY_INFUSION_MODELS:
            saved["model"] = "exp2_offset"
        params = InfusionBleachParameters(**saved)
        params.validate()
        return params
    except (OSError, ValueError, TypeError, AttributeError):
        return InfusionBleachParameters()


def load_infusion_bleach_comparison_settings(path: Path | None = None) -> InfusionBleachComparisonParameters:
    path = path or PROJECT_ROOT / "settings.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(InfusionBleachComparisonParameters)}
        saved = {k: v for k, v in value.get("infusion_bleach_comparison", {}).items() if k in known}
        if saved.get("model") in _LEGACY_INFUSION_MODELS:
            saved["model"] = "exp2_offset"
        params = InfusionBleachComparisonParameters(**saved)
        params.validate()
        return params
    except (OSError, ValueError, TypeError, AttributeError):
        return InfusionBleachComparisonParameters()


def load_tone_settings(path: Path | None = None) -> ToneParameters:
    path = path or PROJECT_ROOT / "settings.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(ToneParameters)}
        params = ToneParameters(**{k: v for k, v in value.get("tone_analysis", {}).items() if k in known})
        params.validate()
        return params
    except (OSError, ValueError, TypeError, AttributeError):
        return ToneParameters()


def load_overview_settings(path: Path | None = None):
    defaults = dict(red=True, green=True, syringe=True, piezo=True)
    try:
        value = json.loads((path or PROJECT_ROOT / "settings.json").read_text(encoding="utf-8"))
        saved = value.get("overview_channels", {})
        defaults.update({key: saved[key] for key in defaults if type(saved.get(key)) is bool})
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return defaults


def load_overview_native_settings(path: Path | None = None):
    try:
        value = json.loads((path or PROJECT_ROOT / "settings.json").read_text(encoding="utf-8"))
        selected = value.get("overview_native_channels", [])
        if isinstance(selected, list) and all(type(x) is int and 1 <= x <= 256 for x in selected):
            return list(dict.fromkeys(selected))
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return []


def save_settings(params: Parameters, root: Path, path: Path | None = None,
                  reward: RewardParameters | None = None, channels: list[int] | None = None,
                  lick: LickParameters | None = None, overview: dict | None = None,
                  overview_native: list[int] | None = None, infusion: InfusionParameters | None = None,
                  tone: ToneParameters | None = None,
                  infusion_bleach: InfusionBleachParameters | None = None,
                  infusion_bleach_comparison: InfusionBleachComparisonParameters | None = None) -> None:
    path = path or PROJECT_ROOT / "settings.json"
    temporary = path.with_suffix(".tmp")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            value = {}
    except (OSError, ValueError):
        value = {}
    value.update(parameters=asdict(params), data_root=str(root))
    if reward is not None and reward.source != "none":
        value["reward_analysis"] = asdict(reward)
    if channels is not None:
        value["visible_channels"] = channels
    if lick is not None:
        value["lick_analysis"] = asdict(lick)
    if overview is not None:
        value["overview_channels"] = overview
    if overview_native is not None:
        value["overview_native_channels"] = overview_native
    if infusion is not None:
        value["infusion_analysis"] = asdict(infusion)
    if tone is not None:
        value["tone_analysis"] = asdict(tone)
    if infusion_bleach is not None:
        value["infusion_bleach_analysis"] = asdict(infusion_bleach)
    if infusion_bleach_comparison is not None:
        value["infusion_bleach_comparison"] = asdict(infusion_bleach_comparison)
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)
