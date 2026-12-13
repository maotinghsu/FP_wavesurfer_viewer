"""Small local preferences file, separate from all recording data."""
import json
import os
from dataclasses import asdict, fields, replace
from datetime import datetime
from pathlib import Path

from .gonogo import GoNoGoParameters
from .gonogo_multi import MultiGoNoGoParameters
from .infusions import InfusionParameters, SweepMultiInfusionParameters
from .infusion_bleach import InfusionBleachComparisonParameters, InfusionBleachParameters
from .infusion_multi import MultiInfusionParameters
from .licks import LickParameters
from .processing import Parameters
from .rewards import LickQCEdit, RewardParameters
from .tones import ToneParameters

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_settings(path: Path | None = None) -> tuple[Parameters, Path]:
    path = path or PROJECT_ROOT / "settings.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(Parameters)}
        params = Parameters(**{k: v for k, v in value.get("parameters", {}).items() if k in known})
        # Validate preferences independently of a particular acquisition rate.
        if params.processing_mode == "interleaved_ttl":
            validation_fs = max(20000., 2000.0 / max(params.ttl_avg_ms, 0.05))
        else:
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


def load_multi_infusion_settings(path: Path | None = None) -> SweepMultiInfusionParameters:
    path = path or PROJECT_ROOT / "settings.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(SweepMultiInfusionParameters)}
        saved = {k: v for k, v in value.get("multi_infusion_analysis", {}).items() if k in known}
        if saved.get("baseline_mode") in _LEGACY_INFUSION_MODELS:
            saved["baseline_mode"] = "exp2_offset"
        params = SweepMultiInfusionParameters(**saved)
        params.validate()
        return params
    except (OSError, ValueError, TypeError, AttributeError):
        return SweepMultiInfusionParameters()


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


def load_infusion_multi_settings(path: Path | None = None) -> MultiInfusionParameters:
    path = path or PROJECT_ROOT / "settings.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(MultiInfusionParameters)}
        saved = {k: v for k, v in value.get("infusion_multi", {}).items() if k in known}
        if saved.get("model") in _LEGACY_INFUSION_MODELS:
            saved["model"] = "exp2_offset"
        params = MultiInfusionParameters(**saved)
        params.validate()
        return params
    except (OSError, ValueError, TypeError, AttributeError):
        return MultiInfusionParameters()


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


def load_gonogo_settings(path: Path | None = None) -> GoNoGoParameters:
    path = path or PROJECT_ROOT / "settings.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(GoNoGoParameters)}
        params = GoNoGoParameters(**{k: v for k, v in value.get("gonogo_analysis", {}).items() if k in known})
        params.validate()
        return params
    except (OSError, ValueError, TypeError, AttributeError):
        return GoNoGoParameters()


def load_gonogo_multi_settings(path: Path | None = None) -> MultiGoNoGoParameters:
    path = path or PROJECT_ROOT / "settings.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(MultiGoNoGoParameters)}
        params = MultiGoNoGoParameters(**{k: v for k, v in value.get("gonogo_multi", {}).items() if k in known})
        params.validate()
        return params
    except (OSError, ValueError, TypeError, AttributeError):
        return MultiGoNoGoParameters()


def load_overview_settings(path: Path | None = None):
    defaults = dict(red=True, green=True, dark=False, syringe=True, piezo=True)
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
                  infusion_bleach_comparison: InfusionBleachComparisonParameters | None = None,
                  infusion_multi: MultiInfusionParameters | None = None,
                  gonogo: GoNoGoParameters | None = None,
                  gonogo_multi: MultiGoNoGoParameters | None = None,
                  multi_infusion: SweepMultiInfusionParameters | None = None) -> None:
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
    if infusion_multi is not None:
        value["infusion_multi"] = asdict(infusion_multi)
    if gonogo is not None:
        value["gonogo_analysis"] = asdict(gonogo)
    if gonogo_multi is not None:
        value["gonogo_multi"] = asdict(gonogo_multi)
    if multi_infusion is not None:
        value["multi_infusion_analysis"] = asdict(multi_infusion)
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def lick_qc_store_path(settings_path: Path | None = None) -> Path:
    if settings_path is None:
        return PROJECT_ROOT / "lick_qc_notes.json"
    settings_path = Path(settings_path)
    return settings_path.with_name(f"{settings_path.stem}_lick_qc.json")


def recording_qc_key(h5_path: Path, sweep_name: str) -> str:
    return f"{Path(h5_path).resolve().as_posix()}::{sweep_name}"


def _read_qc_store(store: Path) -> dict:
    try:
        data = json.loads(store.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (OSError, ValueError):
        pass
    return {}


def load_lick_qc_notes(h5_path: Path, sweep_name: str, settings_path: Path | None = None) -> dict[str, LickQCEdit]:
    store = lick_qc_store_path(settings_path)
    data = _read_qc_store(store)
    recordings = data.get("recordings", {})
    if not isinstance(recordings, dict):
        return {}
    entry = recordings.get(recording_qc_key(h5_path, sweep_name), {})
    if not isinstance(entry, dict):
        return {}
    events = entry.get("events", {})
    if not isinstance(events, dict):
        return {}
    loaded: dict[str, LickQCEdit] = {}
    for key, raw in events.items():
        if not isinstance(key, str) or not isinstance(raw, dict):
            continue
        edit = LickQCEdit(
            bool(raw.get("exclude_lick", False)),
            bool(raw.get("exclude_reward", False)),
            str(raw.get("note", "")),
        ).normalized()
        if not edit.is_empty():
            loaded[key] = edit
    return loaded


def save_lick_qc_notes(h5_path: Path, sweep_name: str, annotations: dict[str, LickQCEdit],
                       settings_path: Path | None = None) -> None:
    store = lick_qc_store_path(settings_path)
    data = _read_qc_store(store)
    recordings = data.get("recordings")
    if not isinstance(recordings, dict):
        recordings = {}
    cleaned = {}
    for key, edit in annotations.items():
        norm = edit.normalized()
        if not norm.is_empty():
            cleaned[key] = asdict(norm)
    rec_key = recording_qc_key(h5_path, sweep_name)
    if cleaned:
        recordings[rec_key] = {
            "h5": str(Path(h5_path).resolve()),
            "sweep": sweep_name,
            "updated_at": datetime.now().astimezone().isoformat(),
            "events": cleaned,
        }
    else:
        recordings.pop(rec_key, None)
    data = {"version": 1, "recordings": recordings}
    store.parent.mkdir(parents=True, exist_ok=True)
    temporary = store.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temporary, store)
