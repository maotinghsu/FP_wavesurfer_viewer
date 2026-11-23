from dataclasses import replace
import json

import numpy as np

from fp_viewer.data import inspect_h5
from fp_viewer.export import export_result
from fp_viewer.infusions import InfusionParameters
from fp_viewer.pipeline import Pipeline
from fp_viewer.processing import Parameters
from fp_viewer.settings import load_infusion_settings, load_settings, save_settings


def test_cache_export_and_preferences(example, tmp_path):
    h5, folder, _, _ = example
    params = Parameters()
    pipeline = Pipeline()
    recording = inspect_h5(h5)
    preview = pipeline.run(recording, "sweep_0001", folder, params)
    raw = preview.raw
    envelope = preview.processed.envelope
    changed = replace(params, vm_channel=2)
    preview2 = pipeline.run(recording, "sweep_0001", folder, changed)
    assert preview2.raw is raw
    assert preview2.processed.envelope is envelope
    assert preview2.processed is preview.processed
    destination = export_result(tmp_path / "exports", raw, preview2.session, preview2.processed, changed, preview2.alignment)
    assert (destination / "preview.png").stat().st_size > 1000
    assert not (destination / "INCOMPLETE.txt").exists()
    metadata = json.loads((destination / "metadata.json").read_text())
    assert metadata["parameters"]["vm_channel"] == 2
    assert "Ordinary least squares" in metadata["event_baseline_method"]
    assert metadata["syringe_intervals_s"] == [[4, 4.5]]
    exported = np.genfromtxt(destination / "processed.csv", delimiter=",", names=True)
    assert len(exported) == 800
    assert exported.dtype.names == ("time_s", "envelope", "syringe_high", "piezo_v", "filter_edge")
    assert np.allclose(exported["envelope"], envelope)
    assert exported["syringe_high"].sum() == 50
    assert exported["filter_edge"].sum() > 0
    assert np.all(exported["filter_edge"][(exported["time_s"] > 1) & (exported["time_s"] < 7)] == 0)
    preferences = tmp_path / "settings.json"
    infusion = InfusionParameters(30, 180, "green")
    save_settings(changed, tmp_path, preferences, infusion=infusion)
    assert load_settings(preferences) == (changed, tmp_path)
    assert load_infusion_settings(preferences) == infusion
    preferences.write_text("broken json")
    assert load_settings(preferences)[0] == Parameters()
