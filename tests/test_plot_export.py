"""Tests for pyqtgraph figure export across all tabs and output formats."""
from __future__ import annotations

import csv
import xml.etree.ElementTree as ET

import h5py
import numpy as np
from PySide6 import QtCore, QtGui, QtSvg, QtWidgets
import pyqtgraph as pg
from pyqtgraph.exporters import (
    CSVExporter,
    HDF5Exporter,
    ImageExporter,
    MatplotlibExporter,
    SVGExporter,
)
import pytest

from fp_viewer.gui import MainWindow
from fp_viewer.plot_export import install_plot_export_fixes, transform_svg_path_d


def test_transform_svg_path_d_handles_closed_paths_and_all_commands():
    # Scale by (2, 3) and translate by (10, -5)
    tr = np.array([[2.0, 0.0, 10.0], [0.0, 3.0, -5.0]])

    # Exact Qt 6 ViewBox rectangle path with trailing Z
    rect_d = "M0,0 L100,0 L100,50 L0,50 L0,0 Z"
    assert transform_svg_path_d(rect_d, tr) == "M10,-5 L210,-5 L210,145 L10,145 L10,-5 Z"

    # Cubic bezier (ScatterPlotItem circle) + Z
    cubic_d = "M1,0 C1,0.5 0.5,1 0,1 Z"
    assert transform_svg_path_d(cubic_d, tr) == "M12,-5 C12,-3.5 11,-2 10,-2 Z"

    # Relative commands + H/V
    rel_d = "m5,2 h10 v4 l-5,-2 z"
    # (5,2)->(20,1), (15,2)->(40,1), (15,6)->(40,13), (10,4)->(30,7)
    assert transform_svg_path_d(rel_d, tr) == "M20,1 L40,1 L40,13 L30,7 Z"

    # Leading L (after skipped NaN) promoted to M
    assert transform_svg_path_d("L5,10 L6,12", tr) == "M20,25 L22,31"
    assert transform_svg_path_d("", tr) == ""


def _populate_all_tabs(win: MainWindow):
    t = np.linspace(0.0, 100.0, 400)
    win.curves["envelope"].setData(t, np.sin(t * 0.2) + 0.5)
    win.curves["syringe"].setData(t, (t > 20.0).astype(float))
    win.curves["piezo"].setData(t, np.cos(t * 0.3) * 0.1)
    win.plots["envelope"].setXRange(0.0, 100.0, padding=0)

    rt = np.linspace(-5.0, 10.0, 120)
    win.reward_panel.mean_curve.setData(rt, np.sin(rt))
    win.reward_panel.lower.setData(rt, np.sin(rt) - 0.2)
    win.reward_panel.upper.setData(rt, np.sin(rt) + 0.2)
    win.reward_panel.bars.setOpts(x=np.linspace(0.5, 9.5, 10), height=np.arange(1, 11), width=0.8)

    ch_plot = win.channel_panel.graphics.addPlot(row=0, col=0)
    ch_plot.setLabel("left", "Vm", units="mV")
    ch_plot.setLabel("bottom", "WaveSurfer time", units="s")
    ch_plot.plot(t, np.sin(t) * 5.0, pen="#2876b7", name="Vm")
    ch_plot.addItem(pg.InfiniteLine(25.0, angle=90, pen="#cc5050"), ignoreBounds=True)

    for key in win.lick_panel.curves:
        m, lo, hi = win.lick_panel.curves[key]
        m.setData(rt, np.cos(rt))
        lo.setData(rt, np.cos(rt) - 0.1)
        hi.setData(rt, np.cos(rt) + 0.1)

    for sid in win.tone_panel.curves:
        m, lo, hi = win.tone_panel.curves[sid]
        m.setData(rt, np.sin(rt))
        lo.setData(rt, np.sin(rt) - 0.1)
        hi.setData(rt, np.sin(rt) + 0.1)

    win.qc_panel.piezo_curve.setData(rt, np.sin(rt) * 0.1)
    win.qc_panel.hit.setData([0.0], [0.08])
    win.qc_panel.fp_curves["red"].setData(rt, np.cos(rt))

    win.bleach_panel.envelope_curve.setData(t, 0.5 * np.exp(-t / 50.0) + 0.3)
    win.bleach_panel.f0_curve.setData(t, 0.5 * np.exp(-t / 50.0) + 0.3)
    win.bleach_panel.corrected_raw_curve.setData(t, np.sin(t * 0.1) * 5.0)
    win.bleach_panel.corrected_smooth_curve.setData(t, np.sin(t * 0.1) * 3.0)
    win.bleach_panel.corrected_plot.legend.clear()
    win.bleach_panel.corrected_plot.legend.addItem(win.bleach_panel.corrected_raw_curve, "Full-rate ΔF/F₀ (%)")
    win.bleach_panel.corrected_plot.legend.addItem(win.bleach_panel.corrected_smooth_curve, "Smoothed (10 s)")
    for r in win.bleach_panel.baseline_regions:
        r.setRegion((0.0, 20.0))
        r.show()

    mp = win.infusion_multi_panel
    c_drug = mp.within_main_plot.plot(rt, np.sin(rt) * 4.0, pen=pg.mkPen("#ad4057", width=1.6), name="Cocaine")
    mp._within_drug_curves.append(c_drug)
    mp.within_qc_env.setData(t, 0.5 * np.exp(-t / 50.0) + 0.3)
    mp.within_qc_f0.setData(t, 0.5 * np.exp(-t / 50.0) + 0.3)
    mp.within_baseline_region.setRegion((-10.0, 0.0))
    mp.within_baseline_region.show()

    lo = mp.across_main_plot.plot(rt, np.sin(rt) - 0.2, pen=pg.mkPen((0, 0, 0, 0)))
    hi = mp.across_main_plot.plot(rt, np.sin(rt) + 0.2, pen=pg.mkPen((0, 0, 0, 0)))
    band = pg.FillBetweenItem(lo, hi, brush=pg.mkBrush(173, 64, 87, 45))
    mp.across_main_plot.addItem(band)
    mean_c = mp.across_main_plot.plot(rt, np.sin(rt), pen=pg.mkPen("#ad4057", width=2.0), name="Cocaine (n=2)")
    mp._across_items.extend([lo, hi, band, mean_c])
    mp.across_qc_env.setData(t, 0.5 * np.exp(-t / 50.0) + 0.3)
    mp.across_qc_f0.setData(t, 0.5 * np.exp(-t / 50.0) + 0.3)
    mp.across_baseline_region.setRegion((-10.0, 0.0))
    mp.across_baseline_region.show()
    bx = np.linspace(0.7, 1.0, 40)
    mp.ctrl_scatter_item.setData(x=bx, y=0.8 * bx + 0.2)
    mp.ctrl_prop_line.setData(np.array([0.7, 1.0]), 1.0 * np.array([0.7, 1.0]))
    mp.ctrl_aff_line.setData(np.array([0.7, 1.0]), 0.8 * np.array([0.7, 1.0]) + 0.2)
    mp.ctrl_proj_env.setData(t, 0.5 * np.exp(-t / 50.0) + 0.3)
    mp.ctrl_proj_prop.setData(t, 0.5 * np.exp(-t / 50.0) + 0.3)
    mp.ctrl_proj_aff.setData(t, 0.45 * np.exp(-t / 50.0) + 0.35)
    mp.ctrl_baseline_region.setRegion((-10.0, 0.0))
    mp.ctrl_baseline_region.show()

    gn_plot = win.gonogo_panel.plots["overlay"]
    gn_plot.addLegend(offset=(8, 4))
    gn_plot.plot(rt, np.sin(rt) * 2.0, pen=pg.mkPen("#2e8b57", width=2.0), name="Hit (n=5)")

    mi = win.multi_infusion_panel
    mi.mean_curve.setData(rt, np.sin(rt) * 3.0)
    mi.lower.setData(rt, np.sin(rt) * 3.0 - 0.4)
    mi.upper.setData(rt, np.sin(rt) * 3.0 + 0.4)
    mi.mean_plot.legend.clear()
    mi.mean_plot.legend.addItem(mi.mean_curve, "Mean ± SEM")
    mi.mean_baseline_region.setRegion((-5.0, 0.0))
    mi.mean_baseline_region.show()
    mi.envelope.setData(rt, 1.5 + 0.1 * np.cos(rt))
    mi.f0.setData(rt, np.full_like(rt, 1.5))
    mi.fit_plot.legend.clear()
    mi.fit_plot.legend.addItem(mi.envelope, "Detrended FP")
    mi.fit_plot.legend.addItem(mi.f0, "Pre-infusion F₀ (mean)")
    mi.fit_baseline_region.setRegion((-5.0, 0.0))
    mi.fit_baseline_region.show()

    gmp = win.gonogo_multi_panel
    gw_plot = gmp.within_plots["overlay"]
    gw_plot.addLegend(offset=(8, 4))
    gw_plot.plot(rt, np.cos(rt) * 2.0, pen=pg.mkPen("#2e8b57", width=2.0), name="Hit (5)")

    ga_plot = gmp.across_plots["overlay"]
    ga_plot.addLegend(offset=(8, 4))
    ga_plot.plot(rt, np.sin(rt) * 1.5, pen=pg.mkPen("#ad4057", width=2.0), name="False Alarm (n=2)")


def test_every_figure_exports_in_all_formats(app, tmp_path):
    install_plot_export_fixes()
    win = MainWindow(settings_path=tmp_path / "settings.json", auto_discover=False)
    win.resize(1200, 860)
    win.show()
    try:
        _populate_all_tabs(win)
        QtWidgets.QApplication.processEvents()

        # Recording overview plots must have right-click export menu enabled.
        for plot in win.plots.values():
            assert plot.vb.menuEnabled() is True

        canvases = [
            ("overview", "preview", 0, win.graphics),
            ("reward", "preview", 1, win.reward_panel.graphics),
            ("channels", "preview", 2, win.channel_panel.graphics),
            ("tone", "preview", 3, win.tone_panel.graphics),
            ("lick", "preview", 4, win.lick_panel.graphics),
            ("lick_qc", "preview", 4, win.qc_panel.graphics),
            ("infusion_bleach", "preview", 5, win.bleach_panel.graphics),
            ("gonogo", "preview", 6, win.gonogo_panel.graphics),
            ("multi_infusion", "preview", 7, win.multi_infusion_panel.graphics),
            ("infusion_multi_within", "infusion", 0, win.infusion_multi_panel.within_graphics),
            ("infusion_multi_across", "infusion", 1, win.infusion_multi_panel.across_graphics),
            ("infusion_multi_control_fit", "infusion", 2, win.infusion_multi_panel.ctrl_graphics),
            ("gonogo_multi_within", "gonogo", 0, win.gonogo_multi_panel.within_graphics),
            ("gonogo_multi_across", "gonogo", 1, win.gonogo_multi_panel.across_graphics),
        ]

        for name, mode, tab_idx, graphics in canvases:
            win.set_mode(mode)
            if mode == "preview":
                win.plot_tabs.setCurrentIndex(tab_idx)
            elif mode == "infusion":
                win.infusion_multi_panel.view_tabs.setCurrentIndex(tab_idx)
            else:
                win.gonogo_multi_panel.view_tabs.setCurrentIndex(tab_idx)
            QtWidgets.QApplication.processEvents()

            scene = graphics.scene()
            plots = [i for i in scene.items() if isinstance(i, pg.PlotItem) and i.isVisible()]
            plots.sort(key=lambda p: (round(p.sceneBoundingRect().top(), 1), round(p.sceneBoundingRect().left(), 1)))
            assert plots, f"Expected visible plots on {name}"

            # Verify ExportDialog lists Entire Scene + only visible labeled plots.
            scene.contextMenuItem = plots[0]
            scene.showExportDialog()
            dlg = scene.exportDialog
            QtWidgets.QApplication.processEvents()
            top = dlg.ui.itemTree.topLevelItem(0)
            assert top.text(0) == "Entire Scene"
            assert top.childCount() == len(plots)
            dlg.close()

            targets = [("scene", scene), ("plot0", plots[0]), ("plot_last", plots[-1]), ("vb0", plots[0].vb)]
            for tname, target in targets:
                # 1. SVG export
                svg_path = tmp_path / f"{name}_{tname}.svg"
                SVGExporter(target).export(str(svg_path))
                svg_bytes = svg_path.read_bytes()
                root = ET.fromstring(svg_bytes)
                assert "width" in root.attrib and "height" in root.attrib and "viewBox" in root.attrib
                renderer = QtSvg.QSvgRenderer(QtCore.QByteArray(svg_bytes))
                assert renderer.isValid()
                assert renderer.defaultSize().width() > 0 and renderer.defaultSize().height() > 0

                # 2. Image export (PNG)
                png_path = tmp_path / f"{name}_{tname}.png"
                ImageExporter(target).export(str(png_path))
                img = QtGui.QImage(str(png_path))
                assert not img.isNull() and img.width() > 0 and img.height() > 0

                # 3. CSV export
                csv_path = tmp_path / f"{name}_{tname}.csv"
                CSVExporter(target).export(str(csv_path))
                with csv_path.open("r", encoding="utf-8", newline="") as fh:
                    rows = list(csv.reader(fh))
                assert len(rows) >= 2 and len(rows[0]) >= 2

                # 4. HDF5 export (and safe re-export to same file)
                h5_path = tmp_path / f"{name}_{tname}.h5"
                HDF5Exporter(target).export(str(h5_path))
                HDF5Exporter(target).export(str(h5_path))
                with h5py.File(h5_path, "r") as fd:
                    assert "Export" in fd

                # 5. Matplotlib Window export
                MatplotlibExporter(target).export()
                assert MatplotlibExporter.windows
                mpw = MatplotlibExporter.windows[-1]
                assert len(mpw.getFigure().axes) == (len(plots) if target is scene else 1)
                mpw.close()
                QtWidgets.QApplication.processEvents()
    finally:
        for mpw in list(MatplotlibExporter.windows):
            mpw.close()
        win.close()
        win.deleteLater()
        QtWidgets.QApplication.processEvents()


def test_svg_scaling_copy_and_empty_plot_errors(app, tmp_path):
    install_plot_export_fixes()
    win = MainWindow(settings_path=tmp_path / "settings.json", auto_discover=False)
    win.resize(1000, 720)
    win.show()
    try:
        win.plot_tabs.setCurrentWidget(win.bleach_panel)
        QtWidgets.QApplication.processEvents()

        # Empty plot CSV/HDF5 export should raise a clear ValueError rather than IndexError/TypeError.
        with pytest.raises(ValueError, match="no plotted data"):
            CSVExporter(win.bleach_panel.fit_plot).export(str(tmp_path / "empty.csv"))
        with pytest.raises(ValueError, match="no plotted data"):
            HDF5Exporter(win.bleach_panel.fit_plot).export(str(tmp_path / "empty.h5"))

        # Populate and test SVG rescaling + clipboard copy.
        t = np.linspace(0.0, 10.0, 50)
        win.bleach_panel.envelope_curve.setData(t, np.sin(t))
        win.bleach_panel.f0_curve.setData(t, np.zeros_like(t))
        QtWidgets.QApplication.processEvents()

        exp = SVGExporter(win.bleach_panel.graphics.scene())
        orig_w = exp.params["width"]
        exp.params["width"] = orig_w * 2.0
        scaled_bytes = exp.export(toBytes=True)
        root = ET.fromstring(scaled_bytes)
        assert float(root.attrib["width"]) == pytest.approx(orig_w * 2.0, rel=1e-3)

        # ClipPath definitions should be placed in <defs>
        defs = root.find("{http://www.w3.org/2000/svg}defs")
        assert defs is not None
        assert defs.findall("{http://www.w3.org/2000/svg}clipPath")

        # Copy to clipboard should succeed without error
        exp.export(copy=True)
        ImageExporter(win.bleach_panel.graphics.scene()).export(copy=True)
    finally:
        win.close()
        win.deleteLater()
        QtWidgets.QApplication.processEvents()
