"""Reliable pyqtgraph plot export (SVG, image, CSV, HDF5, Matplotlib) for all viewer figures."""
from __future__ import annotations

import contextlib
import csv
import itertools
import logging
import os
import re
import sys
import traceback
import xml.dom.minidom as xml

import numpy as np
from PySide6 import QtCore, QtGui, QtSvg, QtWidgets
import pyqtgraph as pg
import pyqtgraph.exporters as _pg_exporters
from pyqtgraph.GraphicsScene import exportDialog as _export_dialog_mod

from .settings import PROJECT_ROOT

_INSTALLED = False

_SVG_TOKEN_RE = re.compile(
    r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SAFE_NAME_RE = re.compile(r"[^0-9A-Za-z._-]+")


def _strip_html(text: str | None) -> str:
    if not text:
        return ""
    return " ".join(_HTML_TAG_RE.sub("", str(text)).split()).strip()


def _plot_label(plot: pg.PlotItem, index: int = 0) -> str:
    title = _strip_html(getattr(getattr(plot, "titleLabel", None), "text", ""))
    if title:
        return title
    left_axis = plot.getAxis("left")
    if left_axis is not None and getattr(left_axis, "label", None) is not None:
        left_text = _strip_html(left_axis.label.toPlainText())
        if left_text:
            return left_text
    return f"Plot {index + 1}"


def _sanitize_h5_name(name: str, fallback: str) -> str:
    cleaned = str(name).replace("/", "_").replace("\\", "_").strip()
    return cleaned or fallback


def _sanitize_csv_prefix(name: str, fallback: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", str(name)).strip("_")
    return cleaned or fallback


def _resolve_plots(item) -> list[pg.PlotItem]:
    if isinstance(item, pg.PlotItem):
        return [item]
    if isinstance(item, pg.ViewBox):
        parent = item.parentItem()
        while parent is not None:
            if isinstance(parent, pg.PlotItem):
                return [parent]
            parent = parent.parentItem()
        return []
    if isinstance(item, QtWidgets.QGraphicsScene):
        plots = [i for i in item.items() if isinstance(i, pg.PlotItem) and i.isVisible()]
        plots.sort(key=lambda p: (round(p.sceneBoundingRect().top(), 1), round(p.sceneBoundingRect().left(), 1)))
        return plots
    return []


def _extract_bar_xy(item: pg.BarGraphItem):
    opts = item.opts
    x = opts.get("x")
    x0 = opts.get("x0")
    x1 = opts.get("x1")
    width = opts.get("width")
    height = opts.get("height")
    y = opts.get("y")
    y0 = opts.get("y0")
    y1 = opts.get("y1")

    if x is None and x0 is not None and x1 is not None:
        x_arr = 0.5 * (np.asarray(x0, dtype=float) + np.asarray(x1, dtype=float))
        w_arr = np.asarray(x1, dtype=float) - np.asarray(x0, dtype=float)
    elif x is not None:
        x_arr = np.asarray(x, dtype=float)
        if width is None:
            w_arr = np.ones_like(x_arr)
        else:
            w_arr = np.broadcast_to(np.asarray(width, dtype=float), x_arr.shape).copy()
    else:
        return None

    if height is not None:
        h_arr = np.broadcast_to(np.asarray(height, dtype=float), x_arr.shape).copy()
        bottom = (np.broadcast_to(np.asarray(y0, dtype=float), x_arr.shape).copy()
                  if y0 is not None else np.zeros_like(x_arr))
    elif y0 is not None and y1 is not None:
        bottom = np.broadcast_to(np.asarray(y0, dtype=float), x_arr.shape).copy()
        h_arr = np.broadcast_to(np.asarray(y1, dtype=float), x_arr.shape).copy() - bottom
    elif y is not None:
        h_arr = np.broadcast_to(np.asarray(y, dtype=float), x_arr.shape).copy()
        bottom = np.zeros_like(x_arr)
    else:
        return None

    if x_arr.size == 0 or h_arr.size == 0:
        return None
    return x_arr, h_arr, w_arr, bottom


def _extract_curve_xy(item):
    if hasattr(item, "getOriginalDataset"):
        cd = item.getOriginalDataset()
    elif hasattr(item, "getData"):
        cd = item.getData()
    else:
        return None
    if cd is None or len(cd) < 2 or cd[0] is None or cd[1] is None:
        return None
    x = np.asarray(cd[0], dtype=float)
    y = np.asarray(cd[1], dtype=float)
    if x.size == 0 or y.size == 0:
        return None
    return x, y


def _scene_source_rect(root) -> QtCore.QRectF:
    if isinstance(root, QtWidgets.QGraphicsScene):
        views = root.views()
        if views:
            w = views[0]
            return w.viewportTransform().inverted()[0].mapRect(QtCore.QRectF(w.rect()))
        return root.sceneRect()
    return root.sceneBoundingRect()


def transform_svg_path_d(d_str: str, tr: np.ndarray) -> str:
    """Apply a 2x3 affine transform to an SVG path 'd' attribute, handling Z/z and all Qt path commands."""
    tokens = _SVG_TOKEN_RE.findall(d_str)
    if not tokens:
        return ""

    a, c, e = float(tr[0, 0]), float(tr[0, 1]), float(tr[0, 2])
    b, d, f = float(tr[1, 0]), float(tr[1, 1]), float(tr[1, 2])
    scale_x = float(np.hypot(a, b))
    scale_y = float(np.hypot(c, d))

    def _xf(x: float, y: float) -> str:
        return f"{a * x + c * y + e:.10g},{b * x + d * y + f:.10g}"

    out: list[str] = []
    cmd = ""
    cur_x = cur_y = 0.0
    start_x = start_y = 0.0
    idx = 0
    n = len(tokens)

    while idx < n:
        tok = tokens[idx]
        if tok.isalpha():
            cmd = tok
            idx += 1
            if cmd in ("Z", "z"):
                out.append("Z")
                cur_x, cur_y = start_x, start_y
            continue

        if not cmd:
            break

        if cmd in ("M", "m"):
            if idx + 1 >= n:
                break
            x, y = float(tokens[idx]), float(tokens[idx + 1])
            idx += 2
            if cmd == "m":
                x += cur_x
                y += cur_y
            out.append("M" + _xf(x, y))
            cur_x, cur_y = x, y
            start_x, start_y = x, y
            # Subsequent pairs after M/m are implicit L/l per SVG spec.
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l", "T", "t"):
            if idx + 1 >= n:
                break
            x, y = float(tokens[idx]), float(tokens[idx + 1])
            idx += 2
            if cmd.islower():
                x += cur_x
                y += cur_y
            out.append(cmd.upper() + _xf(x, y))
            cur_x, cur_y = x, y
        elif cmd in ("H", "h"):
            x = float(tokens[idx])
            idx += 1
            cur_x = cur_x + x if cmd == "h" else x
            out.append("L" + _xf(cur_x, cur_y))
        elif cmd in ("V", "v"):
            y = float(tokens[idx])
            idx += 1
            cur_y = cur_y + y if cmd == "v" else y
            out.append("L" + _xf(cur_x, cur_y))
        elif cmd in ("C", "c"):
            if idx + 5 >= n:
                break
            x1, y1, x2, y2, x, y = (float(tokens[idx + k]) for k in range(6))
            idx += 6
            if cmd == "c":
                x1 += cur_x
                y1 += cur_y
                x2 += cur_x
                y2 += cur_y
                x += cur_x
                y += cur_y
            out.append(f"C{_xf(x1, y1)} {_xf(x2, y2)} {_xf(x, y)}")
            cur_x, cur_y = x, y
        elif cmd in ("S", "s", "Q", "q"):
            if idx + 3 >= n:
                break
            x1, y1, x, y = (float(tokens[idx + k]) for k in range(4))
            idx += 4
            if cmd.islower():
                x1 += cur_x
                y1 += cur_y
                x += cur_x
                y += cur_y
            out.append(f"{cmd.upper()}{_xf(x1, y1)} {_xf(x, y)}")
            cur_x, cur_y = x, y
        elif cmd in ("A", "a"):
            if idx + 6 >= n:
                break
            rx, ry, rot = float(tokens[idx]), float(tokens[idx + 1]), float(tokens[idx + 2])
            large_arc, sweep = int(float(tokens[idx + 3])), int(float(tokens[idx + 4]))
            x, y = float(tokens[idx + 5]), float(tokens[idx + 6])
            idx += 7
            if cmd == "a":
                x += cur_x
                y += cur_y
            out.append(
                f"A{rx * scale_x:.10g},{ry * scale_y:.10g} {rot:.10g} {large_arc} {sweep} {_xf(x, y)}"
            )
            cur_x, cur_y = x, y
        else:
            idx += 1

    if not out:
        return ""
    if out[0][0] == "L":
        out[0] = "M" + out[0][1:]
    return " ".join(out)


def _correct_svg_coordinates(node, defs, item, options):
    """Apply group transforms into path/polyline coordinates while preserving Z, rects, and text."""
    for d in defs:
        if d.tagName == "linearGradient":
            d.removeAttribute("gradientUnits")
            br = item.boundingRect() if hasattr(item, "boundingRect") else QtCore.QRectF(0, 0, 1, 1)
            for coord in ("x1", "x2", "y1", "y2"):
                denominator = br.width() if coord.startswith("x") else br.height()
                if denominator > 0:
                    try:
                        percentage = round(float(d.getAttribute(coord)) * 100 / denominator)
                        d.setAttribute(coord, f"{percentage}%")
                    except ValueError:
                        pass
            for child in d.childNodes:
                if isinstance(child, xml.Element) and child.tagName == "stop":
                    offset = child.getAttribute("offset")
                    try:
                        child.setAttribute("offset", f"{round(float(offset) * 100)}%")
                    except ValueError:
                        continue

    groups = list(node.getElementsByTagName("g"))
    # Separate transform-removable elements (path, polyline) from elements whose
    # group transform must remain intact (text, rect, circle, ellipse, polygon, line, image).
    removable_tags = {"path", "polyline"}
    split_groups = []
    for grp in groups:
        sub_groups = [grp.cloneNode(deep=False)]
        cur_removable = None
        for ch in grp.childNodes[:]:
            if isinstance(ch, xml.Element):
                is_rem = ch.tagName in removable_tags
                if cur_removable is None:
                    cur_removable = is_rem
                elif is_rem != cur_removable:
                    sub_groups.append(grp.cloneNode(deep=False))
                    cur_removable = is_rem
            sub_groups[-1].appendChild(ch)
        split_groups.extend(sub_groups)
        parent = grp.parentNode
        if parent is not None:
            for sg in sub_groups:
                parent.insertBefore(sg, grp)
            parent.removeChild(grp)

    for grp in split_groups:
        matrix = grp.getAttribute("transform")
        match = re.match(r"matrix\((.*)\)", matrix)
        if match is None:
            vals = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        else:
            vals = [float(val) for val in match.group(1).split(",")]
        tr = np.array([[vals[0], vals[2], vals[4]], [vals[1], vals[3], vals[5]]], dtype=float)

        remove_transform = False
        has_non_removable = False
        for ch in grp.childNodes:
            if not isinstance(ch, xml.Element):
                continue
            if ch.tagName == "polyline":
                remove_transform = True
                pts_raw = ch.getAttribute("points").strip()
                if pts_raw:
                    pairs = []
                    for tok in pts_raw.split():
                        if "," in tok:
                            xs, ys = tok.split(",", 1)
                            pairs.append((float(xs), float(ys)))
                    if pairs:
                        coords = np.asarray(pairs, dtype=float)
                        transformed = coords @ tr[:, :2].T + tr[:, 2]
                        ch.setAttribute(
                            "points",
                            " ".join(f"{x:.10g},{y:.10g}" for x, y in transformed),
                        )
            elif ch.tagName == "path":
                remove_transform = True
                old_d = ch.getAttribute("d").strip()
                if old_d:
                    ch.setAttribute("d", transform_svg_path_d(old_d, tr))
            elif ch.tagName == "text":
                has_non_removable = True
                families = ch.getAttribute("font-family").split(",")
                if len(families) == 1 and families[0].strip():
                    font = QtGui.QFont(families[0].strip('" '))
                    if font.styleHint() == font.StyleHint.SansSerif:
                        families.append("sans-serif")
                    elif font.styleHint() == font.StyleHint.Serif:
                        families.append("serif")
                    elif font.styleHint() == font.StyleHint.Courier:
                        families.append("monospace")
                    ch.setAttribute(
                        "font-family",
                        ", ".join(f if " " not in f else f'"{f}"' for f in families),
                    )
            else:
                has_non_removable = True

            if (
                remove_transform
                and not has_non_removable
                and ch.getAttribute("vector-effect") != "non-scaling-stroke"
                and grp.getAttribute("stroke-width") != ""
            ):
                try:
                    w = float(grp.getAttribute("stroke-width"))
                    scale = float(np.hypot(tr[0, 0], tr[1, 0]))
                    ch.setAttribute("stroke-width", f"{w * scale:.10g}")
                except ValueError:
                    pass

            if options.get("scaling stroke") is True and ch.getAttribute("vector-effect") == "non-scaling-stroke":
                ch.removeAttribute("vector-effect")

        if remove_transform and not has_non_removable:
            grp.removeAttribute("transform")


def _clean_svg_xml(node):
    has_element = False
    non_element = []
    for ch in node.childNodes:
        if isinstance(ch, xml.Element):
            has_element = True
            _clean_svg_xml(ch)
        else:
            non_element.append(ch)
    if has_element:
        for ch in non_element:
            node.removeChild(ch)
    elif node.tagName == "g":
        parent = node.parentNode
        if parent is not None and not isinstance(parent, xml.Document):
            parent.removeChild(node)


def _generate_item_svg(item, nodes=None, root=None, options=None):
    svge = sys.modules["pyqtgraph.exporters.SVGExporter"]
    if options is None:
        options = {}
    if nodes is None:
        nodes = {}
    if root is None:
        root = item

    if hasattr(item, "isVisible") and not item.isVisible():
        return None

    with contextlib.suppress(NotImplementedError, AttributeError):
        return item.generateSvg(nodes)

    if isinstance(item, QtWidgets.QGraphicsScene):
        doc = xml.parseString("<g>\n</g>\n")
        childs = [i for i in item.items() if i.parentItem() is None]
    elif item.__class__.paint == QtWidgets.QGraphicsItem.paint:
        doc = xml.parseString("<g>\n</g>\n")
        childs = item.childItems()
    else:
        childs = item.childItems()
        tr = svge.itemTransform(item, item.scene())
        source_rect = _scene_source_rect(root)
        src_w = source_rect.width()
        src_h = source_rect.height()
        opt_w = float(options.get("width", src_w) or src_w)
        opt_h = float(options.get("height", src_h) or src_h)
        resize_x = (opt_w / src_w) if src_w > 0 else 1.0
        resize_y = (opt_h / src_h) if src_h > 0 else 1.0
        tr2 = QtGui.QTransform(
            resize_x,
            0.0,
            0.0,
            resize_y,
            -source_rect.left() * resize_x,
            -source_rect.top() * resize_y,
        )
        tr = tr * tr2

        arr = QtCore.QByteArray()
        buf = QtCore.QBuffer(arr)
        svg = QtSvg.QSvgGenerator()
        svg.setOutputDevice(buf)
        screen = QtGui.QGuiApplication.primaryScreen()
        dpi = int(screen.logicalDotsPerInchX()) if screen is not None else 96
        svg.setResolution(dpi)
        p = QtGui.QPainter()
        p.begin(svg)
        if hasattr(item, "setExportMode"):
            item.setExportMode(True, {"painter": p})
        try:
            p.setTransform(tr)
            opt = QtWidgets.QStyleOptionGraphicsItem()
            if item.flags() & QtWidgets.QGraphicsItem.GraphicsItemFlag.ItemUsesExtendedStyleOption:
                opt.exposedRect = item.boundingRect()
            item.paint(p, opt, None)
        finally:
            p.end()
        doc = xml.parseString(arr.data())

    g1 = doc.getElementsByTagName("g")[0]
    defs_nodes = doc.getElementsByTagName("defs")
    if len(defs_nodes) > 0:
        defs = [n for n in defs_nodes[0].childNodes if isinstance(n, xml.Element)]
    else:
        defs = []

    _correct_svg_coordinates(g1, defs, item, options)

    base_name = item.__class__.__name__
    i = 1
    while True:
        name = f"{base_name}_{i}"
        if name not in nodes:
            break
        i += 1
    nodes[name] = g1
    g1.setAttribute("id", name)

    child_group = g1
    if (
        not isinstance(item, QtWidgets.QGraphicsScene)
        and item.flags() & item.GraphicsItemFlag.ItemClipsChildrenToShape
    ):
        path = QtWidgets.QGraphicsPathItem(item.mapToScene(item.shape()))
        item.scene().addItem(path)
        try:
            clip_svg = _generate_item_svg(path, root=root, options=options)
            path_nodes = clip_svg[0].getElementsByTagName("path") if clip_svg is not None else []
        finally:
            item.scene().removeItem(path)
        if path_nodes:
            clip = f"{name}_clip"
            clip_node = g1.ownerDocument.createElement("clipPath")
            clip_node.setAttribute("id", clip)
            clip_node.appendChild(path_nodes[0])
            defs.append(clip_node)
            child_group = g1.ownerDocument.createElement("g")
            child_group.setAttribute("clip-path", f"url(#{clip})")
            g1.appendChild(child_group)

    childs.sort(key=lambda c: c.zValue())
    for ch in childs:
        csvg = _generate_item_svg(ch, nodes, root, options=options)
        if csvg is None:
            continue
        cg, cdefs = csvg
        child_group.appendChild(cg)
        defs.extend(cdefs)

    return g1, defs


def _generate_svg(item, options=None):
    svge = sys.modules["pyqtgraph.exporters.SVGExporter"]
    if options is None:
        options = {}
    src = _scene_source_rect(item)
    w = float(options.get("width", src.width()) or src.width())
    h = float(options.get("height", src.height()) or src.height())
    if w <= 0 or h <= 0:
        raise ValueError(f"Cannot export SVG with invalid size ({w:g}x{h:g}).")
    opts = dict(options)
    opts["width"] = w
    opts["height"] = h
    if "background" not in opts:
        opts["background"] = QtGui.QColor("white")

    try:
        node, defs = _generate_item_svg(item, options=opts)
    finally:
        if isinstance(item, QtWidgets.QGraphicsScene):
            items = item.items()
        else:
            items = [item]
            for it in items:
                items.extend(it.childItems())
        for it in items:
            if hasattr(it, "setExportMode"):
                it.setExportMode(False)
    _clean_svg_xml(node)

    defs_xml = "<defs>\n"
    for d in defs:
        defs_xml += d.toprettyxml(indent="    ")
    defs_xml += "</defs>\n"
    svg_attributes = f' width="{w:g}" height="{h:g}" viewBox="0 0 {w:g} {h:g}"'
    c = opts["background"]
    background_tag = f'<rect width="100%" height="100%" fill="{c.name()}" fill-opacity="{c.alphaF()}" />\n'
    return (svge.xmlHeader % svg_attributes) + background_tag + defs_xml + node.toprettyxml(indent="    ") + "\n</svg>\n"


def _safe_width_changed(self):
    sr = self.getSourceRect()
    if sr.width() <= 0 or sr.height() <= 0:
        return
    ar = float(sr.height()) / float(sr.width())
    val = self.params["width"] * ar
    if self.params.param("height").type() == "int":
        val = int(round(val))
    self.params.param("height").setValue(val, blockSignal=self.heightChanged)


def _safe_height_changed(self):
    sr = self.getSourceRect()
    if sr.width() <= 0 or sr.height() <= 0:
        return
    ar = float(sr.width()) / float(sr.height())
    val = self.params["height"] * ar
    if self.params.param("width").type() == "int":
        val = int(round(val))
    self.params.param("width").setValue(val, blockSignal=self.widthChanged)


def _csv_export(self, fileName=None):
    plots = _resolve_plots(self.item)
    if not plots:
        raise TypeError("No visible plot is selected for CSV export.")
    if fileName is None:
        self.fileSaveDialog(filter=["*.csv", "*.tsv"])
        return

    self.index_counter = itertools.count(start=0)
    self.header = []
    self.data = []
    multi = len(plots) > 1
    append_all_x = self.params["columnMode"] == "(x,y) per plot"

    for plot_idx, plot in enumerate(plots):
        prefix = f"{_sanitize_csv_prefix(_plot_label(plot, plot_idx), f'plot{plot_idx + 1}')}_" if multi else ""
        for item in plot.items:
            if isinstance(item, pg.ErrorBarItem):
                before = len(self.header)
                self._exportErrorBarItem(item)
                if prefix:
                    for k in range(before, len(self.header)):
                        self.header[k] = prefix + self.header[k]
            elif isinstance(item, pg.BarGraphItem):
                bar = _extract_bar_xy(item)
                if bar is None:
                    continue
                x_arr, h_arr, w_arr, _ = bar
                idx = next(self.index_counter)
                base = (item.name().replace('"', '""') + "_") if getattr(item, "name", lambda: None)() else f"bars{idx:04}_"
                self.header.extend([f"{prefix}{base}x", f"{prefix}{base}height", f"{prefix}{base}width"])
                self.data.append((x_arr, h_arr, w_arr))
            elif hasattr(item, "implements") and item.implements("plotData"):
                xy = _extract_curve_xy(item)
                if xy is None:
                    continue
                idx = next(self.index_counter)
                name = (item.name().replace('"', '""') + "_") if item.name() else f"c{idx:04}_"
                if append_all_x or idx == 0:
                    self.header.extend([f"{prefix}{name}x", f"{prefix}{name}y"])
                    self.data.append(xy)
                else:
                    self.header.append(f"{prefix}{name}y")
                    self.data.append((xy[1],))

    if not self.data:
        raise ValueError("The selected figure has no plotted data to export.")

    sep = "," if self.params["separator"] == "comma" else "\t"
    columns = [col for dataset in self.data for col in dataset]
    precision = self.params["precision"]
    with open(fileName, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile, delimiter=sep, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(self.header)
        for row in itertools.zip_longest(*columns, fillvalue=""):
            row_to_write = [
                val if isinstance(val, str) else np.format_float_positional(val, precision=precision)
                for val in row
            ]
            writer.writerow(row_to_write)

    self.header.clear()
    self.data.clear()


def _hdf5_write_plot(parent_group, plot: pg.PlotItem, dsname: str, append_all_x: bool):
    series: list[tuple[str, np.ndarray, np.ndarray]] = []
    used_names: set[str] = set()

    def _unique(raw_name: str, fallback: str) -> str:
        base = _sanitize_h5_name(raw_name, fallback)
        candidate = base
        suffix = 2
        while candidate in used_names:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used_names.add(candidate)
        return candidate

    for i, item in enumerate(plot.items):
        if isinstance(item, pg.BarGraphItem):
            bar = _extract_bar_xy(item)
            if bar is not None:
                x_arr, h_arr, _, _ = bar
                series.append((_unique(getattr(item, "name", lambda: None)() or f"bars_{i}", f"bars_{i}"), x_arr, h_arr))
        elif hasattr(item, "implements") and item.implements("plotData"):
            xy = _extract_curve_xy(item)
            if xy is not None:
                series.append((_unique(item.name() or f"curve_{i}", f"curve_{i}"), xy[0], xy[1]))

    if not series:
        return False

    if dsname in parent_group:
        del parent_group[dsname]

    len_first = len(series[0][1])
    ragged = any(len(x) != len_first or len(y) != len_first for _, x, y in series)
    if ragged or len(series) > 1:
        dgroup = parent_group.create_group(dsname)
        for cname, x_arr, y_arr in series:
            fdata = np.vstack((x_arr, y_arr)).astype(np.float64)
            dgroup.create_dataset(cname, data=fdata)
    else:
        _, x_arr, y_arr = series[0]
        fdata = np.vstack((x_arr, y_arr)).astype(np.float64)
        parent_group.create_dataset(dsname, data=fdata)
    return True


def _hdf5_export(self, fileName=None):
    hdf5_mod = sys.modules["pyqtgraph.exporters.HDF5Exporter"]
    if not hdf5_mod.HAVE_HDF5:
        raise RuntimeError("This exporter requires the h5py package, but it was not importable.")
    import h5py

    plots = _resolve_plots(self.item)
    if not plots:
        raise TypeError("No visible plot is selected for HDF5 export.")
    if fileName is None:
        self.fileSaveDialog(filter=["*.h5", "*.hdf", "*.hd5"])
        return

    dsname = _sanitize_h5_name(self.params["Name"], "Export")
    append_all_x = self.params["columnMode"] == "(x,y) per plot"
    wrote_any = False

    with h5py.File(fileName, "a") as fd:
        if len(plots) == 1:
            wrote_any = _hdf5_write_plot(fd, plots[0], dsname, append_all_x)
        else:
            if dsname in fd:
                del fd[dsname]
            root_group = fd.create_group(dsname)
            used_plot_names: set[str] = set()
            for idx, plot in enumerate(plots):
                base = _sanitize_h5_name(_plot_label(plot, idx), f"plot_{idx + 1}")
                pname = base
                n = 2
                while pname in used_plot_names:
                    pname = f"{base}_{n}"
                    n += 1
                used_plot_names.add(pname)
                if _hdf5_write_plot(root_group, plot, pname, append_all_x):
                    wrote_any = True

    if not wrote_any:
        raise ValueError("The selected figure has no plotted data to export.")


def _draw_plot_on_mpl_axis(mpl_exp, ax, plot: pg.PlotItem):
    mpl_mod = sys.modules["pyqtgraph.exporters.Matplotlib"]
    xax = plot.getAxis("bottom")
    yax = plot.getAxis("left")
    xlabel = _strip_html(xax.label.toPlainText()) if xax is not None and xax.isVisible() else ""
    ylabel = _strip_html(yax.label.toPlainText()) if yax is not None and yax.isVisible() else ""
    title = _strip_html(getattr(getattr(plot, "titleLabel", None), "text", ""))

    xscale = xax.autoSIPrefixScale if (xax is not None and xax.autoSIPrefix) else 1.0
    yscale = yax.autoSIPrefixScale if (yax is not None and yax.autoSIPrefix) else 1.0

    ax.clear()
    mpl_exp.cleanAxes(ax)
    if title:
        ax.set_title(title)

    legend_labels: dict[int, str] = {}
    legend = getattr(plot, "legend", None)
    if legend is not None and getattr(legend, "items", None):
        for sample, label_item in legend.items:
            target_item = getattr(sample, "item", None)
            if target_item is not None and label_item is not None:
                text = _strip_html(getattr(label_item, "text", ""))
                if text:
                    legend_labels[id(target_item)] = text

    has_legend_items = False
    for item in plot.items:
        if hasattr(item, "isVisible") and not item.isVisible():
            continue
        if isinstance(item, pg.LinearRegionItem):
            lo, hi = item.getRegion()
            brush = pg.mkBrush(getattr(item, "brush", (200, 200, 200, 50)))
            color = brush.color().getRgbF()
            if item.orientation == "vertical":
                ax.axvspan(lo * xscale, hi * xscale, facecolor=color[:3], alpha=color[3], zorder=-5)
            else:
                ax.axhspan(lo * yscale, hi * yscale, facecolor=color[:3], alpha=color[3], zorder=-5)
        elif isinstance(item, pg.InfiniteLine):
            pos = float(item.value())
            pen = pg.mkPen(item.pen)
            color = pen.color().getRgbF()
            ls = "--" if pen.style() == QtCore.Qt.PenStyle.DashLine else "-"
            lw = max(0.8, pen.widthF() or 1.0)
            if abs(item.angle % 180 - 90) < 1e-6:
                ax.axvline(pos * xscale, color=color, linestyle=ls, linewidth=lw)
            elif abs(item.angle % 180) < 1e-6:
                ax.axhline(pos * yscale, color=color, linestyle=ls, linewidth=lw)
        elif isinstance(item, pg.FillBetweenItem):
            c1, c2 = getattr(item, "curves", (None, None))
            xy1 = _extract_curve_xy(c1) if c1 is not None else None
            xy2 = _extract_curve_xy(c2) if c2 is not None else None
            if xy1 is not None and xy2 is not None and len(xy1[0]) == len(xy2[0]):
                brush = pg.mkBrush(item.brush())
                color = brush.color().getRgbF()
                ax.fill_between(xy1[0] * xscale, xy1[1] * yscale, xy2[1] * yscale,
                                facecolor=color[:3], alpha=color[3])
        elif isinstance(item, pg.BarGraphItem):
            bar = _extract_bar_xy(item)
            if bar is None:
                continue
            x_arr, h_arr, w_arr, bottom = bar
            brush = pg.mkBrush(item.opts.get("brush", "#547b9e"))
            color = brush.color().getRgbF()
            ax.bar(x_arr * xscale, h_arr * yscale, width=w_arr * xscale, bottom=bottom * yscale,
                   color=color)
        elif hasattr(item, "implements") and item.implements("plotData"):
            xy = _extract_curve_xy(item)
            if xy is None:
                continue
            x, y = xy[0] * xscale, xy[1] * yscale
            opts = getattr(item, "opts", {})
            pen = pg.mkPen(opts.get("pen"))
            if pen.style() == QtCore.Qt.PenStyle.NoPen or pen.color().alpha() == 0:
                linestyle = ""
            else:
                linestyle = "--" if pen.style() == QtCore.Qt.PenStyle.DashLine else "-"
            color = pen.color().getRgbF()
            symbol = mpl_mod._symbol_pg_to_mpl.get(opts.get("symbol"), "")
            if not linestyle and not symbol:
                continue
            symbol_pen = pg.mkPen(opts.get("symbolPen"))
            symbol_brush = pg.mkBrush(opts.get("symbolBrush"))
            label = legend_labels.get(id(item)) or (item.name() if hasattr(item, "name") else None)
            if label:
                has_legend_items = True
            fill_level = opts.get("fillLevel")
            fill_brush = opts.get("fillBrush") or opts.get("brush")
            if fill_level is not None and fill_brush is not None:
                fb = pg.mkBrush(fill_brush).color().getRgbF()
                ax.fill_between(x=x, y1=y, y2=fill_level * yscale, facecolor=fb[:3], alpha=fb[3])
            ax.plot(
                x,
                y,
                marker=symbol,
                color=color,
                linewidth=max(0.8, pen.widthF() or 1.0),
                linestyle=linestyle,
                markeredgecolor=symbol_pen.color().getRgbF(),
                markerfacecolor=symbol_brush.color().getRgbF(),
                markersize=opts.get("symbolSize", 6),
                label=label,
            )

    xr, yr = plot.viewRange()
    ax.set_xlim(xr[0] * xscale, xr[1] * xscale)
    ax.set_ylim(yr[0] * yscale, yr[1] * yscale)
    ax.grid(alpha=0.18)
    if has_legend_items:
        ax.legend(loc="best")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def _matplotlib_export(self, fileName=None):
    mpl_mod = sys.modules["pyqtgraph.exporters.Matplotlib"]
    plots = _resolve_plots(self.item)
    if not plots:
        raise TypeError("No visible plot is selected for Matplotlib export.")

    mpw = mpl_mod.MatplotlibWindow()
    mpl_mod.MatplotlibExporter.windows.append(mpw)
    fig = mpw.getFigure()
    fig.clear()
    axes = fig.subplots(len(plots), 1, squeeze=False)[:, 0]
    for ax, plot in zip(axes, plots):
        _draw_plot_on_mpl_axis(self, ax, plot)
    with contextlib.suppress(Exception):
        fig.tight_layout()
    mpw.draw()


def _mpl_window_close_event(self, ev):
    mpl_mod = sys.modules["pyqtgraph.exporters.Matplotlib"]
    if self in mpl_mod.MatplotlibExporter.windows:
        mpl_mod.MatplotlibExporter.windows.remove(self)
    with contextlib.suppress(Exception):
        self.getFigure().clear()
    self.deleteLater()


def _image_export(orig_export):
    def _wrapped(self, fileName=None, toBytes=False, copy=False):
        result = orig_export(self, fileName=fileName, toBytes=toBytes, copy=copy)
        if fileName is not None and not toBytes and not copy and result is False:
            raise OSError(f"Could not save image file: {fileName}")
        return result
    return _wrapped


def _show_export_error(parent, exc: Exception):
    logging.error("Plot export failed\n%s", traceback.format_exc())
    QtWidgets.QMessageBox.warning(parent, "Export failed", f"Could not export figure:\n{exc}")


def _patch_export_dialog():
    exp_mod = sys.modules["pyqtgraph.exporters.Exporter"]

    if exp_mod.LastExportDirectory is None:
        exports_dir = PROJECT_ROOT / "exports"
        exp_mod.LastExportDirectory = str(exports_dir if exports_dir.is_dir() else PROJECT_ROOT)

    orig_save_finished = exp_mod.Exporter.fileSaveFinished

    def _safe_file_save_finished(self, fileName):
        try:
            orig_save_finished(self, fileName)
        except Exception as exc:
            _show_export_error(getattr(self, "fileDialog", None), exc)

    exp_mod.Exporter.fileSaveFinished = _safe_file_save_finished

    def _update_item_tree(self, item, treeItem, select=None):
        if hasattr(item, "isVisible") and not item.isVisible():
            return
        si = None
        if isinstance(item, pg.ViewBox):
            si = QtWidgets.QTreeWidgetItem(["ViewBox"])
        elif isinstance(item, pg.PlotItem):
            label = _plot_label(item)
            si = QtWidgets.QTreeWidgetItem([f"Plot · {label}" if label else "Plot"])
        if si is not None:
            si.gitem = item
            treeItem.addChild(si)
            treeItem = si
            if si.gitem is select:
                self.ui.itemTree.setCurrentItem(si)
        for ch in item.childItems():
            self.updateItemTree(ch, treeItem, select=select)

    def _safe_export_clicked(self):
        if self.currentExporter is None:
            return
        self.selectBox.hide()
        try:
            self.currentExporter.export()
        except Exception as exc:
            _show_export_error(self, exc)

    def _safe_copy_clicked(self):
        if self.currentExporter is None:
            return
        self.selectBox.hide()
        try:
            self.currentExporter.export(copy=True)
        except Exception as exc:
            _show_export_error(self, exc)

    _export_dialog_mod.ExportDialog.updateItemTree = _update_item_tree
    _export_dialog_mod.ExportDialog.exportClicked = _safe_export_clicked
    _export_dialog_mod.ExportDialog.copyClicked = _safe_copy_clicked


def install_plot_export_fixes() -> None:
    """Install runtime fixes for pyqtgraph exporters and ExportDialog (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return

    svge = sys.modules["pyqtgraph.exporters.SVGExporter"]
    svge.correctCoordinates = _correct_svg_coordinates
    svge._generateItemSvg = _generate_item_svg
    svge.generateSvg = _generate_svg
    svge.cleanXml = _clean_svg_xml
    svge.SVGExporter.widthChanged = _safe_width_changed
    svge.SVGExporter.heightChanged = _safe_height_changed

    imge = sys.modules["pyqtgraph.exporters.ImageExporter"]
    imge.ImageExporter.widthChanged = _safe_width_changed
    imge.ImageExporter.heightChanged = _safe_height_changed
    imge.ImageExporter.export = _image_export(imge.ImageExporter.export)

    csve = sys.modules["pyqtgraph.exporters.CSVExporter"]
    csve.CSVExporter.export = _csv_export

    h5e = sys.modules["pyqtgraph.exporters.HDF5Exporter"]
    h5e.HDF5Exporter.export = _hdf5_export

    mple = sys.modules["pyqtgraph.exporters.Matplotlib"]
    mple.MatplotlibExporter.export = _matplotlib_export
    mple.MatplotlibWindow.closeEvent = _mpl_window_close_event

    _patch_export_dialog()
    _INSTALLED = True
