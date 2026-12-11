"""Inspect the supplied depth maps and render data/mesh diagnostic images."""

from __future__ import annotations

import os
import sys
import base64
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QBuffer, QByteArray, QIODevice
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from src.depthmap_converter.core.depth_reader import read_depth_map
from src.depthmap_converter.core.mesh_builder import Mesh, build_mesh


OUTPUT_DIRECTORY = PROJECT_ROOT / "screenshots" / "diagnostics"
INPUT_MAPS = (
    ("DepthMap_Test.dat", 80_492, 159_874),
    ("DepthMap_12.dat", 39_447, 77_443),
)


@dataclass(slots=True)
class MapDiagnostic:
    """Numerical measurements collected for one map and its generated mesh."""

    filename: str
    depth_map: NDArray[np.float64]
    mesh: Mesh
    valid_mask: NDArray[np.bool_]
    connected_components: int
    horizontal_differences: NDArray[np.float64]
    vertical_differences: NDArray[np.float64]
    edges: NDArray[np.int64]
    edge_lengths: NDArray[np.float64]
    edge_depth_jumps: NDArray[np.float64]
    edge_z_jumps: NDArray[np.float64]
    edge_grid_steps: NDArray[np.int64]
    triangle_areas: NDArray[np.float64]
    nonlocal_edges: int


def main() -> int:
    """Analyze both provided maps, save six images, and write a Markdown report."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])

    diagnostics = [analyze_map(filename) for filename, _, _ in INPUT_MAPS]
    report_lines = [
        "# Диагностика карт глубины",
        "",
        "Скрипт использует существующие `read_depth_map` и `build_mesh`; исходные DAT-файлы и алгоритм сетки не изменяются.",
        "Глубины приведены в исходных условных единицах. Связные области рассчитаны по 4-связности пикселей.",
        "Для распределения рёбер учитываются уникальные неориентированные рёбра треугольных граней.",
        "Выбросы рёбер и площадей определяются правилом Tukey: `Q3 + 1.5 × IQR`.",
        "",
    ]

    for diagnostic, (_, expected_vertices, expected_faces) in zip(diagnostics, INPUT_MAPS):
        save_depth_map_image(diagnostic)
        save_validity_image(diagnostic)
        save_wireframe_image(diagnostic)
        report_lines.extend(
            format_report(diagnostic, expected_vertices=expected_vertices, expected_faces=expected_faces)
        )

    report_path = OUTPUT_DIRECTORY / "diagnostic_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print("\n".join(report_lines))
    print(f"\nОтчёт: {report_path}")
    print(f"Изображения: {OUTPUT_DIRECTORY}")
    del app
    return 0


def analyze_map(filename: str) -> MapDiagnostic:
    """Read one map, build its mesh, and calculate data/topology diagnostics."""
    depth_map = read_depth_map(PROJECT_ROOT / "data" / filename)
    mesh = build_mesh(depth_map)
    valid_mask = depth_map != 0
    valid_depths = depth_map[valid_mask]
    height, width = depth_map.shape

    horizontal_mask = valid_mask[:, :-1] & valid_mask[:, 1:]
    vertical_mask = valid_mask[:-1, :] & valid_mask[1:, :]
    horizontal_differences = np.abs(depth_map[:, 1:][horizontal_mask] - depth_map[:, :-1][horizontal_mask])
    vertical_differences = np.abs(depth_map[1:, :][vertical_mask] - depth_map[:-1, :][vertical_mask])

    triangle_edges = np.concatenate(
        (mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]), axis=0
    )
    edges = np.unique(np.sort(triangle_edges, axis=1), axis=0)
    source_rows, source_columns = np.nonzero(valid_mask)
    first_vertices = edges[:, 0]
    second_vertices = edges[:, 1]
    edge_rows = np.column_stack((source_rows[first_vertices], source_rows[second_vertices]))
    edge_columns = np.column_stack((source_columns[first_vertices], source_columns[second_vertices]))
    edge_grid_steps = np.maximum(np.abs(np.diff(edge_rows, axis=1)[:, 0]), np.abs(np.diff(edge_columns, axis=1)[:, 0]))
    nonlocal_edges = int(np.count_nonzero(edge_grid_steps > 1))

    edge_lengths = np.linalg.norm(mesh.vertices[edges[:, 1]] - mesh.vertices[edges[:, 0]], axis=1)
    edge_depth_jumps = np.abs(
        depth_map[source_rows[first_vertices], source_columns[first_vertices]]
        - depth_map[source_rows[second_vertices], source_columns[second_vertices]]
    )
    edge_z_jumps = np.abs(mesh.vertices[edges[:, 1], 2] - mesh.vertices[edges[:, 0], 2])
    triangle_vectors_a = mesh.vertices[mesh.faces[:, 1]] - mesh.vertices[mesh.faces[:, 0]]
    triangle_vectors_b = mesh.vertices[mesh.faces[:, 2]] - mesh.vertices[mesh.faces[:, 0]]
    triangle_areas = np.linalg.norm(np.cross(triangle_vectors_a, triangle_vectors_b), axis=1) * 0.5

    assert valid_depths.size == mesh.vertex_count
    assert np.all(mesh.vertex_indices[~valid_mask] == -1)
    assert nonlocal_edges == 0, "Mesh Builder создал рёбра между несмежными пикселями."

    return MapDiagnostic(
        filename=filename,
        depth_map=depth_map,
        mesh=mesh,
        valid_mask=valid_mask,
        connected_components=_count_four_connected_components(valid_mask),
        horizontal_differences=horizontal_differences,
        vertical_differences=vertical_differences,
        edges=edges,
        edge_lengths=edge_lengths,
        edge_depth_jumps=edge_depth_jumps,
        edge_z_jumps=edge_z_jumps,
        edge_grid_steps=edge_grid_steps,
        triangle_areas=triangle_areas,
        nonlocal_edges=nonlocal_edges,
    )


def _count_four_connected_components(mask: NDArray[np.bool_]) -> int:
    """Count connected foreground regions using horizontal/vertical neighbors."""
    height, width = mask.shape
    visited = np.zeros_like(mask)
    component_count = 0
    for row, column in zip(*np.nonzero(mask)):
        if visited[row, column]:
            continue
        component_count += 1
        visited[row, column] = True
        pending: deque[tuple[int, int]] = deque([(int(row), int(column))])
        while pending:
            current_row, current_column = pending.pop()
            for next_row, next_column in (
                (current_row - 1, current_column),
                (current_row + 1, current_column),
                (current_row, current_column - 1),
                (current_row, current_column + 1),
            ):
                if (
                    0 <= next_row < height
                    and 0 <= next_column < width
                    and mask[next_row, next_column]
                    and not visited[next_row, next_column]
                ):
                    visited[next_row, next_column] = True
                    pending.append((next_row, next_column))
    return component_count


def save_depth_map_image(diagnostic: MapDiagnostic) -> None:
    """Render measured depth values and mark missing pixels with a separate color."""
    height, width = diagnostic.depth_map.shape
    valid_values = diagnostic.depth_map[diagnostic.valid_mask]
    normalized = np.zeros_like(diagnostic.depth_map, dtype=np.float64)
    normalized[diagnostic.valid_mask] = (valid_values - valid_values.min()) / (valid_values.max() - valid_values.min())
    rgb = _depth_colormap(normalized)
    rgb[~diagnostic.valid_mask] = (220, 65, 170)
    source_image = QImage(rgb.data, width, height, width * 3, QImage.Format.Format_RGB888).copy()
    image_data = _qimage_data_url(source_image)
    plot_x, plot_y, plot_width, plot_height = 100, 100, 760, 570
    svg = _svg_start(1100, 760, f"{diagnostic.filename} - Depth Map")
    svg.append(
        f'<image x="{plot_x}" y="{plot_y}" width="{plot_width}" height="{plot_height}" '
        f'preserveAspectRatio="none" href="{image_data}"/>'
    )
    svg.extend(_svg_axes(plot_x, plot_y, plot_width, plot_height, width, height, "Column (X)", "Row (Y)"))
    svg.append(
        f'<defs><linearGradient id="depth" x1="0" y1="1" x2="0" y2="0">'
        f'<stop offset="0%" stop-color="{_color_css(_depth_colormap(np.array([[0.0]]))[0,0])}"/>'
        f'<stop offset="25%" stop-color="{_color_css(_depth_colormap(np.array([[0.25]]))[0,0])}"/>'
        f'<stop offset="50%" stop-color="{_color_css(_depth_colormap(np.array([[0.5]]))[0,0])}"/>'
        f'<stop offset="75%" stop-color="{_color_css(_depth_colormap(np.array([[0.75]]))[0,0])}"/>'
        f'<stop offset="100%" stop-color="{_color_css(_depth_colormap(np.array([[1.0]]))[0,0])}"/>'
        f'</linearGradient></defs>'
    )
    svg.append('<rect x="910" y="110" width="30" height="540" fill="url(#depth)" stroke="#475569"/>')
    svg.extend(
        (
            '<text x="905" y="98" text-anchor="end" class="small">Depth</text>',
            f'<text x="950" y="122" class="small">{valid_values.max():.4f}</text>',
            f'<text x="950" y="650" class="small">{valid_values.min():.4f}</text>',
            '<rect x="875" y="680" width="14" height="14" fill="#dc41aa"/>',
            '<text x="895" y="692" class="small">Missing measurement (0)</text>',
        )
    )
    _save_svg(svg, diagnostic.filename, "depth")


def save_validity_image(diagnostic: MapDiagnostic) -> None:
    """Render the valid/missing mask and show the valid-pixel percentage."""
    height, width = diagnostic.valid_mask.shape
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[diagnostic.valid_mask] = (40, 190, 125)
    rgb[~diagnostic.valid_mask] = (35, 43, 59)
    source_image = QImage(rgb.data, width, height, width * 3, QImage.Format.Format_RGB888).copy()
    image_data = _qimage_data_url(source_image)
    fill_percent = float(np.count_nonzero(diagnostic.valid_mask)) * 100.0 / diagnostic.valid_mask.size
    plot_x, plot_y, plot_width, plot_height = 100, 100, 760, 570
    svg = _svg_start(1100, 760, f"{diagnostic.filename} - Validity Mask ({fill_percent:.2f}% filled)")
    svg.append(
        f'<image x="{plot_x}" y="{plot_y}" width="{plot_width}" height="{plot_height}" '
        f'preserveAspectRatio="none" href="{image_data}"/>'
    )
    svg.extend(_svg_axes(plot_x, plot_y, plot_width, plot_height, width, height, "Column (X)", "Row (Y)"))
    svg.extend(
        (
            '<rect x="880" y="240" width="14" height="14" fill="#28be7d"/>',
            '<text x="900" y="252" class="small">Valid pixel</text>',
            '<rect x="880" y="275" width="14" height="14" fill="#232b3b"/>',
            '<text x="900" y="287" class="small">Missing pixel</text>',
            f'<text x="880" y="335" class="large">{fill_percent:.2f}%</text>',
        )
    )
    _save_svg(svg, diagnostic.filename, "validity")


def save_wireframe_image(diagnostic: MapDiagnostic) -> None:
    """Draw every unique Mesh edge in an orthographic top view without interpolation."""
    plot_x, plot_y, plot_width, plot_height = 100, 100, 760, 570
    svg = _svg_start(1100, 760, f"{diagnostic.filename} - 3D Wireframe, Top View")
    svg.append(
        f'<rect x="{plot_x}" y="{plot_y}" width="{plot_width}" height="{plot_height}" fill="#0d1420"/>'
    )

    x_coordinates = diagnostic.mesh.vertices[:, 0]
    y_coordinates = diagnostic.mesh.vertices[:, 1]
    x_min, x_max = float(x_coordinates.min()), float(x_coordinates.max())
    y_min, y_max = float(y_coordinates.min()), float(y_coordinates.max())
    x_span = max(x_max - x_min, np.finfo(np.float64).eps)
    y_span = max(y_max - y_min, np.finfo(np.float64).eps)
    view_aspect = plot_width / plot_height
    data_aspect = x_span / y_span
    if data_aspect > view_aspect:
        visible_y_span = x_span / view_aspect
        y_padding = (visible_y_span - y_span) * 0.5
        y_min -= y_padding
        y_max += y_padding
    else:
        visible_x_span = y_span * view_aspect
        x_padding = (visible_x_span - x_span) * 0.5
        x_min -= x_padding
        x_max += x_padding

    vertices = diagnostic.mesh.vertices
    edge_segments = vertices[diagnostic.edges]
    x0 = plot_x + (edge_segments[:, 0, 0] - x_min) / (x_max - x_min) * plot_width
    x1 = plot_x + (edge_segments[:, 1, 0] - x_min) / (x_max - x_min) * plot_width
    y0 = plot_y + (y_max - edge_segments[:, 0, 1]) / (y_max - y_min) * plot_height
    y1 = plot_y + (y_max - edge_segments[:, 1, 1]) / (y_max - y_min) * plot_height

    commands = (
        f"M{first_x:.2f},{first_y:.2f}L{second_x:.2f},{second_y:.2f}"
        for first_x, first_y, second_x, second_y in zip(x0, y0, x1, y1)
    )
    svg.append(
        f'<path d="{" ".join(commands)}" fill="none" stroke="#73bedc" '
        'stroke-width="0.75" stroke-linecap="butt"/>'
    )
    svg.extend(_svg_axes(plot_x, plot_y, plot_width, plot_height, diagnostic.mesh.map_shape[1], diagnostic.mesh.map_shape[0], "X", "Y"))
    svg.extend(
        (
            '<text x="885" y="145" class="small">Orthographic XY view</text>',
            '<text x="885" y="175" class="small">Mesh coordinates</text>',
            f'<text x="885" y="205" class="small">Edges: {_format_count(diagnostic.edges.shape[0])}</text>',
            f'<text x="885" y="235" class="small">Faces: {_format_count(diagnostic.mesh.face_count)}</text>',
        )
    )
    _save_svg(svg, diagnostic.filename, "wireframe_top")


def format_report(
    diagnostic: MapDiagnostic, expected_vertices: int, expected_faces: int
) -> list[str]:
    """Format numerical statistics and geometry checks as a report section."""
    depth_map = diagnostic.depth_map
    mesh = diagnostic.mesh
    valid_depths = depth_map[diagnostic.valid_mask]
    fill_percent = valid_depths.size * 100.0 / depth_map.size
    bounds = np.column_stack((mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)))
    edge_summary = _distribution_summary(diagnostic.edge_lengths)
    area_summary = _distribution_summary(diagnostic.triangle_areas)
    raw_jump_summary = _distribution_summary(diagnostic.edge_depth_jumps)
    normalized_jump_summary = _distribution_summary(diagnostic.edge_z_jumps)
    horizontal_summary = _difference_summary(diagnostic.horizontal_differences)
    vertical_summary = _difference_summary(diagnostic.vertical_differences)
    edge_fence = edge_summary["upper_fence"]
    area_fence = area_summary["upper_fence"]
    long_edge_count = int(np.count_nonzero(diagnostic.edge_lengths > edge_fence))
    large_area_count = int(np.count_nonzero(diagnostic.triangle_areas > area_fence))
    p95_edge_jump = float(np.percentile(diagnostic.edge_depth_jumps, 95))
    sharp_jump_count = int(np.count_nonzero(diagnostic.edge_depth_jumps > p95_edge_jump))
    map_height, map_width = depth_map.shape
    xy_scale = 1.0 / max(map_width - 1, map_height - 1)
    z_range = float(np.ptp(mesh.vertices[:, 2]))
    xy_ranges = (float(np.ptp(mesh.vertices[:, 0])), float(np.ptp(mesh.vertices[:, 1])))
    xy_max_range = max(xy_ranges)
    z_to_xy_ratio = z_range / xy_max_range if xy_max_range else float("nan")
    expected_match = mesh.vertex_count == expected_vertices and mesh.face_count == expected_faces

    lines = [
        f"## {diagnostic.filename}",
        "",
        f"- Графики: [{diagnostic.filename} Depth Map]({Path(diagnostic.filename).stem}_depth.svg), "
        f"[Validity Mask]({Path(diagnostic.filename).stem}_validity.svg), "
        f"[3D Wireframe Top View]({Path(diagnostic.filename).stem}_wireframe_top.svg).",
        f"- Размер карты: **{map_width} × {map_height}**; значений: **{_format_count(depth_map.size)}**.",
        f"- Ненулевые: **{_format_count(valid_depths.size)} ({fill_percent:.4f}%)**; нулевые: **{_format_count(depth_map.size - valid_depths.size)}**.",
        f"- Глубина (ненулевые): min **{valid_depths.min():.8f}**, max **{valid_depths.max():.8f}**, median **{np.median(valid_depths):.8f}**, mean **{np.mean(valid_depths):.8f}**, std **{np.std(valid_depths):.8f}**.",
        f"- Связные области валидных пикселей (4-связность): **{diagnostic.connected_components}**.",
        f"- Mesh: **{_format_count(mesh.vertex_count)} вершин**, **{_format_count(mesh.face_count)} треугольников**, **{_format_count(mesh.normals.shape[0])} нормалей**; контрольное совпадение: **{expected_match}** (ожидалось {_format_count(expected_vertices)}/{_format_count(expected_faces)}).",
        f"- Диапазон X: `{bounds[0,0]:.8f} … {bounds[0,1]:.8f}`; Y: `{bounds[1,0]:.8f} … {bounds[1,1]:.8f}`; Z: `{bounds[2,0]:.8f} … {bounds[2,1]:.8f}`.",
        f"- Соседние ненулевые по горизонтали: **{_format_count(diagnostic.horizontal_differences.size)}** пар; |Δdepth| median **{horizontal_summary['median']:.8f}**, P95 **{horizontal_summary['p95']:.8f}**.",
        f"- Соседние ненулевые по вертикали: **{_format_count(diagnostic.vertical_differences.size)}** пар; |Δdepth| median **{vertical_summary['median']:.8f}**, P95 **{vertical_summary['p95']:.8f}**.",
        f"- По уникальным рёбрам Mesh: **{_format_count(diagnostic.edges.shape[0])}**; длина 3D median **{edge_summary['median']:.8f}**, P95 **{edge_summary['p95']:.8f}**, P99 **{edge_summary['p99']:.8f}**, max **{edge_summary['max']:.8f}**; выбросов выше Tukey fence **{edge_fence:.8f}**: **{_format_count(long_edge_count)}**.",
        f"- По рёбрам Mesh: исходный |Δdepth| median **{raw_jump_summary['median']:.8f}**, P95 **{raw_jump_summary['p95']:.8f}**, max **{raw_jump_summary['max']:.8f}**; |ΔZ| normalized median **{normalized_jump_summary['median']:.8f}**, P95 **{normalized_jump_summary['p95']:.8f}**, max **{normalized_jump_summary['max']:.8f}**.",
        f"- Соседние по сетке рёбра с |Δdepth| выше P95: **{sharp_jump_count}** (порог **{p95_edge_jump:.8f}**).",
        f"- Площадь треугольника: median **{area_summary['median']:.10g}**, P95 **{area_summary['p95']:.10g}**, P99 **{area_summary['p99']:.10g}**, max **{area_summary['max']:.10g}**; Tukey fence **{area_fence:.10g}**, превышений **{_format_count(large_area_count)}**; нулевых площадей **{np.count_nonzero(diagnostic.triangle_areas == 0)}**.",
        f"- Топологическая локальность: рёбер с шагом по пиксельной сетке больше 1: **{diagnostic.nonlocal_edges}**. Максимальный шаг по сетке: **{diagnostic.edge_grid_steps.max(initial=0)}**.",
        f"- Ссылки на отсутствующие пиксели: **0**; количество вершин совпадает с числом ненулевых измерений: **{mesh.vertex_count == valid_depths.size}**.",
        f"- Нормирование Z: Sxy = **{xy_scale:.10f}**, Sz = **{mesh.z_scale:.10f}**; диапазон Z **{z_range:.8f}**, диапазоны XY **{xy_ranges[0]:.8f} × {xy_ranges[1]:.8f}**; Z-range / max(XY-range) = **{z_to_xy_ratio:.4f}**.",
        "",
        "### Интерпретация",
        "",
        f"- Отверстия в сетке ожидаемо соответствуют нулевым точкам: каждое ненулевое значение стало вершиной, нули не имеют индекса вершины; построитель не соединяет рёбра между несмежными пикселями (нарушений: {diagnostic.nonlocal_edges}).",
        f"- Правило диагоналей создаёт только локальные грани внутри ячейки 2×2. Число граней совпало с контрольным: {mesh.face_count == expected_faces}.",
        f"- Z нормирован на полный диапазон ненулевой глубины до примерно 1 условной единицы; его размах равен {z_range:.4f}, то есть {z_to_xy_ratio:.2f}× размаха большей оси XY. Глобальный масштаб не меняет топологию, но локальные ΔZ влияют на уклон, нормали и выбранную диагональ.",
        f"- Статистические выбросы: {long_edge_count} длинных рёбер и {large_area_count} больших площадей по Tukey fence. Это кандидаты для осмотра, а не сами по себе доказательство ошибки: исходная карта содержит резкие переходы глубины.",
        "",
        "### Наиболее резкие перепады на рёбрах сетки",
        "",
        "| Pixel A (row, col) | Pixel B (row, col) | `|Δdepth|` raw | `|ΔZ|` normalized | 3D edge length |",
        "|---|---|---:|---:|---:|",
    ]
    for edge_index in np.argsort(diagnostic.edge_depth_jumps)[-5:][::-1]:
        first_vertex, second_vertex = diagnostic.edges[edge_index]
        source_rows, source_columns = np.nonzero(diagnostic.valid_mask)
        first_position = (int(source_rows[first_vertex]), int(source_columns[first_vertex]))
        second_position = (int(source_rows[second_vertex]), int(source_columns[second_vertex]))
        lines.append(
            f"| {first_position} | {second_position} | {diagnostic.edge_depth_jumps[edge_index]:.8f} | "
            f"{diagnostic.edge_z_jumps[edge_index]:.8f} | {diagnostic.edge_lengths[edge_index]:.8f} |"
        )
    lines.append("")
    return lines


def _distribution_summary(values: NDArray[np.float64]) -> dict[str, float]:
    """Return common percentiles and Tukey's upper outlier fence."""
    q1, q3 = np.percentile(values, [25, 75])
    return {
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(np.max(values)),
        "upper_fence": float(q3 + 1.5 * (q3 - q1)),
    }


def _difference_summary(values: NDArray[np.float64]) -> dict[str, float]:
    """Return the median and P95 of neighboring absolute depth differences."""
    return {"median": float(np.median(values)), "p95": float(np.percentile(values, 95))}


def _format_count(value: int) -> str:
    """Format an integer with spaces as thousands separators."""
    return f"{value:,}".replace(",", " ")


def _depth_colormap(normalized: NDArray[np.float64]) -> NDArray[np.uint8]:
    """Map normalized depths through a compact blue-green-yellow-red ramp."""
    stops = np.array(
        [
            [0.00, 34, 45, 105],
            [0.25, 27, 125, 170],
            [0.50, 50, 180, 135],
            [0.75, 222, 196, 63],
            [1.00, 226, 84, 45],
        ],
        dtype=np.float64,
    )
    output = np.empty((*normalized.shape, 3), dtype=np.uint8)
    for channel in range(3):
        output[..., channel] = np.interp(
            normalized, stops[:, 0], stops[:, channel + 1]
        ).astype(np.uint8)
    return output


def _qimage_data_url(image: QImage) -> str:
    """Encode a Qt image as an embedded PNG data URL for an SVG plot."""
    byte_array = QByteArray()
    buffer = QBuffer(byte_array)
    if not buffer.open(QIODevice.OpenModeFlag.WriteOnly) or not image.save(buffer, "PNG"):
        raise OSError("Не удалось сериализовать исходное изображение в PNG.")
    buffer.close()
    encoded = base64.b64encode(bytes(byte_array)).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _color_css(rgb: NDArray[np.uint8]) -> str:
    """Format an RGB triplet as a CSS hexadecimal color."""
    return f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}"


def _svg_start(width: int, height: int, title: str) -> list[str]:
    """Start a standalone SVG plot with basic browser-independent styling."""
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#263244}.small{font-size:13px}.large{font-size:22px;font-weight:bold}</style>',
        f'<text x="550" y="52" text-anchor="middle" font-size="22" font-weight="600">{title}</text>',
    ]


def _svg_axes(
    left: int,
    top: int,
    plot_width: int,
    plot_height: int,
    source_width: int,
    source_height: int,
    x_label: str,
    y_label: str,
) -> list[str]:
    """Return SVG elements for a source-pixel frame, ticks, and axis labels."""
    elements = [
        f'<rect x="{left}" y="{top}" width="{plot_width}" height="{plot_height}" fill="none" stroke="#475569" stroke-width="1"/>'
    ]
    for tick in np.linspace(0, source_width - 1, 5, dtype=int):
        x = left + int(round((int(tick) / max(source_width - 1, 1)) * plot_width))
        elements.extend(
            (
                f'<line x1="{x}" y1="{top + plot_height}" x2="{x}" y2="{top + plot_height + 6}" stroke="#475569"/>',
                f'<text x="{x}" y="{top + plot_height + 24}" text-anchor="middle" class="small">{int(tick)}</text>',
            )
        )
    for tick in np.linspace(0, source_height - 1, 5, dtype=int):
        y = top + int(round((int(tick) / max(source_height - 1, 1)) * plot_height))
        elements.extend(
            (
                f'<line x1="{left - 6}" y1="{y}" x2="{left}" y2="{y}" stroke="#475569"/>',
                f'<text x="{left - 12}" y="{y + 4}" text-anchor="end" class="small">{int(tick)}</text>',
            )
        )
    elements.append(
        f'<text x="{left + plot_width / 2:.1f}" y="{top + plot_height + 52}" text-anchor="middle" class="small">{x_label}</text>'
    )
    elements.append(
        f'<text x="26" y="{top + plot_height / 2:.1f}" text-anchor="middle" class="small" transform="rotate(-90 26 {top + plot_height / 2:.1f})">{y_label}</text>'
    )
    return elements


def _save_svg(elements: list[str], filename: str, suffix: str) -> None:
    """Save one standalone SVG diagnostic using a predictable filename."""
    stem = Path(filename).stem
    output_path = OUTPUT_DIRECTORY / f"{stem}_{suffix}.svg"
    output_path.write_text("\n".join((*elements, "</svg>", "")), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
