"""Convert this project's VRML 1.0 exports to Blender-friendly VRML 2.0."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import re


class VRMLConversionError(ValueError):
    """Raised when a VRML file does not match the supported mesh structure."""


@dataclass(frozen=True, slots=True)
class ConversionReport:
    """Describe counts and paths for one completed conversion."""

    input_path: Path
    output_path: Path
    vertex_count: int
    triangle_count: int
    normal_count: int


@dataclass(frozen=True, slots=True)
class _MeshData:
    """Numeric lexemes and indices extracted from the project's VRML export."""

    coordinates: tuple[str, ...]
    normals: tuple[str, ...]
    coord_indices: tuple[int, ...]
    normal_indices: tuple[int, ...]
    ambient_color: tuple[str, str, str]
    diffuse_color: tuple[str, str, str]
    specular_color: tuple[str, str, str]
    shininess: str
    counterclockwise: bool

    @property
    def vertex_count(self) -> int:
        """Return the number of coordinate triples."""
        return len(self.coordinates) // 3

    @property
    def normal_count(self) -> int:
        """Return the number of normal triples."""
        return len(self.normals) // 3

    @property
    def triangle_count(self) -> int:
        """Return the number of -1-delimited triangular faces."""
        return len(self.coord_indices) // 4


_TOKEN_PATTERN = re.compile(
    r'(?P<comment>\#[^\r\n]*)|(?P<string>"(?:\\.|[^"\\])*")|(?P<token>[{}\[\],]|[^\s{}\[\],#]+)'
)


def convert_vrml1_to_vrml2(
    input_path: str | Path, output_path: str | Path
) -> ConversionReport:
    """Convert one exported VRML 1.0 mesh to VRML 2.0 without changing geometry.

    The parser handles nested node braces and array brackets. It accepts the
    Separator/Material/ShapeHints/Coordinate3/Normal/IndexedFaceSet structure
    emitted by this project's VRML 1.0 exporter.

    Args:
        input_path: Source VRML 1.0 ASCII file.
        output_path: Destination VRML 2.0 ``.wrl`` file.

    Returns:
        Counts and paths for the converted model.

    Raises:
        VRMLConversionError: If the version, scene structure, or mesh data is
            unsupported or invalid.
        OSError: If the input cannot be read or output cannot be written.
    """
    source = Path(input_path)
    destination = Path(output_path)
    try:
        source_text = source.read_text(encoding="ascii")
    except (OSError, UnicodeError) as error:
        raise OSError(f"Не удалось прочитать VRML 1.0 «{source}»: {error}") from error

    mesh = _parse_vrml1(source_text)
    vrml2_text = _serialize_vrml2(mesh)
    converted_mesh = _parse_vrml2(vrml2_text)
    _verify_conversion(mesh, converted_mesh)

    try:
        destination.write_text(vrml2_text, encoding="utf-8", newline="\n")
    except (OSError, UnicodeError) as error:
        raise OSError(f"Не удалось записать VRML 2.0 «{destination}»: {error}") from error

    return ConversionReport(
        input_path=source,
        output_path=destination,
        vertex_count=mesh.vertex_count,
        triangle_count=mesh.triangle_count,
        normal_count=mesh.normal_count,
    )


def _tokenize_vrml(text: str) -> list[str]:
    """Lex tokens; nested structure is parsed separately using balanced groups."""
    tokens: list[str] = []
    position = 0
    for match in _TOKEN_PATTERN.finditer(text):
        if text[position : match.start()].strip():
            raise VRMLConversionError(f"Неожиданный символ в позиции {position}.")
        position = match.end()
        if match.lastgroup == "token" and match.group() != ",":
            tokens.append(match.group())
    if text[position:].strip():
        raise VRMLConversionError(f"Неожиданный символ в позиции {position}.")
    return tokens


def _consume_group(tokens: list[str], start: int) -> tuple[list[str], int]:
    """Return the contents and end offset of a balanced brace or bracket group."""
    if start >= len(tokens) or tokens[start] not in ("{", "["):
        raise VRMLConversionError("Ожидалась открывающая скобка VRML-группы.")
    matching = {"{": "}", "[": "]"}
    stack = [matching[tokens[start]]]
    cursor = start + 1
    while cursor < len(tokens):
        token = tokens[cursor]
        if token in matching:
            stack.append(matching[token])
        elif token in ("}", "]"):
            if not stack or token != stack[-1]:
                raise VRMLConversionError(f"Несогласованные скобки: {token}.")
            stack.pop()
            if not stack:
                return tokens[start + 1 : cursor], cursor + 1
        cursor += 1
    raise VRMLConversionError("Не закрыта группа VRML.")


def _consume_node(tokens: list[str], start: int) -> tuple[str, list[str], int]:
    """Read a node name followed by its balanced brace group."""
    if start + 1 >= len(tokens) or tokens[start + 1] != "{":
        raise VRMLConversionError("Ожидался узел VRML с блоком в фигурных скобках.")
    body, end = _consume_group(tokens, start + 1)
    return tokens[start], body, end


def _direct_nodes(tokens: list[str]) -> dict[str, tuple[tuple[str, ...], ...]]:
    """Collect direct child nodes, skipping their nested contents safely."""
    nodes: dict[str, list[tuple[str, ...]]] = {}
    cursor = 0
    while cursor < len(tokens):
        name, body, cursor = _consume_node(tokens, cursor)
        nodes.setdefault(name, []).append(tuple(body))
    return {name: tuple(bodies) for name, bodies in nodes.items()}


def _find_field(tokens: list[str], field_name: str) -> int:
    """Find a known field token in a node body.

    Field names used by this converter are unique in each supported node's
    schema. The enclosing node and all nested brackets are parsed separately.
    """
    try:
        return tokens.index(field_name)
    except ValueError as error:
        raise VRMLConversionError(f"В VRML отсутствует обязательное поле {field_name}.") from error


def _read_array(tokens: list[str], field_name: str) -> tuple[str, ...]:
    """Read a flat array field while validating balanced nested syntax."""
    field_index = _find_field(tokens, field_name)
    array_start = field_index + 1
    if array_start >= len(tokens) or tokens[array_start] != "[":
        raise VRMLConversionError(f"Поле {field_name} должно содержать массив в квадратных скобках.")
    values, _ = _consume_group(tokens, array_start)
    if any(token in ("{", "}", "[", "]") for token in values):
        raise VRMLConversionError(f"В массиве {field_name} обнаружена вложенная структура.")
    return tuple(values)


def _read_scalar_values(tokens: list[str], field_name: str, count: int) -> tuple[str, ...]:
    """Read a fixed number of scalar values from a direct node field."""
    field_index = _find_field(tokens, field_name)
    values = tokens[field_index + 1 : field_index + 1 + count]
    if len(values) != count or any(value in ("{", "}", "[", "]") for value in values):
        raise VRMLConversionError(f"Поле {field_name} должно содержать {count} числовых значений.")
    for value in values:
        _finite_float(value, field_name)
    return tuple(values)


def _finite_float(value: str, field_name: str) -> float:
    """Parse and validate one finite floating-point token."""
    try:
        number = float(value)
    except ValueError as error:
        raise VRMLConversionError(f"Поле {field_name} содержит нечисловое значение {value!r}.") from error
    if not math.isfinite(number):
        raise VRMLConversionError(f"Поле {field_name} содержит NaN или Inf.")
    return number


def _parse_index_array(values: tuple[str, ...], field_name: str) -> tuple[int, ...]:
    """Validate -1-separated triangles and return their integer indices."""
    indices: list[int] = []
    current_face: list[int] = []
    for value in values:
        try:
            index = int(value)
        except ValueError as error:
            raise VRMLConversionError(f"Индекс в {field_name} не является целым числом: {value!r}.") from error
        if index == -1:
            if len(current_face) != 3:
                raise VRMLConversionError(f"Поле {field_name} должно содержать только треугольники.")
            current_face.clear()
        elif index < 0:
            raise VRMLConversionError(f"Недопустимый индекс {index} в {field_name}.")
        else:
            current_face.append(index)
            if len(current_face) > 3:
                raise VRMLConversionError(f"Поле {field_name} должно содержать только треугольники.")
        indices.append(index)
    if current_face:
        raise VRMLConversionError(f"Последняя грань в {field_name} не завершена индексом -1.")
    if not indices:
        raise VRMLConversionError(f"Поле {field_name} не должно быть пустым.")
    return tuple(indices)


def _node_field(tokens: list[str], field: str, expected_type: str) -> list[str]:
    """Read a node-valued field, such as ``coord Coordinate { ... }``."""
    field_index = _find_field(tokens, field)
    node_start = field_index + 1
    name, body, _ = _consume_node(tokens, node_start)
    if name != expected_type:
        raise VRMLConversionError(f"Поле {field} должно содержать узел {expected_type}, получен {name}.")
    return body


def _parse_vrml1(text: str) -> _MeshData:
    """Parse the exact nested node layout emitted by ``export_vrml``."""
    first_line = text.splitlines()[0].strip() if text.splitlines() else ""
    if first_line != "#VRML V1.0 ascii":
        raise VRMLConversionError("Ожидался заголовок #VRML V1.0 ascii.")
    tokens = _tokenize_vrml(text)
    if not tokens:
        raise VRMLConversionError("VRML-файл не содержит сцену.")
    root_name, root_body, root_end = _consume_node(tokens, 0)
    if root_name != "Separator" or root_end != len(tokens):
        raise VRMLConversionError("Ожидался единственный корневой узел Separator.")
    root_nodes = _direct_nodes(root_body)

    def required_node(name: str) -> list[str]:
        matches = root_nodes.get(name, ())
        if len(matches) != 1:
            raise VRMLConversionError(f"В Separator должен быть ровно один узел {name}.")
        return list(matches[0])

    material = required_node("Material")
    hints = required_node("ShapeHints")
    coordinate3 = required_node("Coordinate3")
    normal = required_node("Normal")
    normal_binding = required_node("NormalBinding")
    indexed_faces = required_node("IndexedFaceSet")

    binding_index = _find_field(normal_binding, "value")
    if normal_binding[binding_index + 1 : binding_index + 2] != ["PER_VERTEX_INDEXED"]:
        raise VRMLConversionError("Поддерживается только NormalBinding PER_VERTEX_INDEXED.")
    ordering_index = _find_field(hints, "vertexOrdering")
    ordering = hints[ordering_index + 1] if ordering_index + 1 < len(hints) else ""
    if ordering not in ("COUNTERCLOCKWISE", "CLOCKWISE"):
        raise VRMLConversionError("ShapeHints должен задавать CLOCKWISE или COUNTERCLOCKWISE.")

    coordinates = _read_array(coordinate3, "point")
    normals = _read_array(normal, "vector")
    if not coordinates or len(coordinates) % 3:
        raise VRMLConversionError("Coordinate3.point должен содержать непустые тройки координат.")
    if not normals or len(normals) % 3:
        raise VRMLConversionError("Normal.vector должен содержать непустые тройки нормалей.")
    for value in coordinates:
        _finite_float(value, "Coordinate3.point")
    for value in normals:
        _finite_float(value, "Normal.vector")

    coord_indices = _parse_index_array(_read_array(indexed_faces, "coordIndex"), "coordIndex")
    normal_indices = _parse_index_array(_read_array(indexed_faces, "normalIndex"), "normalIndex")
    vertex_count = len(coordinates) // 3
    normal_count = len(normals) // 3
    for index in coord_indices:
        if index >= 0 and index >= vertex_count:
            raise VRMLConversionError(f"coordIndex {index} выходит за пределы массива координат.")
    for index in normal_indices:
        if index >= 0 and index >= normal_count:
            raise VRMLConversionError(f"normalIndex {index} выходит за пределы массива нормалей.")
    if len(coord_indices) != len(normal_indices):
        raise VRMLConversionError("coordIndex и normalIndex должны иметь одинаковую структуру.")

    return _MeshData(
        coordinates=coordinates,
        normals=normals,
        coord_indices=coord_indices,
        normal_indices=normal_indices,
        ambient_color=_read_scalar_values(material, "ambientColor", 3),  # type: ignore[arg-type]
        diffuse_color=_read_scalar_values(material, "diffuseColor", 3),  # type: ignore[arg-type]
        specular_color=_read_scalar_values(material, "specularColor", 3),  # type: ignore[arg-type]
        shininess=_read_scalar_values(material, "shininess", 1)[0],
        counterclockwise=ordering == "COUNTERCLOCKWISE",
    )


def _format_triples(values: tuple[str, ...]) -> list[str]:
    """Format flat value tokens as comma-terminated three-component rows."""
    return ["      " + " ".join(values[index : index + 3]) + "," for index in range(0, len(values), 3)]


def _format_indices(indices: tuple[int, ...]) -> list[str]:
    """Format each triangle as a VRML -1-terminated row."""
    return [
        f"      {indices[index]} {indices[index + 1]} {indices[index + 2]} -1,"
        for index in range(0, len(indices), 4)
    ]


def _serialize_vrml2(mesh: _MeshData) -> str:
    """Write parsed arrays as VRML 2.0 nodes, preserving scalar lexemes."""
    ambient = tuple(_finite_float(value, "ambientColor") for value in mesh.ambient_color)
    ambient_intensity = 0.2126 * ambient[0] + 0.7152 * ambient[1] + 0.0722 * ambient[2]
    lines = [
        "#VRML V2.0 utf8",
        "# Converted from DepthMapConverter VRML 1.0 output",
        "Shape {",
        "  appearance Appearance {",
        "    material Material {",
        f"      ambientIntensity {format(ambient_intensity, '.17g')}",
        f"      diffuseColor {' '.join(mesh.diffuse_color)}",
        f"      specularColor {' '.join(mesh.specular_color)}",
        f"      shininess {mesh.shininess}",
        "    }",
        "  }",
        "  geometry IndexedFaceSet {",
        f"    ccw {'TRUE' if mesh.counterclockwise else 'FALSE'}",
        "    solid FALSE",
        "    convex TRUE",
        "    coord Coordinate {",
        "      point [",
    ]
    lines.extend(_format_triples(mesh.coordinates))
    lines.extend(("      ]", "    }", "    normal Normal {", "      vector ["))
    lines.extend(_format_triples(mesh.normals))
    lines.extend(("      ]", "    }", "    normalPerVertex TRUE", "    coordIndex ["))
    lines.extend(_format_indices(mesh.coord_indices))
    lines.extend(("    ]", "    normalIndex ["))
    lines.extend(_format_indices(mesh.normal_indices))
    lines.extend(("    ]", "  }", "}", ""))
    return "\n".join(lines)


def _parse_vrml2(text: str) -> _MeshData:
    """Parse our generated VRML 2.0 to independently verify resulting counts."""
    first_line = text.splitlines()[0].strip() if text.splitlines() else ""
    if first_line != "#VRML V2.0 utf8":
        raise VRMLConversionError("Ожидался заголовок #VRML V2.0 utf8.")
    tokens = _tokenize_vrml(text)
    root_name, root_body, root_end = _consume_node(tokens, 0)
    if root_name != "Shape" or root_end != len(tokens):
        raise VRMLConversionError("Результат должен содержать один корневой узел Shape.")
    geometry = _node_field(root_body, "geometry", "IndexedFaceSet")
    coordinate = _node_field(geometry, "coord", "Coordinate")
    normal = _node_field(geometry, "normal", "Normal")
    coordinates = _read_array(coordinate, "point")
    normals = _read_array(normal, "vector")
    coord_indices = _parse_index_array(_read_array(geometry, "coordIndex"), "coordIndex")
    normal_indices = _parse_index_array(_read_array(geometry, "normalIndex"), "normalIndex")
    return _MeshData(
        coordinates=coordinates,
        normals=normals,
        coord_indices=coord_indices,
        normal_indices=normal_indices,
        ambient_color=("0", "0", "0"),
        diffuse_color=("0", "0", "0"),
        specular_color=("0", "0", "0"),
        shininess="0",
        counterclockwise=True,
    )


def _verify_conversion(source: _MeshData, converted: _MeshData) -> None:
    """Require exact geometry-token preservation and matching mesh counts."""
    if source.vertex_count != converted.vertex_count:
        raise VRMLConversionError("Количество вершин изменилось при преобразовании.")
    if source.triangle_count != converted.triangle_count:
        raise VRMLConversionError("Количество треугольников изменилось при преобразовании.")
    if source.normal_count != converted.normal_count:
        raise VRMLConversionError("Количество нормалей изменилось при преобразовании.")
    if source.coordinates != converted.coordinates:
        raise VRMLConversionError("Координаты изменились при преобразовании.")
    if source.normals != converted.normals:
        raise VRMLConversionError("Нормали изменились при преобразовании.")
    if source.coord_indices != converted.coord_indices:
        raise VRMLConversionError("Индексы граней изменились при преобразовании.")
    if source.normal_indices != converted.normal_indices:
        raise VRMLConversionError("Индексы нормалей изменились при преобразовании.")


def _default_conversions(project_root: Path) -> tuple[tuple[Path, Path], ...]:
    """Return paths for the project's two provided VRML 1.0 exports."""
    output_directory = project_root / "output"
    return tuple(
        (
            output_directory / f"{stem}.vrml",
            output_directory / f"{stem}_blender.wrl",
        )
        for stem in ("DepthMap_Test", "DepthMap_12")
    )


def main() -> int:
    """Convert both default models or one explicitly supplied input/output pair."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="optional pair: input.vrml output.wrl")
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[1]
    if len(args.paths) == 0:
        conversions = _default_conversions(project_root)
    elif len(args.paths) == 2:
        conversions = ((Path(args.paths[0]), Path(args.paths[1])),)
    else:
        parser.error("укажите либо ни одного пути, либо пару input.vrml output.wrl")
    try:
        for input_path, output_path in conversions:
            report = convert_vrml1_to_vrml2(input_path, output_path)
            print(
                f"{report.input_path.name} -> {report.output_path.name}: "
                f"{report.vertex_count:,} вершин, {report.triangle_count:,} треугольников, "
                f"{report.normal_count:,} нормалей"
            )
    except (OSError, VRMLConversionError) as error:
        parser.exit(1, f"Ошибка конвертации: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
