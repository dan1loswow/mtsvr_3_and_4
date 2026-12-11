import struct
import tempfile
import unittest
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.depth_map_reader import read_depth_map
from src.mesh_builder import build_mesh
from src.normals_calculator import calculate_normals
from src.lighting_models import shade
from src.mesh_exporter import export_mesh
from src.renderer import render
from src.renderer import _normalize_rows
from src.config_manager import load_config


class PipelineTests(unittest.TestCase):
    def test_depth_reader_checks_payload(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "map.dat"
            path.write_bytes(struct.pack("<ii4d", 2, 2, 1, 2, 3, 4))
            np.testing.assert_array_equal(read_depth_map(path), [[1, 2], [3, 4]])
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError): read_depth_map(path)

    def test_variant_header_uses_two_little_endian_doubles(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "variant.dat"
            path.write_bytes(struct.pack("<dd4d", 2.0, 2.0, 1.25, 0.0, 3.5, 4.0))
            depth = read_depth_map(path, "<dd", "little")
            self.assertEqual(depth.shape, (2, 2))
            self.assertEqual(np.count_nonzero(depth == 0), 1)
            self.assertEqual(len(build_mesh(depth).vertices), 3)

    def test_mesh_normals_and_hole(self):
        mesh = build_mesh(np.array([[1., 1., 1.], [1., 0., 1.], [1., 1., 1.]]))
        self.assertEqual(len(mesh.vertices), 8)
        self.assertEqual(len(mesh.faces), 0)  # all cells touch the missing sample
        plane = build_mesh(np.ones((3, 3)))
        self.assertEqual((len(plane.vertices), len(plane.faces)), (9, 8))
        fn, vn = calculate_normals(plane.vertices, plane.faces)
        self.assertTrue(np.isfinite(vn).all())
        np.testing.assert_allclose(np.linalg.norm(fn, axis=1), 1)

    def test_lambert_expected_values(self):
        n = np.array([[0., 0., 1.]])
        direct = shade(n, [0, 0, 1], [0, 0, 1], "lambert", {"kd": 0.8}, ambient=0)
        grazing = shade(n, [np.sqrt(3)/2, 0, 0.5], [0, 0, 1], "lambert", {"kd": 0.8}, ambient=0)
        back = shade(n, [0, 0, -1], [0, 0, 1], "lambert", {"kd": 0.8}, ambient=0)
        np.testing.assert_allclose(direct, [0.8])
        np.testing.assert_allclose(grazing, [0.4])
        np.testing.assert_allclose(back, [0.0])

    def test_blinn_phong_gates_specular_and_handles_zero_half_vector(self):
        n = np.array([[0., 0., 1.]])
        mat = {"kd": 0.0, "ks": 0.6, "shininess": 16}
        front = shade(n, [0, 0, 1], [0, 0, 1], "blinn_phong", mat, ambient=0)
        back = shade(n, [1, 0, -1], [0, 0, 1], "blinn_phong", mat, ambient=0)
        opposite = shade(n, [0, 0, -1], [0, 0, 1], "blinn_phong", mat, ambient=0)
        np.testing.assert_allclose(front, [0.6])
        np.testing.assert_allclose(back, [0.0])
        np.testing.assert_allclose(opposite, [0.0])
        self.assertTrue(np.isfinite(np.concatenate((front, back, opposite))).all())

    def test_oren_nayar_uses_sin_alpha_and_rho_over_pi(self):
        # theta_i=30°, theta_r=60°, same azimuth: alpha=60°, beta=30°.
        n = np.array([[0., 0., 1.]])
        light = [0.5, 0., np.sqrt(3)/2]
        view = [np.sqrt(3)/2, 0., 0.5]
        sigma = np.deg2rad(25.0)
        a = 1 - 0.5 * sigma**2 / (sigma**2 + 0.33)
        b = 0.45 * sigma**2 / (sigma**2 + 0.09)
        expected = 0.7 / np.pi * np.cos(np.deg2rad(30)) * (
            a + b * np.sin(np.deg2rad(60)) * np.tan(np.deg2rad(30))
        )
        actual = shade(n, light, view, "oren_nayar", {"kd": 0.7, "roughness_degrees": 25}, intensity=1, ambient=0)
        np.testing.assert_allclose(actual, [expected], rtol=1e-12, atol=1e-12)

        # sigma=0 removes B and must reduce to the normalized Lambert BRDF term.
        smooth = shade(n, light, view, "oren_nayar", {"kd": 0.7, "roughness_degrees": 0}, ambient=0)
        np.testing.assert_allclose(smooth, [0.7 / np.pi * np.cos(np.deg2rad(30))])

    def test_oren_nayar_boundaries_are_finite_nonnegative(self):
        normals = np.array([[0., 0., 1.], [0., 0., 1.], [0., 0., 0.]])
        value = shade(normals, [1., 0., 0.], [0., 1., 0.], "oren_nayar",
                      {"kd": 1.0, "roughness_degrees": 90}, intensity=1, ambient=0)
        self.assertTrue(np.isfinite(value).all())
        self.assertTrue(np.all(value >= 0))

    def test_renderer_uses_calculated_vertex_normals(self):
        mesh = build_mesh(np.ones((2, 2)))
        config = {"rendering": {"width": 32, "height": 32, "scale": 10, "background_color": [255]*3,
                                "surface_color": [200]*3},
                  "camera": {"position": [0.5, -0.5, 10], "target": [0.5, -0.5, 0], "projection": "orthographic"},
                  "light": {"direction": [0, 0, 1]},
                  "reflection_model": {"type": "lambert", "materials": {"lambert": {"kd": 1}}},
                  "lighting": {"ambient": 0}}
        supplied_vertices = np.tile([1., 0., 0.], (len(mesh.vertices), 1))
        supplied_faces = np.zeros((len(mesh.faces), 3))
        with patch("src.renderer.calculate_normals", return_value=(supplied_faces, supplied_vertices)) as calc:
            image = np.asarray(render(mesh, config))
        calc.assert_called_once()
        # If renderer recomputes equal-weight face normals, this center is lit;
        # the supplied +X normals are perpendicular to +Z light and render black.
        np.testing.assert_array_equal(image[16, 16], [0, 0, 0])

    def test_interpolated_normal_normalization_handles_zero_and_nonfinite(self):
        values = _normalize_rows(np.array([[2., 0., 0.], [0., 0., 0.], [np.nan, 1., 0.]]))
        np.testing.assert_allclose(values[0], [1., 0., 0.])
        np.testing.assert_array_equal(values[1:], [[0., 0., 0.], [0., 0., 0.]])
        self.assertTrue(np.isfinite(values).all())

    def test_exports_and_bmp(self):
        mesh = build_mesh(np.ones((4, 4)))
        config = {"rendering": {"width": 64, "height": 64, "scale": 12, "background_color": [255]*3},
                  "camera": {"position": [1.5, -1.5, 20], "target": [1.5, -1.5, 0], "projection": "orthographic"},
                  "light": {"direction": [0, 0, 1]}, "reflection_model": {"type": "lambert", "materials": {}}, "lighting": {}}
        with tempfile.TemporaryDirectory() as temp:
            for fmt in ("obj", "stl", "ply"):
                path = Path(temp) / f"model.{fmt}"
                export_mesh(mesh, path, fmt)
                self.assertGreater(path.stat().st_size, 100)
                content = path.read_text(encoding="ascii")
                if fmt == "obj":
                    self.assertEqual(sum(line.startswith("v ") for line in content.splitlines()), 16)
                    self.assertEqual(sum(line.startswith("f ") for line in content.splitlines()), 18)
                elif fmt == "ply":
                    self.assertIn("element face 18", content)
                else:
                    self.assertEqual(content.count(" facet normal "), 18)
            bmp = Path(temp) / "image.bmp"
            render(mesh, config, output_path=bmp)
            with Image.open(bmp) as image:
                self.assertEqual(image.format, "BMP")
                self.assertEqual(image.size, (64, 64))

    def test_json_configuration(self):
        config = {key: {} for key in ("input", "output", "light", "camera", "rendering")}
        config["reflection_model"] = {"type": "oren_nayar"}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            self.assertEqual(load_config(path)["reflection_model"]["type"], "oren_nayar")
            config["reflection_model"]["type"] = "invalid"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaises(ValueError): load_config(path)


if __name__ == "__main__": unittest.main()
