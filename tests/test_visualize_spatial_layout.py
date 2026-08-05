import unittest
import numpy as np

from scripts.visualize_spatial import (
    build_dataset_output_dir,
    build_output_basename,
    load_generic_spring_coords,
)


class VisualizeSpatialLayoutTests(unittest.TestCase):
    def test_build_dataset_output_dir_nests_under_dataset_folder(self):
        out = build_dataset_output_dir("/tmp/spatial_viz", "opsd-wind")
        self.assertEqual(out, "/tmp/spatial_viz/opsd-wind")

    def test_build_output_basename_uses_plain_name_for_none_basemap(self):
        self.assertEqual(build_output_basename("spatial_graph", "sdwpf", "none"), "spatial_graph_sdwpf.png")

    def test_build_output_basename_appends_basemap_when_present(self):
        self.assertEqual(build_output_basename("node_degree", "metr-la", "osm"), "node_degree_metr-la_osm.png")

    def test_generic_spring_coords_matches_node_count(self):
        adj = np.array(
            [
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
            ]
        )
        coords, node_ids, title, is_geo = load_generic_spring_coords("toy", adj)
        self.assertEqual(coords.shape, (3, 2))
        self.assertEqual(len(node_ids), 3)
        self.assertFalse(is_geo)
        self.assertIn("toy", title.lower())


if __name__ == "__main__":
    unittest.main()
