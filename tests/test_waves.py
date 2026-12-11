import unittest

import numpy as np

from build_map import YEARS, find_waves, wave_change


class WaveTests(unittest.TestCase):
    def test_new_cluster_has_no_earlier_papers(self):
        result = wave_change([0, 0, 0, 6], [100] * 4)
        self.assertEqual(result["trend"], "new")
        self.assertIsNone(result["growth"])

    def test_existing_cluster_can_grow(self):
        result = wave_change([2, 2, 2, 20], [100] * 4)
        self.assertEqual(result["trend"], "growing")
        self.assertEqual(result["growth"], 10)

    def test_conference_growth_alone_does_not_qualify(self):
        self.assertIsNone(wave_change([10, 10, 10, 20], [100, 100, 100, 200]))

    def test_flat_cooling_small_and_noisy_clusters_are_excluded(self):
        for counts in ([10, 10, 10, 10], [20, 20, 20, 6], [0, 0, 0, 5], [3, 3, 3, 6]):
            with self.subTest(counts=counts):
                self.assertIsNone(wave_change(counts, [100] * 4))

    def test_joint_clusters_preserve_years_topics_and_current_members(self):
        vectors, years, topics = [], [], []
        groups = [(0, 0, [0, 0, 0, 8]), (0, 1, [3, 3, 3, 20]),
                  (0, 2, [10, 10, 10, 10]), (1, 0, [0, 0, 0, 7])]
        for topic, axis, counts in groups:
            for year, count in zip(YEARS, counts):
                vectors.extend([np.eye(3)[axis]] * count)
                years.extend([year] * count)
                topics.extend([topic] * count)
        years, topics = np.array(years), np.array(topics)
        waves = find_waves(np.array(vectors), years, topics, dict.fromkeys(YEARS, 100))
        self.assertEqual(len(waves), 3)
        self.assertEqual(sorted(w["n_by_year"][-1] for w in waves), [7, 8, 20])
        for wave in waves:
            self.assertTrue(np.all(years[wave["rows"]] == 2026))
            self.assertTrue(np.all(topics[wave["rows"]] == wave["topic"]))
            self.assertEqual(len(wave["rows"]), wave["n_by_year"][-1])
        self.assertEqual(sum(w["trend"] == "growing" for w in waves), 1)

    def test_empty_input(self):
        self.assertEqual(find_waves(np.empty((0, 3)), np.array([]), np.array([]),
                                    dict.fromkeys(YEARS, 100)), [])


if __name__ == "__main__":
    unittest.main()
