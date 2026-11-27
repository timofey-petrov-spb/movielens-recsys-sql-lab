import unittest

import numpy as np
import pandas as pd

from train import CohortRanking, split_by_timestamp


class RankingTests(unittest.TestCase):
    def test_ndcg_keeps_rating_seconds_separate_and_uses_item_id_for_ties(self):
        ratings = pd.DataFrame(
            {
                "user_id": [1, 1, 1, 2, 1, 2, 1],
                "item_id": [4, 3, 1, 8, 2, 7, 5],
                "timestamp": [11, 10, 10, 8, 11, 8, 12],
                "rating": [5, 5, 1, 3, 2, 1, 4],
            }
        )
        scores = np.array([0.9, 0.5, 0.5, 0.2, 0.1, 0.3, 1.0])
        ranking = CohortRanking(ratings)

        # At second 10 a tie places the lower-ID negative first.
        # At second 11 the positive already has the higher score.
        np.testing.assert_allclose(ranking.ndcg_by_group(scores), [1 / np.log2(3), 1.0])
        self.assertEqual(ranking.coverage["eligible_groups"], 2)
        self.assertEqual(ranking.coverage["eligible_users"], 1)
        self.assertEqual(ranking.coverage["groups_positive_only"], 1)
        self.assertEqual(ranking.coverage["groups_negative_only"], 1)

    def test_same_second_never_crosses_a_cutoff(self):
        times = list(range(14)) + [14, 14, 14, 15, 15, 16]
        splits = split_by_timestamp(pd.DataFrame({"timestamp": list(reversed(times))}))

        self.assertEqual(len(splits["train"]), 14)
        self.assertEqual(splits["validation"]["timestamp"].tolist(), [14, 14, 14])
        self.assertEqual(set(splits["test"]["timestamp"]), {15, 16})
        self.assertEqual(len(splits["test"]), 3)


if __name__ == "__main__":
    unittest.main()
