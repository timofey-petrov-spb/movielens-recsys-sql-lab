import sqlite3
import unittest
from datetime import UTC, datetime

from data import SCHEMA
from lab import read_queries


def timestamp(value):
    return int(datetime.fromisoformat(value).replace(tzinfo=UTC).timestamp())


class AnalyticsSqlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.queries = read_queries()

    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        movies = [(10, "A|B"), (20, "B"), (30, "A"), (40, "C")]
        self.db.executemany("INSERT INTO movies VALUES (?, ?)", movies)
        self.db.executemany(
            "INSERT INTO movie_genres VALUES (?, ?)",
            [(item, genre) for item, genres in movies for genre in genres.split("|")],
        )
        self.cutoffs = {"validation_start": timestamp("2021-01-31"), "test_start": timestamp("2021-02-01")}

    def load_ratings(self, ratings):
        self.db.executemany(
            "INSERT INTO ratings VALUES (?, ?, ?, ?)",
            [(user, item, rating, timestamp(date)) for user, item, rating, date in ratings],
        )

    def query(self, name):
        return self.db.execute(self.queries[name], self.cutoffs).fetchall()

    def test_cutoffs_keep_peers_together_and_freeze_catalog_history(self):
        self.load_ratings([
            (1, 10, 5, "2021-01-01"),
            (2, 20, 2, "2021-01-01"),
            (1, 20, 4, "2021-01-31"),
            (2, 10, 3, "2021-01-31"),
            (1, 30, 4, "2021-02-01"),
            (2, 40, 1, "2021-02-01"),
            (3, 10, 5, "2021-02-02"),
            (4, 30, 1, "2021-02-03"),
        ])

        splits = self.query("split_summary")
        self.assertEqual(
            [(r["split"], r["ratings"], r["positive_ratings"]) for r in splits],
            [("train", 2, 1), ("validation", 2, 1), ("test", 4, 2)],
        )
        months = self.query("monthly_rating_activity")
        self.assertEqual(
            [(r["month_start_utc"], r["user_segment"], r["ratings"], r["active_users"]) for r in months],
            [
                ("2021-01-01", "first_rating_month", 4, 2),
                ("2021-02-01", "first_rating_month", 2, 2),
                ("2021-02-01", "returning", 2, 2),
            ],
        )
        self.assertEqual([r["fully_observed_month"] for r in months], [1, 0, 0])

        history = self.query("test_item_history")
        self.assertEqual(
            [(r["history_bucket"], r["rated_movies"], r["test_ratings"]) for r in history],
            [("0", 2, 3), ("1-9", 1, 1), ("10-99", 0, 0), ("100+", 0, 0)],
        )
        concentration = self.query("test_popularity_concentration")
        # The two historically rated movies tie. ID 10 enters the fixed head.
        self.assertEqual([r["head_rating_share"] for r in concentration], [0.5, 0.25])

        genre = {r["genre"]: r for r in self.query("genre_rating_shift")}
        self.assertEqual([genre[tag]["pretest_rating_weight"] for tag in "ABC"], [1, 3, 0])
        self.assertEqual([genre[tag]["test_rating_weight"] for tag in "ABC"], [2.5, 0.5, 1])
        self.assertAlmostEqual(sum(r["pretest_share"] for r in genre.values()), 1)
        self.assertAlmostEqual(sum(r["test_share"] for r in genre.values()), 1)

    def test_weekly_retention_uses_complete_calendar_weeks_and_minimum_cohort(self):
        cohort_dates = [
            (range(1, 21), "2021-01-04T12:00"),
            (range(21, 40), "2021-01-11"),
            (range(41, 60), "2021-01-18"),
            (range(60, 80), "2021-01-25"),
        ]
        cohort_ratings = [(user, 10, 5, date) for users, date in cohort_dates for user in users]
        boundary_ratings = [
            (40, 10, 5, "2021-01-17T23:59:59"),
            (21, 20, 5, "2021-01-18"),
            (22, 20, 5, "2021-01-24T23:59:59"),
            (23, 20, 5, "2021-01-25"),
            (24, 20, 5, "2021-01-17"),
            (60, 20, 5, "2021-02-05"),
        ]
        self.load_ratings(cohort_ratings + boundary_ratings)

        complete_cohort = ("2021-01-11", "2021-01-18", 20, 2, 0.1)
        self.assertEqual(
            [tuple(row) for row in self.query("weekly_cohort_retention")],
            [complete_cohort],
        )
        self.load_ratings([(60, 30, 5, "2021-02-07T23:59:59")])
        self.assertEqual(
            [tuple(row) for row in self.query("weekly_cohort_retention")],
            [complete_cohort, ("2021-01-25", "2021-02-01", 20, 1, 0.05)],
        )


if __name__ == "__main__":
    unittest.main()
