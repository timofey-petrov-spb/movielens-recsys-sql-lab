from contextlib import closing
from math import log2
import sqlite3
import unittest

from data import SCHEMA
from sql_rank import BASELINE, run


class SqlRankingTest(unittest.TestCase):
    def test_mixed_cohort_and_frozen_method(self):
        # User 1 prefers A, user 2 prefers B. Colder A films have lower
        # historical item means, so the item-only ordering is backwards.
        genres = [(1, 'A'), (2, 'B'), (3, 'A'), (4, 'B'), (5, 'A'), (6, 'B')]
        ratings = [
            (1, 1, 5, 100), (1, 2, 1, 100),
            (2, 3, 1, 100), (2, 4, 5, 100),
            (2, 5, 1, 100), (2, 6, 5, 100),
            (1, 3, 5, 200), (1, 4, 1, 200),
            (1, 5, 5, 300), (1, 6, 1, 300),
        ]
        with closing(sqlite3.connect(':memory:')) as db:
            db.executescript(SCHEMA)
            db.executemany('INSERT INTO movies VALUES (?, ?)', genres)
            db.executemany('INSERT INTO movie_genres VALUES (?, ?)', genres)
            db.executemany('INSERT INTO ratings VALUES (?, ?, ?, ?)', ratings)
            benchmark = run(db, {'validation_start': 200, 'test_start': 300})
            self.assertEqual(db.execute('SELECT COUNT(*) FROM sqlite_temp_master').fetchone(), (0,))

        chosen = benchmark['selected_method']
        self.assertEqual(len(benchmark['validation']), 4)
        self.assertIn(chosen, {'genre_affinity', 'recent_and_genre'})
        self.assertEqual(set(benchmark['test']), {BASELINE, chosen})
        self.assertEqual(benchmark['test'][chosen]['mixed_groups'], 1)
        self.assertAlmostEqual(benchmark['test'][BASELINE]['ndcg_at_10'], 1 / log2(3))
        self.assertEqual(benchmark['test'][chosen]['ndcg_at_10'], 1.)
