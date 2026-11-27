"""Evaluate fixed SQL ranking rules on chronological MovieLens periods."""

from math import log2
from pathlib import Path
import sqlite3

from data import FEATURES_SQL


BASELINE = 'historical_movie_mean'
RANK_SQL = Path(__file__).with_name('ranking.sql')

# Calculate the 30-day history over all events, then take evaluation rows.
# RANGE uses epoch seconds. An upper bound of 1 PRECEDING excludes all peers.
PREPARE_INPUTS = """
CREATE TEMP TABLE lab_ranking_inputs AS
WITH recent AS (
    SELECT user_id, item_id,
           COUNT(*) OVER item_recent AS recent_count,
           AVG(rating) OVER item_recent AS recent_mean
    FROM ratings
    WINDOW item_recent AS (
        PARTITION BY item_id ORDER BY timestamp
        RANGE BETWEEN 2592000 PRECEDING AND 1 PRECEDING
    )
)
SELECT h.user_id, h.item_id, h.rating, h.timestamp, h.user_mean,
       h.item_count, h.item_mean, h.genre_affinity,
       recent.recent_count, recent.recent_mean
FROM lab_historical_features AS h
JOIN recent USING (user_id, item_id)
WHERE h.timestamp >= :validation_start
"""


def measure(db, sql, *, start_ts, end_ts, train_mean, chosen_method=None):
    params = dict(start_ts=start_ts, end_ts=end_ts, train_mean=train_mean,
                  chosen_method=chosen_method)
    cursor = db.execute(sql, params)
    result = {}
    for method, groups, users, candidates, ndcg in cursor:
        result[method] = dict(mixed_groups=groups, users=users,
                              candidate_rows=candidates, ndcg_at_10=ndcg)
    if not result or len({(x['mixed_groups'], x['users'], x['candidate_rows'])
                          for x in result.values()}) != 1:
        raise ValueError('SQL ranking methods must share the same nonempty set of cohorts.')
    return result


def run(db: sqlite3.Connection, boundaries: dict) -> dict:
    validation_start = int(boundaries['validation_start'])
    test_start = int(boundaries['test_start'])
    train_mean = db.execute('SELECT AVG(rating) FROM ratings WHERE timestamp < ?',
                            (validation_start,)).fetchone()[0]
    end_ts = db.execute('SELECT MAX(timestamp) + 1 FROM ratings').fetchone()[0]
    if train_mean is None or not validation_start < test_start < end_ts:
        raise ValueError('Expected three nonempty chronological periods.')

    history_sql = FEATURES_SQL.read_text(encoding='utf-8').strip().removesuffix(';')
    query = RANK_SQL.read_text(encoding='utf-8')
    db.create_function('log2', 1, log2, deterministic=True)
    db.execute('CREATE TEMP VIEW lab_historical_features AS ' + history_sql)
    try:
        db.execute(PREPARE_INPUTS, {'validation_start': validation_start})
        db.execute('CREATE INDEX temp.idx_lab_ranking_cohort '
                   'ON lab_ranking_inputs(timestamp, user_id)')
        validation = measure(db, query, start_ts=validation_start, end_ts=test_start,
                             train_mean=train_mean)
        selected = min(validation, key=lambda name: (-validation[name]['ndcg_at_10'], name != BASELINE, name))
        test = measure(db, query, start_ts=test_start, end_ts=end_ts,
                       train_mean=train_mean, chosen_method=selected)
    finally:
        db.execute('DROP TABLE IF EXISTS temp.lab_ranking_inputs')
        db.execute('DROP VIEW temp.lab_historical_features')
    return {
        'metric': 'Macro NDCG@10 on mixed-label user × recorded-second cohorts',
        'selection': 'Highest validation NDCG@10; test compares the chosen rule with the fixed baseline.',
        'validation_start': validation_start,
        'test_start': test_start,
        'selected_method': selected,
        'validation': validation,
        'test': test,
        'delta_vs_baseline': test[selected]['ndcg_at_10'] - test[BASELINE]['ndcg_at_10'],
    }
