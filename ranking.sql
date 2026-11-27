-- Evaluate ranking by (user, second). This statement receives a frozen
-- interval and an optional validation-selected method from sql_rank.py.
WITH RECURSIVE
positions(position, discount) AS (
    SELECT 1, 1.0
    UNION ALL
    SELECT position + 1, 1.0 / log2(position + 2)
    FROM positions
    WHERE position < 10
),
ideal_gain AS (
    SELECT position, SUM(discount) OVER (ORDER BY position) AS idcg
    FROM positions
),
cohort AS (
    SELECT user_id, timestamp, COUNT(*) AS candidates, SUM(rating >= 4) AS positives
    FROM lab_ranking_inputs
    WHERE timestamp >= :start_ts AND timestamp < :end_ts
    GROUP BY user_id, timestamp
    HAVING positives > 0 AND positives < candidates
),
historic_score AS (
    SELECT row.*,
           (COALESCE(item_count * item_mean, 0) + 20 * :train_mean)
           / (COALESCE(item_count, 0) + 20) AS item_score,
           0.35 * COALESCE(genre_affinity - user_mean, 0) AS affinity_shift
    FROM lab_ranking_inputs AS row
    JOIN cohort USING (user_id, timestamp)
),
recent_score AS (
    SELECT *,
           (COALESCE(recent_count * recent_mean, 0) + 20 * item_score)
           / (recent_count + 20) AS recency_score
    FROM historic_score
),
methods(method) AS (
    VALUES ('historical_movie_mean'), ('recent_movie_mean'),
           ('genre_affinity'), ('recent_and_genre')
),
scores AS (
    SELECT user_id, timestamp, item_id, rating >= 4 AS relevant,
           item_count, method,
           CASE method
               WHEN 'historical_movie_mean' THEN item_score
               WHEN 'recent_movie_mean' THEN recency_score
               WHEN 'genre_affinity' THEN item_score + affinity_shift
               WHEN 'recent_and_genre' THEN recency_score + affinity_shift
           END AS score
    FROM recent_score CROSS JOIN methods
    WHERE :chosen_method IS NULL
       OR method IN ('historical_movie_mean', :chosen_method)
),
ranked AS (
    SELECT *, ROW_NUMBER() OVER (
        PARTITION BY method, user_id, timestamp
        ORDER BY score DESC, COALESCE(item_count, 0) DESC, item_id
    ) AS position
    FROM scores
),
group_gain AS (
    SELECT method, user_id, timestamp, SUM(relevant * discount) AS dcg
    FROM ranked JOIN positions USING (position)
    GROUP BY method, user_id, timestamp
)
SELECT method, COUNT(*) AS mixed_groups,
       COUNT(DISTINCT user_id) AS users, SUM(candidates) AS candidate_rows,
       AVG(dcg / idcg) AS ndcg_at_10
FROM group_gain
JOIN cohort USING (user_id, timestamp)
JOIN ideal_gain ON ideal_gain.position = MIN(cohort.positives, 10)
GROUP BY method
ORDER BY method;
