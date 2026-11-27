-- MovieLens 1M descriptive analysis. All calendar periods use UTC.
-- A positive rating is 4 or 5 stars. Share columns are fractions (0 to 1)
-- unless their names specify percentage points. These rows represent ratings.
-- Chronological cutoffs are UNIX seconds. A cutoff second belongs to the later split.

-- query: split_summary
WITH split_ratings AS (
    SELECT
        user_id,
        item_id,
        rating,
        timestamp,
        CASE
            WHEN timestamp < :validation_start THEN 1
            WHEN timestamp < :test_start THEN 2
            ELSE 3
        END AS split_order
    FROM ratings
)
SELECT
    CASE split_order WHEN 1 THEN 'train' WHEN 2 THEN 'validation' ELSE 'test' END AS split,
    strftime('%Y-%m-%dT%H:%M:%SZ', MIN(timestamp), 'unixepoch') AS first_timestamp_utc,
    strftime('%Y-%m-%dT%H:%M:%SZ', MAX(timestamp), 'unixepoch') AS last_timestamp_utc,
    COUNT(*) AS ratings,
    COUNT(DISTINCT user_id) AS active_users,
    COUNT(DISTINCT item_id) AS rated_movies,
    SUM(rating >= 4) AS positive_ratings,
    AVG(rating >= 4) AS positive_rating_share
FROM split_ratings
GROUP BY split_order
ORDER BY split_order;

-- query: monthly_rating_activity
-- First-time users are in their first observed rating month. This is a
-- calendar measure of rating activity and applies to all their ratings that month.
WITH observation AS (
    SELECT
        (SELECT MIN(timestamp) FROM ratings) AS first_timestamp,
        (SELECT MAX(timestamp) FROM ratings) AS last_timestamp
),
user_months AS (
    SELECT
        user_id,
        date(timestamp, 'unixepoch', 'start of month') AS month_start,
        COUNT(*) AS rating_count,
        SUM(rating >= 4) AS positive_count
    FROM ratings
    GROUP BY user_id, month_start
),
segmented_months AS (
    SELECT
        month_start,
        rating_count,
        positive_count,
        CASE WHEN month_start = MIN(month_start) OVER (PARTITION BY user_id)
            THEN 'first_rating_month' ELSE 'returning' END AS user_segment
    FROM user_months
)
SELECT
    month_start AS month_start_utc,
    user_segment,
    COUNT(*) AS active_users,
    SUM(rating_count) AS ratings,
    AVG(rating_count) AS ratings_per_active_user,
    SUM(positive_count) AS positive_ratings,
    1.0 * SUM(positive_count) / SUM(rating_count) AS positive_rating_share,
    CAST(strftime('%s', month_start) AS INTEGER) >= first_timestamp
        AND CAST(strftime('%s', month_start, '+1 month') AS INTEGER) - 1 <= last_timestamp
        AS fully_observed_month
FROM segmented_months
CROSS JOIN observation
GROUP BY month_start, user_segment
ORDER BY month_start, user_segment;

-- query: weekly_cohort_retention
-- Cohort week is the Monday-to-Sunday UTC week of a user's first observed
-- rating. A user returns by rating in the immediately following calendar week.
-- Require complete observation of both weeks and at least 20 users per cohort.
WITH observation AS (
    SELECT
        (SELECT MIN(timestamp) FROM ratings) AS first_timestamp,
        (SELECT MAX(timestamp) FROM ratings) AS last_timestamp
),
first_ratings AS (
    SELECT user_id, MIN(timestamp) AS first_timestamp
    FROM ratings
    GROUP BY user_id
),
cohort_weeks AS (
    SELECT
        user_id,
        date(first_timestamp, 'unixepoch', '-6 days', 'weekday 1') AS week_start
    FROM first_ratings
),
observation_windows AS (
    SELECT
        user_id,
        week_start,
        CAST(strftime('%s', week_start) AS INTEGER) AS cohort_start,
        CAST(strftime('%s', week_start, '+7 days') AS INTEGER) AS followup_start,
        CAST(strftime('%s', week_start, '+14 days') AS INTEGER) AS followup_end
    FROM cohort_weeks
),
eligible_users AS (
    SELECT
        w.week_start,
        EXISTS (
            SELECT 1
            FROM ratings AS r
            WHERE r.user_id = w.user_id
              AND r.timestamp >= w.followup_start
              AND r.timestamp < w.followup_end
        ) AS returned
    FROM observation_windows AS w
    CROSS JOIN observation AS o
    WHERE w.cohort_start >= o.first_timestamp
      AND w.followup_end - 1 <= o.last_timestamp
)
SELECT
    week_start AS cohort_week_start_utc,
    date(week_start, '+7 days') AS followup_week_start_utc,
    COUNT(*) AS cohort_users,
    SUM(returned) AS returned_users,
    AVG(returned) AS next_week_retention
FROM eligible_users
GROUP BY week_start
HAVING COUNT(*) >= 20
ORDER BY week_start;

-- query: test_item_history
-- Assign each tested movie to a bucket using only its ratings before test_start.
-- The bucket stays fixed throughout the test. All four buckets are reported.
WITH buckets (min_pretest_ratings, history_bucket) AS (
    VALUES (0, '0'), (1, '1-9'), (10, '10-99'), (100, '100+')
),
pretest_history AS (
    SELECT item_id, COUNT(*) AS rating_count
    FROM ratings
    WHERE timestamp < :test_start
    GROUP BY item_id
),
test_movies AS (
    SELECT item_id, COUNT(*) AS rating_count, SUM(rating >= 4) AS positive_count
    FROM ratings
    WHERE timestamp >= :test_start
    GROUP BY item_id
),
movie_buckets AS (
    SELECT
        t.rating_count,
        t.positive_count,
        CASE
            WHEN h.rating_count >= 100 THEN 100
            WHEN h.rating_count >= 10 THEN 10
            WHEN h.rating_count >= 1 THEN 1
            ELSE 0
        END AS min_pretest_ratings
    FROM test_movies AS t
    LEFT JOIN pretest_history AS h USING (item_id)
),
bucket_counts AS (
    SELECT
        min_pretest_ratings,
        COUNT(*) AS rated_movies,
        SUM(rating_count) AS test_ratings,
        SUM(positive_count) AS positive_ratings
    FROM movie_buckets
    GROUP BY min_pretest_ratings
)
SELECT
    b.history_bucket,
    b.min_pretest_ratings,
    COALESCE(c.rated_movies, 0) AS rated_movies,
    COALESCE(c.test_ratings, 0) AS test_ratings,
    1.0 * COALESCE(c.test_ratings, 0) / NULLIF(SUM(c.test_ratings) OVER (), 0) AS test_rating_share,
    COALESCE(c.positive_ratings, 0) AS positive_ratings,
    1.0 * c.positive_ratings / NULLIF(c.test_ratings, 0) AS positive_rating_share
FROM buckets AS b
LEFT JOIN bucket_counts AS c USING (min_pretest_ratings)
ORDER BY b.min_pretest_ratings;

-- query: test_popularity_concentration
-- The head is the top 10% of movies rated before test_start, rounded up.
-- Break pretest count ties with ascending movie ID. Measure the same head in
-- both periods. Every rated movie, including new test movies, is in its denominator.
WITH item_counts AS (
    SELECT
        item_id,
        SUM(timestamp < :test_start) AS pretest_ratings,
        SUM(timestamp >= :test_start) AS test_ratings
    FROM ratings
    GROUP BY item_id
),
pretest_ranks AS (
    SELECT
        item_id,
        ROW_NUMBER() OVER (ORDER BY pretest_ratings DESC, item_id) AS item_rank,
        COUNT(*) OVER () AS historical_movies
    FROM item_counts
    WHERE pretest_ratings > 0
),
head_movies AS (
    SELECT item_id
    FROM pretest_ranks
    WHERE item_rank <= (historical_movies + 9) / 10
),
period_counts AS (
    SELECT
        COUNT(CASE WHEN i.pretest_ratings > 0 THEN 1 END) AS pretest_movies,
        COUNT(CASE WHEN i.test_ratings > 0 THEN 1 END) AS test_movies,
        COUNT(h.item_id) AS head_pretest_movies,
        COUNT(CASE WHEN i.test_ratings > 0 THEN h.item_id END) AS head_test_movies,
        COALESCE(SUM(i.pretest_ratings), 0) AS pretest_ratings,
        COALESCE(SUM(i.test_ratings), 0) AS test_ratings,
        COALESCE(SUM(CASE WHEN h.item_id IS NOT NULL THEN i.pretest_ratings END), 0) AS head_pretest_ratings,
        COALESCE(SUM(CASE WHEN h.item_id IS NOT NULL THEN i.test_ratings END), 0) AS head_test_ratings
    FROM item_counts AS i
    LEFT JOIN head_movies AS h USING (item_id)
)
SELECT
    'pretest' AS period,
    pretest_movies AS rated_movies,
    head_pretest_movies AS head_rated_movies,
    pretest_ratings AS ratings,
    head_pretest_ratings AS head_ratings,
    1.0 * head_pretest_ratings / NULLIF(pretest_ratings, 0) AS head_rating_share
FROM period_counts
UNION ALL
SELECT
    'test',
    test_movies,
    head_test_movies,
    test_ratings,
    head_test_ratings,
    1.0 * head_test_ratings / NULLIF(test_ratings, 0)
FROM period_counts
ORDER BY period;

-- query: genre_rating_shift
-- Each rating contributes 1/k to each of its movie's k tags. In each period
-- genre shares sum to one when that period contains ratings.
WITH item_counts AS (
    SELECT
        item_id,
        SUM(timestamp < :test_start) AS pretest_ratings,
        SUM(timestamp >= :test_start) AS test_ratings
    FROM ratings
    GROUP BY item_id
),
item_tag_counts AS (
    SELECT item_id, COUNT(*) AS tag_count
    FROM movie_genres
    GROUP BY item_id
),
genre_weights AS (
    SELECT
        g.genre,
        SUM(1.0 * COALESCE(i.pretest_ratings, 0) / t.tag_count) AS pretest_rating_weight,
        SUM(1.0 * COALESCE(i.test_ratings, 0) / t.tag_count) AS test_rating_weight
    FROM movie_genres AS g
    JOIN item_tag_counts AS t USING (item_id)
    LEFT JOIN item_counts AS i USING (item_id)
    GROUP BY g.genre
),
genre_shares AS (
    SELECT
        genre,
        pretest_rating_weight,
        test_rating_weight,
        pretest_rating_weight / NULLIF(SUM(pretest_rating_weight) OVER (), 0) AS pretest_share,
        test_rating_weight / NULLIF(SUM(test_rating_weight) OVER (), 0) AS test_share
    FROM genre_weights
)
SELECT
    genre,
    pretest_rating_weight,
    test_rating_weight,
    pretest_share,
    test_share,
    100 * (test_share - pretest_share) AS share_change_percentage_points
FROM genre_shares
ORDER BY ABS(test_share - pretest_share) DESC, genre;
