-- Timestamp peers share the same frame. Neither the target rating nor any
-- other rating recorded in the same second contributes to its features.
WITH rating_history AS (
    SELECT
        user_id,
        item_id,
        rating,
        timestamp,
        NULLIF(COUNT(*) OVER user_past, 0) AS user_count,
        AVG(rating) OVER user_past AS user_mean,
        NULLIF(COUNT(*) OVER item_past, 0) AS item_count,
        AVG(rating) OVER item_past AS item_mean
    FROM ratings
    WINDOW
        user_past AS (
            PARTITION BY user_id ORDER BY timestamp
            GROUPS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ),
        item_past AS (
            PARTITION BY item_id ORDER BY timestamp
            GROUPS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        )
),
genre_history AS (
    SELECT
        r.user_id,
        r.item_id,
        AVG(r.rating) OVER (
            PARTITION BY r.user_id, g.genre ORDER BY r.timestamp
            GROUPS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS prior_genre_mean
    FROM ratings AS r
    JOIN movie_genres AS g USING (item_id)
),
genre_affinity AS (
    -- A movie can have several genres. Give each genre with history equal
    -- weight. AVG omits unseen genres and returns NULL if all are unseen.
    SELECT user_id, item_id, AVG(prior_genre_mean) AS genre_affinity
    FROM genre_history
    GROUP BY user_id, item_id
)
SELECT
    r.user_id,
    r.item_id,
    r.rating,
    r.timestamp,
    r.user_count,
    r.user_mean,
    r.item_count,
    r.item_mean,
    a.genre_affinity,
    m.genres
FROM rating_history AS r
JOIN movies AS m USING (item_id)
JOIN genre_affinity AS a USING (user_id, item_id)
ORDER BY r.timestamp, r.user_id, r.item_id;
