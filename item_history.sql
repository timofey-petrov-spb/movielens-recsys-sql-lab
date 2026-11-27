-- Movie history available before a given point in time.
-- The composite index can seek by item_id and bound a range by timestamp.
SELECT COUNT(*) AS prior_ratings, AVG(rating) AS prior_mean
FROM ratings
WHERE item_id = :item_id AND timestamp < :as_of_timestamp;
