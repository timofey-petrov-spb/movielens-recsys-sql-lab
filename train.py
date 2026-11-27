"""Train and evaluate a chronological MovieLens ranking benchmark."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from data import SPLIT_PERCENTILES


K = 10
RELEVANT_RATING = 4
RANDOM_SEED = 42
PRIOR_COUNT = 20
BOOTSTRAP_REPLICATES = 1000
CSV_DTYPES = {
    "user_id": "int32",
    "item_id": "int32",
    "rating": "int8",
    "timestamp": "int64",
    "user_count": "float32",
    "user_mean": "float32",
    "item_count": "float32",
    "item_mean": "float32",
    "genre_affinity": "float32",
    "genres": "string",
}


def split_by_timestamp(ratings):
    """Place all events at each cutoff timestamp into the later period."""
    ordered_times = np.sort(ratings["timestamp"].to_numpy())
    validation_percentile, test_percentile = SPLIT_PERCENTILES
    validation_start = int(ordered_times[len(ordered_times) * validation_percentile // 100])
    test_start = int(ordered_times[len(ordered_times) * test_percentile // 100])
    timestamp = ratings["timestamp"]
    splits = {
        "train": ratings.loc[timestamp < validation_start],
        "validation": ratings.loc[timestamp.between(validation_start, test_start, inclusive="left")],
        "test": ratings.loc[timestamp >= test_start],
    }
    if any(part.empty for part in splits.values()):
        raise ValueError("Each chronological split needs at least one rating.")
    return splits


def relevance(ratings):
    return (ratings["rating"].to_numpy() >= RELEVANT_RATING).astype(np.int8)


def genre_indicators(ratings):
    dummies = ratings["genres"].str.get_dummies(sep="|")
    return dummies.add_prefix("genre=").astype("float32")


def make_features(ratings, genres):
    numeric = {
        "user_log_count": np.log1p(ratings["user_count"].fillna(0)),
        "item_log_count": np.log1p(ratings["item_count"].fillna(0)),
        "user_mean": ratings["user_mean"],
        "item_mean": ratings["item_mean"],
        "genre_affinity": ratings["genre_affinity"],
    }
    return pd.concat((pd.DataFrame(numeric), genres), axis=1)


class CohortRanking:
    """Macro-average NDCG over user-and-second cohorts with both classes."""

    def __init__(self, ratings, k=K):
        self.users = ratings["user_id"].to_numpy()
        self.timestamps = ratings["timestamp"].to_numpy()
        self.items = ratings["item_id"].to_numpy()
        self.labels = relevance(ratings)
        self.discounts = 1 / np.log2(np.arange(2, k + 2))

        groups, inverse, counts = np.unique(
            np.column_stack((self.users, self.timestamps)),
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        positives = np.bincount(inverse, weights=self.labels).astype(int)
        eligible = (positives > 0) & (positives < counts)
        if not eligible.any():
            raise ValueError("NDCG needs at least one user-and-second cohort with both classes.")

        starts = np.r_[0, np.cumsum(counts)[:-1]]
        self.starts = starts[eligible]
        eligible_sizes = counts[eligible]
        self.ends = self.starts + np.minimum(eligible_sizes, k)
        self.ideal = np.cumsum(self.discounts)[np.minimum(positives[eligible], k) - 1]
        self.eligible_group_users = groups[eligible, 0]
        self.coverage = {
            "users": int(np.unique(self.users).size),
            "eligible_users": int(np.unique(self.eligible_group_users).size),
            "groups": len(groups),
            "eligible_groups": int(eligible.sum()),
            "groups_positive_only": int((positives == counts).sum()),
            "groups_negative_only": int((positives == 0).sum()),
            "candidate_rows": int(counts.sum()),
            "eligible_candidate_rows": int(eligible_sizes.sum()),
            "eligible_positive_rows": int(positives[eligible].sum()),
            "eligible_group_median_candidates": float(np.median(eligible_sizes)),
            "eligible_groups_with_at_least_10_candidates": int((eligible_sizes >= 10).sum()),
        }

    def ndcg_by_group(self, scores, secondary=None):
        """Rank descending by score, then secondary score, then item ID."""
        if scores.shape != self.labels.shape or not np.isfinite(scores).all():
            raise ValueError("Ranking scores must be finite and align with candidate rows.")
        keys = (self.items, -scores, self.timestamps, self.users)
        if secondary is not None:
            keys = (self.items, -secondary, -scores, self.timestamps, self.users)
        labels = self.labels[np.lexsort(keys)]
        dcg = np.fromiter(
            (
                np.dot(labels[start:end], self.discounts[: end - start])
                for start, end in zip(self.starts, self.ends, strict=True)
            ),
            dtype=np.float64,
            count=len(self.starts),
        )
        return dcg / self.ideal

    def historical_mean(self, ratings, train_mean):
        history_mean = ratings["item_mean"].fillna(train_mean).to_numpy(dtype=np.float64)
        history_count = ratings["item_count"].fillna(0).to_numpy(dtype=np.float64)
        smoothed_mean = (history_count * history_mean + PRIOR_COUNT * train_mean) / (
            history_count + PRIOR_COUNT
        )
        return self.ndcg_by_group(smoothed_mean, secondary=history_count)

    def bootstrap_interval(self, differences):
        # Keep each user's cohorts together while preserving the cohort-weighted metric.
        _, by_user, counts = np.unique(
            self.eligible_group_users, return_inverse=True, return_counts=True
        )
        differences_by_user = np.bincount(by_user, weights=differences)
        rng = np.random.default_rng(RANDOM_SEED)
        sampled_users = rng.integers(len(counts), size=(BOOTSTRAP_REPLICATES, len(counts)))
        replicates = differences_by_user[sampled_users].sum(axis=1) / counts[sampled_users].sum(
            axis=1
        )
        return np.quantile(replicates, (0.025, 0.975)).tolist()


def fitted_models(features, labels):
    models = {
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(max_iter=300, random_state=RANDOM_SEED),
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.07,
            max_iter=125,
            max_leaf_nodes=31,
            min_samples_leaf=100,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=RANDOM_SEED,
        ),
    }
    for name, model in models.items():
        model.fit(features, labels)
        yield name, model


def timestamp_iso(timestamp):
    return datetime.fromtimestamp(int(timestamp), tz=UTC).isoformat()


def describe_split(ratings):
    return {
        "rows": len(ratings),
        "positive_rows": int(relevance(ratings).sum()),
        "first_timestamp_utc": timestamp_iso(ratings["timestamp"].min()),
        "last_timestamp_utc": timestamp_iso(ratings["timestamp"].max()),
    }


def run(ratings):
    if ratings.empty or not ratings["rating"].between(1, 5).all():
        raise ValueError("The CSV must include ratings on the MovieLens 1–5 scale.")
    splits = split_by_timestamp(ratings)
    train, validation, test = (splits[name] for name in ("train", "validation", "test"))
    train_mean = float(train["rating"].mean())

    train_genres = genre_indicators(train)
    train_features = make_features(train, train_genres)
    validation_features = make_features(
        validation, genre_indicators(validation).reindex(columns=train_genres.columns, fill_value=0)
    )
    validation_ranking = CohortRanking(validation)
    validation_scores = {}
    best_model = None
    best_name = None
    best_score = -np.inf
    for name, model in fitted_models(train_features, relevance(train)):
        probabilities = model.predict_proba(validation_features)[:, 1]
        score = float(validation_ranking.ndcg_by_group(probabilities).mean())
        validation_scores[name] = score
        if score > best_score:
            best_model, best_name, best_score = model, name, score

    test_ranking = CohortRanking(test)
    test_features = make_features(
        test, genre_indicators(test).reindex(columns=train_genres.columns, fill_value=0)
    )
    test_baseline = test_ranking.historical_mean(test, train_mean)
    test_scores = test_ranking.ndcg_by_group(best_model.predict_proba(test_features)[:, 1])
    test_differences = test_scores - test_baseline

    return {
        "target": "rating >= 4",
        "primary_metric": "macro NDCG@10 over user-and-second cohorts with mixed labels",
        "split_rule": "approximate 70/15/15 chronological rows; cutoff ties go to the later period",
        "feature_protocol": "strictly earlier observed ratings, including earlier holdout events",
        "candidate_protocol": "movies rated by the same user in the same recorded second",
        "selection": "highest validation NDCG@10 among the fitted models; both fitted on train only",
        "baseline": {
            "method": "historical movie mean shrunk toward the train-only global mean",
            "pseudocount": PRIOR_COUNT,
            "train_mean": train_mean,
            "tie_break": "historical rating count descending, then item ID ascending",
        },
        "splits": {name: describe_split(part) for name, part in splits.items()},
        "model_features": train_features.columns.to_list(),
        "validation": {
            "coverage": validation_ranking.coverage,
            "ndcg_at_10": {
                "historical_movie_mean": float(
                    validation_ranking.historical_mean(validation, train_mean).mean()
                ),
                **validation_scores,
            },
        },
        "selected_model": best_name,
        "test": {
            "coverage": test_ranking.coverage,
            "ndcg_at_10": {
                "historical_movie_mean": float(test_baseline.mean()),
                best_name: float(test_scores.mean()),
            },
            "delta_vs_baseline": float(test_differences.mean()),
            "delta_95pct_user_bootstrap_interval": test_ranking.bootstrap_interval(test_differences),
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True, help="CSV exported by data.py")
    parser.add_argument("--output", type=Path, required=True, help="Destination metrics JSON")
    parser.add_argument("--threads", type=int, default=4, help="Parallel threads for model fitting")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least 1")

    ratings = pd.read_csv(args.features, dtype=CSV_DTYPES, usecols=list(CSV_DTYPES))
    with threadpool_limits(limits=args.threads):
        metrics = run(ratings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Selected model: {metrics['selected_model']}")
    print(f"Test NDCG@{K}: {metrics['test']['ndcg_at_10']}")


if __name__ == "__main__":
    main()
