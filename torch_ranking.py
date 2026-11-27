"""Compare two PyTorch ranking objectives on the MovieLens temporal split."""

import argparse
import json
from pathlib import Path
from platform import python_version

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn.functional import softplus

from train import (
    BOOTSTRAP_REPLICATES,
    CSV_DTYPES,
    K,
    RANDOM_SEED,
    RELEVANT_RATING,
    CohortRanking,
    describe_split,
    genre_indicators,
    make_features,
    relevance,
    split_by_timestamp,
)


EPOCHS = 5
BATCH_SIZE = 4096
HIDDEN_UNITS = (64, 32)
LEARNING_RATE = 0.002


def training_pairs(ratings):
    """Enumerate eligible within-group pairs, each group with unit total weight."""
    users = ratings["user_id"].to_numpy()
    timestamps = ratings["timestamp"].to_numpy()
    labels = relevance(ratings)
    order = np.lexsort((labels, timestamps, users))
    ordered_users, ordered_times = users[order], timestamps[order]
    boundaries = np.flatnonzero(
        (ordered_users[1:] != ordered_users[:-1]) | (ordered_times[1:] != ordered_times[:-1])
    ) + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, len(order)]
    positive_counts = np.add.reduceat(labels[order], starts)
    negative_counts = ends - starts - positive_counts
    eligible = (positive_counts > 0) & (negative_counts > 0)
    starts, ends = starts[eligible], ends[eligible]
    positive_counts, negative_counts = positive_counts[eligible], negative_counts[eligible]
    if not len(starts):
        raise ValueError("Training requires a user-and-second group with both relevance labels.")

    pair_counts = positive_counts * negative_counts
    positive_rows = np.empty(pair_counts.sum(), dtype=np.int64)
    negative_rows = np.empty_like(positive_rows)
    offset = 0
    for start, end, negatives, pair_count in zip(
        starts, ends, negative_counts, pair_counts, strict=True
    ):
        middle = start + negatives
        positive_rows[offset:offset + pair_count] = np.repeat(order[middle:end], negatives)
        negative_rows[offset:offset + pair_count] = np.tile(order[start:middle], end - middle)
        offset += pair_count

    weights = np.repeat(1.0 / pair_counts, pair_counts).astype(np.float32)
    coverage = {
        "eligible_groups": len(starts),
        "eligible_candidate_rows": int((ends - starts).sum()),
        "pairs": len(weights),
    }
    return positive_rows, negative_rows, weights, coverage


def prepare_features(splits):
    train = splits["train"]
    genre_columns = genre_indicators(train).columns
    preprocessor = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
    )
    tensors = {}
    for name, ratings in splits.items():
        genres = genre_indicators(ratings).reindex(columns=genre_columns, fill_value=0)
        features = make_features(ratings, genres)
        if name == "train":
            preprocessor.fit(features)
        tensors[name] = torch.from_numpy(preprocessor.transform(features).astype(np.float32))
    return tensors


def fit(features, positive_rows, negative_rows, weights, objective):
    # Identical initialization and batch order for both objectives.
    torch.manual_seed(RANDOM_SEED)
    sampler = torch.Generator().manual_seed(RANDOM_SEED)
    first, second = HIDDEN_UNITS
    model = nn.Sequential(
        nn.Linear(features.shape[1], first), nn.ReLU(),
        nn.Linear(first, second), nn.ReLU(),
        nn.Linear(second, 1),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(weights), generator=sampler).split(BATCH_SIZE):
            positive = model(features[positive_rows[batch]]).flatten()
            negative = model(features[negative_rows[batch]]).flatten()
            if objective == "pairwise":
                errors = softplus(negative - positive)
            else:
                errors = (softplus(-positive) + softplus(negative)) / 2
            batch_weights = weights[batch]
            loss = (errors * batch_weights).sum() / batch_weights.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


def evaluate(ratings, features, models, train_mean):
    ranking = CohortRanking(ratings)
    values = {"historical_movie_mean": ranking.historical_mean(ratings, train_mean)}
    with torch.inference_mode():
        for name, model in models.items():
            scores = torch.cat([model(batch).flatten() for batch in features.split(BATCH_SIZE)])
            values[name] = ranking.ndcg_by_group(scores.numpy())
    differences = values["pairwise"] - values["pointwise"]
    return {
        "coverage": ranking.coverage,
        "ndcg_at_10": {name: float(scores.mean()) for name, scores in values.items()},
        "pairwise_minus_pointwise": float(differences.mean()),
        "difference_95pct_user_bootstrap_interval": ranking.bootstrap_interval(differences),
    }


def run(ratings):
    if ratings.empty or not ratings["rating"].between(1, 5).all():
        raise ValueError("The CSV must include ratings on the MovieLens 1–5 scale.")
    splits = split_by_timestamp(ratings)
    inputs = prepare_features(splits)
    positive, negative, weights, coverage = training_pairs(splits["train"])
    positive, negative, weights = map(torch.from_numpy, (positive, negative, weights))
    models = {
        name: fit(inputs["train"], positive, negative, weights, name)
        for name in ("pointwise", "pairwise")
    }
    train_mean = float(splits["train"]["rating"].mean())
    return {
        "protocol": {
            "target": f"rating >= {RELEVANT_RATING}",
            "metric": f"macro NDCG@{K} over user-and-second groups with both labels",
            "comparison": "Same training pairs, preprocessing, MLP, optimizer steps, and batch order.",
            "pointwise": "Mean binary cross-entropy across the two candidates in each pair.",
            "pairwise": "Softplus of the negative logit minus the positive logit.",
            "training_pairs": "All positive-negative pairs within each mixed TRAIN group. "
            "Each group has unit total weight before batching.",
            "primary_evaluation": "Fixed validation comparison.",
            "secondary_evaluation": "Retrospective evaluation on the previously used test split.",
            "bootstrap": {"unit": "user", "replicates": BOOTSTRAP_REPLICATES, "seed": RANDOM_SEED},
        },
        "config": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "hidden_units": list(HIDDEN_UNITS),
            "learning_rate": LEARNING_RATE,
            "optimizer": "Adam",
            "threads": torch.get_num_threads(),
            "device": "cpu",
            "seed": RANDOM_SEED,
        },
        "versions": {
            "python": python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "splits": {name: describe_split(split) for name, split in splits.items()},
        "training_coverage": coverage,
        "validation": evaluate(splits["validation"], inputs["validation"], models, train_mean),
        "retrospective_test": evaluate(splits["test"], inputs["test"], models, train_mean),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path, help="CSV from data.py")
    parser.add_argument("--output", required=True, type=Path, help="Destination metrics JSON")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    ratings = pd.read_csv(args.features, dtype=CSV_DTYPES, usecols=list(CSV_DTYPES))
    with threadpool_limits(limits=args.threads):
        metrics = run(ratings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Validation NDCG:", metrics["validation"]["ndcg_at_10"])
    print("Retrospective test NDCG:", metrics["retrospective_test"]["ndcg_at_10"])


if __name__ == "__main__":
    main()
