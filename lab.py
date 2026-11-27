"""Run the MovieLens 1M SQL reports and chronological ranking benchmarks."""

import argparse
from contextlib import closing
import csv
from datetime import UTC, datetime
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from math import isclose
from pathlib import Path
import platform
import re
import sqlite3
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import data
import sql_rank


PROJECT = Path(__file__).resolve().parent
SOURCES = (
    "lab.py", "data.py", "analytics.sql", "features.sql", "sql_rank.py", "ranking.sql",
    "item_history.sql", "train.py", "requirements.txt",
)
ITEM_HISTORY_INDEX = "ratings_by_item_timestamp"
INDEXES = {
    "ratings_by_timestamp": "timestamp",
    ITEM_HISTORY_INDEX: "item_id, timestamp",
    "ratings_by_user_timestamp": "user_id, timestamp",
}
ITEM_HISTORY = (PROJECT / "item_history.sql").read_text(encoding="utf-8")
ITEM_HISTORY_SAMPLE_SIZE = 16
ITEM_HISTORY_REPEATS = 3
QUERY_MARKER = re.compile(r"^-- query: ([a-z][a-z0-9_]+)[ \t]*$", re.MULTILINE)


def utc_text(timestamp):
    return datetime.fromtimestamp(timestamp, tz=UTC).isoformat()


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_json(path, values):
    path.write_text(json.dumps(values, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def split_boundaries(db):
    starts = {}
    for name, percentile in zip(("validation_start", "test_start"), data.SPLIT_PERCENTILES, strict=True):
        offset = data.RATING_COUNT * percentile // 100
        (timestamp,) = db.execute("SELECT timestamp FROM ratings ORDER BY timestamp LIMIT 1 OFFSET ?", (offset,)).fetchone()
        starts[name] = timestamp
    return starts


def query_plan(db, sql, parameters):
    return [detail for _, _, _, detail in db.execute("EXPLAIN QUERY PLAN " + sql, parameters)]


def item_history_workload(db, boundaries):
    items = db.execute("SELECT item_id FROM ratings GROUP BY item_id ORDER BY COUNT(*), item_id").fetchall()
    sample_size = min(ITEM_HISTORY_SAMPLE_SIZE, len(items))
    # Divide the popularity ordering into equal parts and take one movie per part.
    sample = [items[(2 * rank + 1) * len(items) // (2 * sample_size)][0] for rank in range(sample_size)]
    last_timestamp, = db.execute("SELECT MAX(timestamp) FROM ratings").fetchone()
    cutoffs = [boundaries["validation_start"], boundaries["test_start"], last_timestamp + 1]
    return [
        {"item_id": item_id, "as_of_timestamp": cutoff}
        for item_id in sample
        for cutoff in cutoffs
    ]


def time_item_history(db, workload):
    warmup = [db.execute(ITEM_HISTORY, params).fetchone() for params in workload]
    times_ms = []
    for _ in range(ITEM_HISTORY_REPEATS):
        start = perf_counter()
        rows = [db.execute(ITEM_HISTORY, params).fetchone() for params in workload]
        times_ms.append((perf_counter() - start) * 1000)
        if rows != warmup:
            raise ValueError("Item-history lookups returned inconsistent aggregates during timing.")
    return warmup, times_ms


def prepare_indexes(db, boundaries):
    workload = item_history_workload(db, boundaries)
    example = workload[0]
    before = query_plan(db, ITEM_HISTORY, example)
    expected, before_ms = time_item_history(db, workload)
    db.execute(f"CREATE INDEX {ITEM_HISTORY_INDEX} ON ratings ({INDEXES[ITEM_HISTORY_INDEX]})")
    after = query_plan(db, ITEM_HISTORY, example)
    observed, after_ms = time_item_history(db, workload)
    if observed != expected:
        raise ValueError("The indexed item-history query returned a different aggregate.")
    for name, columns in INDEXES.items():
        if name != ITEM_HISTORY_INDEX:
            db.execute(f"CREATE INDEX {name} ON ratings ({columns})")
    db.execute("ANALYZE")
    prior_ratings, prior_mean = observed[0]
    return {
        "indexes": INDEXES,
        "example_sql": ITEM_HISTORY.strip(),
        "example_parameters": example,
        "example_result": {"prior_ratings": prior_ratings, "prior_mean": prior_mean},
        "plan_before": before,
        "plan_after": after,
        "timing": {
            "scope": "Local SQLite batch after one warmup per phase. Index creation is excluded.",
            "platform": platform.system(),
            "processor": platform.processor(),
            "index": ITEM_HISTORY_INDEX,
            "workload": "Stratified by total rating count; one movie per equal-sized part, three time cutoffs.",
            "queries_per_batch": len(workload),
            "cutoffs_utc": [utc_text(params["as_of_timestamp"]) for params in workload[:3]],
            "equal_results": len(observed),
            "before_batch_ms": before_ms,
            "after_batch_ms": after_ms,
            "before_median_ms": median(before_ms),
            "after_median_ms": median(after_ms),
            "ratio_of_medians": median(before_ms) / median(after_ms),
        },
    }


def dataset_summary(db, archive):
    row_count, user_count, first, last = db.execute(
        "SELECT COUNT(*), COUNT(DISTINCT user_id), MIN(timestamp), MAX(timestamp) FROM ratings"
    ).fetchone()
    movie_count, = db.execute("SELECT COUNT(*) FROM movies").fetchone()
    movie_genre_count, genre_count = db.execute("SELECT COUNT(*), COUNT(DISTINCT genre) FROM movie_genres").fetchone()
    return {
        "archive_url": data.DATA_URL,
        "archive_sha256": data.ARCHIVE_SHA256,
        "archive_bytes": archive.stat().st_size,
        "ratings": row_count,
        "rating_users": user_count,
        "catalog_movies": movie_count,
        "movie_genre_links": movie_genre_count,
        "genres": genre_count,
        "first_rating_utc": utc_text(first),
        "last_rating_utc": utc_text(last),
    }


def read_queries(path: Path = PROJECT / "analytics.sql") -> dict[str, str]:
    sections = QUERY_MARKER.split(path.read_text(encoding="utf-8"))
    queries = {}
    for name, sql in zip(sections[1::2], sections[2::2], strict=True):
        if name in queries:
            raise ValueError(f"The SQL report {name!r} is defined more than once.")
        queries[name] = sql
    if not queries:
        raise ValueError(f"No named queries were found in {path.name}.")
    return queries


def write_sql_reports(db, parameters, output):
    reports = {}
    output.mkdir()
    for name, sql in read_queries().items():
        cursor = db.execute(sql, parameters)
        if cursor.description is None:
            raise ValueError(f"The SQL report {name!r} must return rows.")
        columns = [column[0] for column in cursor.description]
        rows = cursor.fetchall()
        path = output / f"{name}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(columns)
            writer.writerows(rows)
        reports[name] = {
            "path": f"analytics/{path.name}",
            "columns": columns,
            "rows": len(rows),
            "sha256": sha256(path),
            "query_plan": query_plan(db, sql, parameters),
        }
    return reports


def model_metrics(features, threads):
    import pandas as pd
    from threadpoolctl import threadpool_limits

    import train

    ratings = pd.read_csv(features, dtype=train.CSV_DTYPES, usecols=list(train.CSV_DTYPES))
    with threadpool_limits(limits=threads):
        return train.run(ratings)


def verify_baseline_agreement(sql_results, model_results):
    agreement = {}
    for period in ("validation", "test"):
        sql = sql_results[period][sql_rank.BASELINE]
        model = model_results[period]
        coverage = model["coverage"]
        model_ndcg = model["ndcg_at_10"][sql_rank.BASELINE]
        if (sql["mixed_groups"], sql["users"], sql["candidate_rows"]) != (
            coverage["eligible_groups"], coverage["eligible_users"], coverage["eligible_candidate_rows"]
        ) or not isclose(sql["ndcg_at_10"], model_ndcg, rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"SQL and Python historical baselines disagree for {period}.")
        agreement[period] = {
            "mixed_groups": sql["mixed_groups"],
            "users": sql["users"],
            "candidate_rows": sql["candidate_rows"],
            "sql_ndcg_at_10": sql["ndcg_at_10"],
            "python_ndcg_at_10": model_ndcg,
        }
    return agreement


def tool_versions(analytics_only):
    versions = {"python": platform.python_version(), "sqlite": sqlite3.sqlite_version}
    if not analytics_only:
        versions["model_dependencies"] = {
            package: version(package) for package in ("numpy", "pandas", "scikit-learn", "scipy", "threadpoolctl")
        }
    return versions


def report_file(path):
    return {"path": path.name, "sha256": sha256(path)}


def source_fingerprints():
    return {name: sha256(PROJECT / name) for name in SOURCES}


def run(output, cache, analytics_only, threads):
    versions = tool_versions(analytics_only)
    data.check_timestamp_ties()
    archive = data.verified_archive(cache)
    output.parent.mkdir(parents=True, exist_ok=True)
    print("Loading the verified MovieLens 1M archive into SQLite.", flush=True)
    with TemporaryDirectory(prefix="movielens-sql-") as scratch_dir, TemporaryDirectory(
        prefix=".movielens-reports-", dir=output.parent
    ) as report_dir:
        scratch, staged = Path(scratch_dir), Path(report_dir)
        features = scratch / "features.csv"
        verification = {
            "mode": "sql_only" if analytics_only else "full",
            "versions": versions,
            "source_sha256": source_fingerprints(),
        }
        with closing(sqlite3.connect(scratch / "ratings.sqlite")) as db:
            data.load_database(db, archive)
            verification["dataset"] = dataset_summary(db, archive)
            parameters = split_boundaries(db)
            print("Benchmarking the item history lookup with and without indexes.", flush=True)
            verification["item_history_index"] = prepare_indexes(db, parameters)
            verification["split_boundaries"] = {
                name: {"unix_seconds": timestamp, "utc": utc_text(timestamp)}
                for name, timestamp in parameters.items()
            }
            print("Running SQL reports and the SQL ranking benchmark.", flush=True)
            verification["analytics"] = write_sql_reports(db, parameters, staged / "analytics")
            sql_results = sql_rank.run(db, parameters)
            sql_path = staged / "sql_ranking.json"
            write_json(sql_path, sql_results)
            verification["sql_ranking"] = report_file(sql_path)
            verification["strict_timestamp_self_test"] = "passed"
            if not analytics_only:
                print("Building point-in-time features in SQLite.", flush=True)
                data.write_features(db, features)
                verification["features"] = {
                    "rows": data.RATING_COUNT,
                    "sha256": sha256(features),
                    "query_plan": query_plan(db, data.FEATURES_SQL.read_text(encoding="utf-8"), {}),
                }
        if not analytics_only:
            print("Training and evaluating the ranking models.", flush=True)
            metrics = model_metrics(features, threads)
            metrics_path = staged / "metrics.json"
            write_json(metrics_path, metrics)
            verification["model_metrics"] = {**report_file(metrics_path), "threads": threads}
            verification["baseline_cross_check"] = verify_baseline_agreement(sql_results, metrics)
            print(f"Test NDCG@10 {metrics['test']['ndcg_at_10']}", flush=True)
        if source_fingerprints() != verification["source_sha256"]:
            raise ValueError("Project source files changed during the run. Rerun to refresh the verification manifest.")
        write_json(staged / "verification.json", verification)
        publish_reports(staged, output)
    print(f"Wrote reports to {output.resolve()}")


def publish_reports(staged, output):
    if not output.exists():
        staged.rename(output)
        return
    (output / "analytics").mkdir(exist_ok=True)
    for report in (staged / "analytics").iterdir():
        report.replace(output / "analytics" / report.name)
    for name in ("sql_ranking.json", "metrics.json", "verification.json"):
        report = staged / name
        if report.exists():
            report.replace(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"), help="Directory for the GroupLens archive (default .cache)")
    parser.add_argument("--output", type=Path, help="Report directory (default run, or run-analytics with --analytics-only)")
    parser.add_argument("--analytics-only", action="store_true", help="Run both SQL steps and skip the Python model benchmark")
    parser.add_argument("--threads", type=int, default=4, help="Threads for the Python model benchmark (default 4)")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    if sqlite3.sqlite_version_info < (3, 28, 0):
        parser.error("SQLite 3.28 or newer is required")
    output = args.output if args.output is not None else Path("run-analytics" if args.analytics_only else "run")
    if output.exists() and not output.is_dir():
        parser.error("--output must be a directory")
    try:
        run(output, args.cache, args.analytics_only, args.threads)
    except PackageNotFoundError:
        parser.exit(1, "Install the model dependencies with python -m pip install -r requirements.txt.\n")
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"MovieLens SQL Lab failed. {error}\n")


if __name__ == "__main__":
    main()
