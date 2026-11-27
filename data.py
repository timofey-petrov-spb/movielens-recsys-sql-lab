"""Build point-in-time ranking features from the GroupLens MovieLens 1M archive."""

import argparse
from contextlib import closing
import csv
import hashlib
import io
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile


DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
# Also pinned by TensorFlow Datasets for the GroupLens release.
ARCHIVE_SHA256 = "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"
ARCHIVE_SIZE = 5_917_549
RATING_COUNT = 1_000_209
USER_COUNT = 6_040
SPLIT_PERCENTILES = (70, 85)
FEATURES_SQL = Path(__file__).with_name("features.sql")

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE movies (
    item_id INTEGER PRIMARY KEY CHECK (item_id > 0),
    genres TEXT NOT NULL CHECK (length(genres) > 0)
);
CREATE TABLE movie_genres (
    item_id INTEGER NOT NULL REFERENCES movies (item_id),
    genre TEXT NOT NULL CHECK (length(genre) > 0),
    PRIMARY KEY (item_id, genre)
);
CREATE TABLE ratings (
    user_id INTEGER NOT NULL CHECK (user_id > 0),
    item_id INTEGER NOT NULL REFERENCES movies (item_id),
    rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    timestamp INTEGER NOT NULL CHECK (timestamp > 0),
    PRIMARY KEY (user_id, item_id)
);
"""


def verified_archive(cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "ml-1m.zip"
    if path.exists():
        if path.stat().st_size != ARCHIVE_SIZE:
            raise ValueError(f"Unexpected file size for {path}. Use the original GroupLens archive.")
        contents = path.read_bytes()
    else:
        try:
            with urlopen(DATA_URL, timeout=30) as response:
                contents = response.read(ARCHIVE_SIZE + 1)
        except URLError as error:
            raise ValueError(f"Download failed. Save the GroupLens archive from {DATA_URL} to {path}.") from error

    if hashlib.sha256(contents).hexdigest() != ARCHIVE_SHA256:
        raise ValueError(f"SHA-256 mismatch for {path}. Use the original GroupLens archive.")
    if not path.exists():
        temp_path = None
        try:
            with NamedTemporaryFile(dir=cache, delete=False) as handle:
                temp_path = Path(handle.name)
                handle.write(contents)
            temp_path.replace(path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
    return path


def load_ratings(source):
    for line_number, line in enumerate(source, 1):
        try:
            user_id, item_id, rating, timestamp = map(int, line.rstrip().split(b"::"))
        except ValueError as error:
            raise ValueError(f"Invalid rating at line {line_number}.") from error
        yield user_id, item_id, rating, timestamp


def load_database(db: sqlite3.Connection, archive_path: Path) -> None:
    db.executescript(SCHEMA)
    with db, ZipFile(archive_path) as archive:
        with archive.open("ml-1m/movies.dat") as source:
            movie_rows = []
            for line in io.TextIOWrapper(source, encoding="latin-1"):
                item_id, _, genres = line.rstrip("\r\n").split("::", maxsplit=2)
                movie_rows.append((int(item_id), genres))
        db.executemany("INSERT INTO movies VALUES (?, ?)", movie_rows)
        db.executemany(
            "INSERT INTO movie_genres VALUES (?, ?)",
            ((item_id, genre) for item_id, genres in movie_rows for genre in genres.split("|")),
        )
        with archive.open("ml-1m/ratings.dat") as source:
            db.executemany("INSERT INTO ratings VALUES (?, ?, ?, ?)", load_ratings(source))
        row_count, user_count = db.execute("SELECT COUNT(*), COUNT(DISTINCT user_id) FROM ratings").fetchone()
        if (row_count, user_count) != (RATING_COUNT, USER_COUNT):
            raise ValueError(f"Unexpected dataset shape: {row_count:,} ratings across {user_count:,} users.")


def write_features(db: sqlite3.Connection, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    cursor = db.execute(FEATURES_SQL.read_text(encoding="utf-8"))
    temp_path = None
    try:
        with NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8", dir=output.parent, delete=False
        ) as handle:
            temp_path = Path(handle.name)
            writer = csv.writer(handle)
            writer.writerow(column[0] for column in cursor.description)
            row_count = 0
            for row in cursor:
                writer.writerow(row)
                row_count += 1
        if row_count != RATING_COUNT:
            raise ValueError(f"Expected {RATING_COUNT:,} feature rows, found {row_count:,}.")
        temp_path.replace(output)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def check_timestamp_ties() -> None:
    movies = [(10, "A|B"), (20, "A"), (30, "B|C"), (40, "C"), (50, "A|C"), (60, "C")]
    ratings = [
        (1, 10, 5, 100), (1, 20, 1, 100), (2, 10, 1, 100), (2, 40, 5, 100),
        (1, 30, 4, 101), (2, 20, 3, 101), (3, 10, 2, 101),
        (1, 40, 2, 102), (1, 60, 5, 102), (1, 50, 5, 103),
    ]
    expected_history = [
        (None, None, None, None, None),
        (None, None, None, None, None),
        (None, None, None, None, None),
        (None, None, None, None, None),
        (2, 3.0, None, None, 5.0),
        (2, 3.0, 1, 1.0, 1.0),
        (None, None, 2, 3.0, None),
        (3, 10 / 3, 1, 5.0, 4.0),
        (3, 10 / 3, None, None, 4.0),
        (5, 17 / 5, None, None, (3 + 11 / 3) / 2),
    ]
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(SCHEMA)
        db.executemany("INSERT INTO movies VALUES (?, ?)", movies)
        db.executemany(
            "INSERT INTO movie_genres VALUES (?, ?)",
            ((item_id, genre) for item_id, genres in movies for genre in genres.split("|")),
        )
        db.executemany("INSERT INTO ratings VALUES (?, ?, ?, ?)", reversed(ratings))
        actual = db.execute(FEATURES_SQL.read_text(encoding="utf-8")).fetchall()
    movie_genres = dict(movies)
    expected = [
        (*rating, *history, movie_genres[rating[1]])
        for rating, history in zip(ratings, expected_history, strict=True)
    ]
    if actual != expected:
        raise AssertionError(f"Point-in-time feature check failed.\nExpected {expected}\nReceived {actual}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"), help="Directory for ml-1m.zip.")
    parser.add_argument("--output", type=Path, help="Feature CSV path (default: <cache>/features.csv).")
    parser.add_argument("--self-test", action="store_true", help="Check tied timestamps without downloading data.")
    args = parser.parse_args()
    if sqlite3.sqlite_version_info < (3, 28, 0):
        parser.error("SQLite 3.28 or newer is required for GROUPS window frames.")
    check_timestamp_ties()
    if args.self_test:
        print("Point-in-time SQL check passed, including ratings with the same timestamp.")
        return

    output = args.output if args.output is not None else args.cache / "features.csv"
    if output.resolve() == (args.cache / "ml-1m.zip").resolve():
        parser.error("The feature CSV and the source archive need separate paths.")
    try:
        source = verified_archive(args.cache)
        with TemporaryDirectory(prefix="movielens-sql-") as scratch:
            with closing(sqlite3.connect(Path(scratch) / "ratings.sqlite")) as db:
                load_database(db, source)
                write_features(db, output)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"Could not build features: {error}\n")
    print(f"Wrote {RATING_COUNT:,} point-in-time feature rows to {output}")


if __name__ == "__main__":
    main()
