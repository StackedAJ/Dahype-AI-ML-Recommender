"""
This file contains functions to load, clean and prepare
the MovieLens dataset for our recommendation system.
"""

import pandas as pd


def load_datasets(
    movies_path: str = "../data/movies.csv",
    ratings_path: str = "../data/ratings.csv",
):
    """
    Loads the movies and ratings CSV files.
    """
    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)

    return movies, ratings


def clean_datasets(movies: pd.DataFrame, ratings: pd.DataFrame):
    """
    Removes invalid and duplicate records and handles missing values.
    """
    movies_clean = movies.copy()
    ratings_clean = ratings.copy()

    # Clean movies
    movies_clean = movies_clean.dropna(subset=["movieId", "title"])
    movies_clean["movieId"] = movies_clean["movieId"].astype(int)
    movies_clean["title"] = movies_clean["title"].str.strip()
    movies_clean["genres"] = movies_clean["genres"].fillna("(no genres listed)")
    movies_clean = movies_clean.drop_duplicates(subset=["movieId"], keep="first").reset_index(drop=True)

    # Clean ratings
    ratings_clean = ratings_clean.dropna(subset=["userId", "movieId", "rating", "timestamp"])
    ratings_clean["userId"] = ratings_clean["userId"].astype(int)
    ratings_clean["movieId"] = ratings_clean["movieId"].astype(int)
    ratings_clean["rating"] = ratings_clean["rating"].astype(float)
    ratings_clean["timestamp"] = ratings_clean["timestamp"].astype(int)

    # Keep the latest rating if a user rated the same movie more than once
    ratings_clean = ratings_clean.sort_values(by="timestamp", ascending=True)
    ratings_clean = ratings_clean.drop_duplicates(subset=["userId", "movieId"], keep="last").reset_index(drop=True)

    # Keep only ratings that refer to valid movies in movies_clean
    valid_movie_ids = set(movies_clean["movieId"])
    ratings_clean = ratings_clean[ratings_clean["movieId"].isin(valid_movie_ids)].reset_index(drop=True)

    return movies_clean, ratings_clean


def build_user_item_matrix(ratings_clean: pd.DataFrame):
    """
    Creates a matrix showing how users rated different movies.
    """
    user_item_matrix = ratings_clean.pivot_table(
        index="userId",
        columns="movieId",
        values="rating",
    )
    return user_item_matrix


def compute_movie_statistics(movies_clean: pd.DataFrame, ratings_clean: pd.DataFrame):
    """
    Calculates the number of ratings and average rating for each movie.
    """
    stats = (
        ratings_clean.groupby("movieId")["rating"]
        .agg(rating_count="count", average_rating="mean")
        .reset_index()
    )

    movie_metadata = pd.merge(movies_clean, stats, on="movieId", how="left")
    movie_metadata["rating_count"] = movie_metadata["rating_count"].fillna(0).astype(int)
    return movie_metadata


def build_genre_feature_matrix(movies_clean: pd.DataFrame):
    """
    Converts movie genres into numerical features.
    """
    genres_series = movies_clean.set_index("movieId")["genres"].fillna("(no genres listed)")
    genre_matrix = genres_series.str.get_dummies(sep="|")

    # Remove '(no genres listed)' column so uncategorized movies do not match each other
    if "(no genres listed)" in genre_matrix.columns:
        genre_matrix = genre_matrix.drop(columns=["(no genres listed)"])

    return genre_matrix