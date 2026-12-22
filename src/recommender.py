"""
Loads the movie recommendation logic using collaborative filtering and genre similarity.
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.data_processing import (
    build_genre_feature_matrix,
    build_user_item_matrix,
    clean_datasets,
    compute_movie_statistics,
    load_datasets,
)


class MovieRecommender:
    """
    Item-Based Collaborative Filtering Movie Recommender with Genre Fallback.
    """

    def __init__(self, movies: pd.DataFrame, ratings: pd.DataFrame, min_ratings_for_cf: int = 5):
        """
        Initializes the recommender and builds similarity matrices.
        """
        self.min_ratings_for_cf = min_ratings_for_cf

        # Clean data while preserving originals
        self.movies_clean, self.ratings_clean = clean_datasets(movies, ratings)
        self.movie_metadata = compute_movie_statistics(self.movies_clean, self.ratings_clean)

        # Build user-item matrix (rows=userId, columns=movieId)
        self.user_item_matrix = build_user_item_matrix(self.ratings_clean)
        self.user_item_filled = self.user_item_matrix.fillna(0.0)

        # Item-Item Collaborative Similarity Matrix (movies x movies)
        # Transpose so each row represents a movie's vector of user ratings
        item_user_matrix = self.user_item_filled.T
        self.cf_movie_ids = item_user_matrix.index.to_numpy()

        if len(self.cf_movie_ids) > 0:
            cf_sim_array = cosine_similarity(item_user_matrix.values)
            self.cf_similarity_df = pd.DataFrame(
                cf_sim_array,
                index=self.cf_movie_ids,
                columns=self.cf_movie_ids,
            )
        else:
            self.cf_similarity_df = pd.DataFrame()

        # Genre-Based Similarity Matrix (fallback for all movies in catalog)
        self.genre_matrix = build_genre_feature_matrix(self.movies_clean)
        self.all_movie_ids = self.genre_matrix.index.to_numpy()

        if len(self.all_movie_ids) > 0 and self.genre_matrix.shape[1] > 0:
            genre_sim_array = cosine_similarity(self.genre_matrix.values)
            self.genre_similarity_df = pd.DataFrame(
                genre_sim_array,
                index=self.all_movie_ids,
                columns=self.all_movie_ids,
            )
        else:
            self.genre_similarity_df = pd.DataFrame()

    @classmethod
    def from_csv(
        cls,
        movies_path: str = "../data/movies.csv",
        ratings_path: str = "../data/ratings.csv",
        min_ratings_for_cf: int = 5,
    ):
        """
        Loads the CSV files and creates a recommender.
        """
        movies, ratings = load_datasets(movies_path, ratings_path)
        return cls(movies=movies, ratings=ratings, min_ratings_for_cf=min_ratings_for_cf)

    def get_movie_info(self, movie_id: int):
        """
        Returns details of a movie using its ID.
        """
        match = self.movie_metadata[self.movie_metadata["movieId"] == movie_id]
        if match.empty:
            return None
        row = match.iloc[0]
        return {
            "movieId": int(row["movieId"]),
            "title": row["title"],
            "genres": row["genres"],
            "rating_count": int(row["rating_count"]),
            "average_rating": None if pd.isna(row["average_rating"]) else round(float(row["average_rating"]), 2),
        }

    def find_movie_id_by_title(self, title: str):
        """
        Finds a movie ID using its exact title.
        """
        if not isinstance(title, str) or not title.strip():
            return None

        cleaned = title.strip().lower()
        matches = self.movie_metadata[self.movie_metadata["title"].str.lower() == cleaned]
        if matches.empty:
            return None

        best_match = matches.sort_values(by="rating_count", ascending=False).iloc[0]
        return int(best_match["movieId"])

    def _get_collaborative_candidates(self, movie_id: int, top_n: int):
        """
        Finds similar movies using user rating patterns.
        """
        if movie_id not in self.cf_similarity_df.index:
            return []

        sim_scores = self.cf_similarity_df.loc[movie_id].drop(labels=[movie_id], errors="ignore")
        # Keep only movies with positive similarity
        sim_scores = sim_scores[sim_scores > 0].sort_values(ascending=False)

        results = []
        for candidate_id, score in sim_scores.head(top_n).items():
            info = self.get_movie_info(int(candidate_id))
            if info is not None:
                info["similarity_score"] = round(float(score), 4)
                info["method"] = "Collaborative Filtering"
                results.append(info)
        return results

    def _get_genre_candidates(self, movie_id: int, top_n: int, exclude_ids=None):
        """
        Finds similar movies based on genres.
        """
        if movie_id not in self.genre_similarity_df.index:
            return []

        # Check if the movie actually has at least one genre feature
        if self.genre_matrix.loc[movie_id].sum() == 0:
            return []

        to_exclude = {movie_id}
        if exclude_ids:
            to_exclude.update(exclude_ids)

        sim_scores = self.genre_similarity_df.loc[movie_id].drop(labels=list(to_exclude), errors="ignore")
        sim_scores = sim_scores[sim_scores > 0]

        if sim_scores.empty:
            return []

        # Combine similarity with rating_count as a deterministic tie-breaker
        candidates_df = pd.DataFrame({
            "movieId": sim_scores.index.astype(int),
            "similarity_score": sim_scores.values,
        })
        candidates_df = pd.merge(
            candidates_df,
            self.movie_metadata[["movieId", "rating_count"]],
            on="movieId",
            how="left",
        )
        candidates_df = candidates_df.sort_values(
            by=["similarity_score", "rating_count"],
            ascending=[False, False],
        ).head(top_n)

        results = []
        for _, row in candidates_df.iterrows():
            info = self.get_movie_info(int(row["movieId"]))
            if info is not None:
                info["similarity_score"] = round(float(row["similarity_score"]), 4)
                info["method"] = "Genre-Based Fallback"
                results.append(info)
        return results

    def recommend(self, movie_identifier, top_n: int = 10):
        """
        Returns movie recommendations based on the selected movie.
        """
        if top_n <= 0:
            return {
                "selected_movie": None,
                "recommendations": [],
                "strategy_used": "None",
                "message": "top_n must be a positive integer.",
            }

        # Resolve movie_identifier to movie_id
        if isinstance(movie_identifier, (int, np.integer)):
            movie_id = int(movie_identifier)
        elif isinstance(movie_identifier, str):
            movie_id = self.find_movie_id_by_title(movie_identifier)
            if movie_id is None:
                return {
                    "selected_movie": None,
                    "recommendations": [],
                    "strategy_used": "None",
                    "message": f"Movie '{movie_identifier}' was not found in the catalog.",
                }
        else:
            return {
                "selected_movie": None,
                "recommendations": [],
                "strategy_used": "None",
                "message": "Invalid movie selection. Provide a valid movieId or movie title.",
            }

        selected_info = self.get_movie_info(movie_id)
        if selected_info is None:
            return {
                "selected_movie": None,
                "recommendations": [],
                "strategy_used": "None",
                "message": f"Movie ID {movie_id} was not found in the catalog.",
            }

        rating_count = selected_info["rating_count"]

        # Case 1: Sufficient collaborative rating history
        if rating_count >= self.min_ratings_for_cf and movie_id in self.cf_similarity_df.index:
            cf_recs = self._get_collaborative_candidates(movie_id, top_n=top_n)
            if len(cf_recs) >= top_n:
                return {
                    "selected_movie": selected_info,
                    "recommendations": cf_recs[:top_n],
                    "strategy_used": "Item-Based Collaborative Filtering",
                    "message": "Recommendations generated using user rating patterns.",
                }

            # Partial collaborative results -> supplement remaining slots with genre fallback
            already_ids = {rec["movieId"] for rec in cf_recs}
            remaining = top_n - len(cf_recs)
            genre_recs = self._get_genre_candidates(movie_id, top_n=remaining, exclude_ids=already_ids)
            combined = cf_recs + genre_recs

            if combined:
                return {
                    "selected_movie": selected_info,
                    "recommendations": combined,
                    "strategy_used": "Collaborative Filtering + Genre Fallback",
                    "message": (
                        "Collaborative rating matches were limited; "
                        "remaining recommendations filled using genre similarity."
                    ),
                }

        # Case 2: Insufficient ratings (cold-start or sparse item) -> Genre Fallback
        genre_recs = self._get_genre_candidates(movie_id, top_n=top_n)
        if genre_recs:
            return {
                "selected_movie": selected_info,
                "recommendations": genre_recs,
                "strategy_used": "Genre-Based Fallback",
                "message": (
                    f"This movie has only {rating_count} rating(s) "
                    f"(minimum {self.min_ratings_for_cf} needed for reliable collaborative filtering). "
                    "Recommendations generated using genre similarity."
                ),
            }

        # Case 3: Neither collaborative nor genre features available
        return {
            "selected_movie": selected_info,
            "recommendations": [],
            "strategy_used": "None",
            "message": (
                "No recommendations are available because this movie lacks sufficient "
                "user ratings and has no listed genres."
            ),
        }