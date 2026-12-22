"""
app.py

Streamlit interactive web application for the MovieLens Movie Recommendation System.
Loads real MovieLens data and uses src/recommender.py for all recommendations.
"""

import pandas as pd
import streamlit as st

from src.recommender import MovieRecommender

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading MovieLens dataset and building similarity matrices...")
def load_recommender():
    """
    Load data and initialize MovieRecommender once, caching across interactions.
    """
    return MovieRecommender.from_csv(
        movies_path="data/movies.csv",
        ratings_path="data/ratings.csv",
        min_ratings_for_cf=5,
    )


def main():
    st.title("🎬 Movie Recommendation System")
    st.markdown(
        "Discover similar movies using **Item-Based Collaborative Filtering** "
        "(with **Genre-Based Cosine Similarity** fallback) powered by the MovieLens `ml-latest-small` dataset."
    )

    # Load recommender safely
    try:
        recommender = load_recommender()
    except FileNotFoundError as exc:
        st.error(f"Dataset file missing: {exc}")
        st.info(
            "Please download the MovieLens `ml-latest-small` dataset and place "
            "`movies.csv` and `ratings.csv` inside the `data/` folder."
        )
        return
    except Exception as exc:
        st.error(f"An unexpected error occurred while loading the recommender: {exc}")
        return

    metadata = recommender.movie_metadata

    # Sidebar dataset summary
    with st.sidebar:
        st.header("Dataset Summary")
        st.metric("Total Movies", f"{len(metadata):,}")
        st.metric("Total Ratings", f"{len(recommender.ratings_clean):,}")
        st.metric("Total Users", f"{recommender.ratings_clean['userId'].nunique():,}")
        st.markdown("---")
        st.markdown(
            "**How it works:**\n"
            "1. Movies with ≥ 5 ratings use **Item-Based Collaborative Filtering** "
            "(cosine similarity over user rating patterns).\n"
            "2. Movies with < 5 ratings fall back to **Genre-Based Cosine Similarity**."
        )

    # Search and Selection Controls
    st.subheader("1. Search & Select a Movie")
    search_query = st.text_input(
        "Search by movie title:",
        placeholder="e.g., Toy Story, Matrix, Inception, Godfather...",
    )

    if search_query.strip():
        filtered_movies = metadata[
            metadata["title"].str.contains(search_query.strip(), case=False, na=False, regex=False)
        ]
    else:
        filtered_movies = metadata

    if filtered_movies.empty:
        st.warning(f"No movies matched '{search_query}'. Try another search term.")
        return

    # Sort popular movies first so relevant results appear near the top
    filtered_movies = filtered_movies.sort_values(
        by=["rating_count", "title"],
        ascending=[False, True],
    )

    # Detect duplicate titles so dropdown labels stay unambiguous
    title_counts = metadata["title"].value_counts()
    option_labels = []
    label_to_movie_id = {}

    for row in filtered_movies.itertuples(index=False):
        if title_counts.get(row.title, 0) > 1:
            label = f"{row.title} [ID: {row.movieId}]"
        else:
            label = row.title
        option_labels.append(label)
        label_to_movie_id[label] = int(row.movieId)

    selected_label = st.selectbox(
        f"Select a movie ({len(option_labels)} matching titles):",
        options=option_labels,
    )

    get_recs_clicked = st.button("Get Top 10 Recommendations", type="primary")

    if get_recs_clicked:
        if not selected_label or selected_label not in label_to_movie_id:
            st.error("Invalid movie selection. Please choose a valid movie from the dropdown.")
            return

        selected_movie_id = label_to_movie_id[selected_label]
        result = recommender.recommend(selected_movie_id, top_n=10)
        selected_info = result["selected_movie"]

        if selected_info is None:
            st.error(result["message"])
            return

        # Display Selected Movie Card
        st.markdown("---")
        st.subheader("2. Selected Movie")
        col1, col2, col3 = st.columns([3, 1, 1])
        with col1:
            st.markdown(f"**Title:** {selected_info['title']}")
            st.markdown(f"**Genres:** {selected_info['genres']}")
        with col2:
            st.metric("Rating Count", selected_info["rating_count"])
        with col3:
            avg_display = (
                f"{selected_info['average_rating']} / 5.0"
                if selected_info["average_rating"] is not None
                else "N/A"
            )
            st.metric("Average Rating", avg_display)

        # Display Recommendations
        st.subheader("3. Top 10 Recommended Movies")
        st.info(f"**Method:** {result['strategy_used']} — {result['message']}")

        recommendations = result["recommendations"]
        if not recommendations:
            st.warning("No recommendations are available for this movie.")
            return

        recs_df = pd.DataFrame(recommendations)
        recs_df.index = range(1, len(recs_df) + 1)
        recs_df.index.name = "Rank"

        display_df = recs_df[["title", "genres", "similarity_score", "rating_count", "average_rating", "method"]].rename(
            columns={
                "title": "Movie Title",
                "genres": "Genres",
                "similarity_score": "Similarity Score",
                "rating_count": "Ratings",
                "average_rating": "Avg Rating",
                "method": "Recommendation Source",
            }
        )

        st.dataframe(display_df, use_container_width=True)


if __name__ == "__main__":
    main()