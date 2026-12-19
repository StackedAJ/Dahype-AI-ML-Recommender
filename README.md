# Movie Recommendation System

## Project Overview

This project aims to build a movie recommendation system using the MovieLens dataset. The goal is to analyse user ratings and movie information to understand user preferences and eventually recommend movies.

## Dataset Information

- **Dataset:** MovieLens Latest Small
- **Source:** [GroupLens MovieLens](https://grouplens.org/datasets/movielens/latest/)
- **Number of ratings:** 100,836
- **Number of movies:** 9,742
- **Number of users:** 610
- **Number of tag applications:** 3,683

## Dataset Structure

The dataset contains the following CSV files:

| File | Description |
|---|---|
| `ratings.csv` | User ratings for movies |
| `movies.csv` | Movie IDs, titles and genres |
| `tags.csv` | Tags applied to movies by users |
| `links.csv` | Links to external movie databases |

## Initial Observations

1. The ratings dataset contains user IDs, movie IDs, ratings and timestamps.
2. Users provide ratings on a 0.5 to 5.0 scale.
3. Each movie is identified by a unique movie ID.
4. Movies can belong to multiple genres.
5. The ratings dataset can be used to analyse user preferences and movie popularity.
6. User ratings can help identify similarities between users and movies.

## Technologies Used

- Python
- NumPy
- Pandas
- Jupyter Notebook
- Git and GitHub

## Progress
- [x] Project setup
- [x] Dataset exploration
- [ ] Baseline recommender
- [ ] Collaborative filtering
- [ ] Model evaluation