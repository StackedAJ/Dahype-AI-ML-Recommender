# Movie Recommendation System (MovieLens `ml-latest-small`)

## 1. Project Overview
An end-to-end Movie Recommendation System built in Python using **Item-Based Collaborative Filtering** with a **Genre-Based Cosine Similarity** fallback. The project separates exploratory data analysis, preprocessing, model evaluation, core recommendation logic, and an interactive Streamlit web interface.

## 2. Problem Statement
Streaming and content platforms host thousands of movies, making manual discovery difficult for users. We need an automated system that analyzes historical user rating patterns—and falls back to movie genre attributes when rating data is sparse—to surface relevant movie recommendations.

## 3. Project Objectives
- Explore and clean the MovieLens `ml-latest-small` dataset.
- Construct a user-item rating matrix while properly distinguishing unrated (`NaN`) entries from low ratings.
- Implement Item-Based Collaborative Filtering using cosine similarity.
- Handle cold-start/sparse movies with a multi-hot genre similarity fallback.
- Evaluate rating prediction accuracy without data leakage using RMSE.
- Deliver a clean, beginner-friendly Streamlit web application.

## 4. Dataset Description
Uses the **MovieLens `ml-latest-small`** dataset:
- `movies.csv`: ~9,742 movies (`movieId`, `title`, `genres`).
- `ratings.csv`: ~100,836 ratings (`userId`, `movieId`, `rating`, `timestamp`) from ~610 users on a `0.5`–`5.0` star scale.

## 5. Technologies Used
- **Python** — Core programming language
- **NumPy** — Numerical array operations and RMSE calculation
- **Pandas** — Data loading, cleaning, merging, and pivoting
- **Scikit-learn** — `cosine_similarity`, `train_test_split`, `mean_squared_error`
- **Streamlit** — Interactive web application
- **Google Colab** — Notebook experimentation

## 6. Project Folder Structure
```text
movie-recommender/
│
├── data/
│   ├── movies.csv
│   └── ratings.csv
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   └── 03_model_development.ipynb
│
├── src/
│   ├── data_processing.py
│   └── recommender.py
│
├── app.py
├── requirements.txt
└── README.md
```
## 7. Installation and Setup

1. Clone the repository.
2. Navigate to the project folder.
3. Install the required libraries:

```bash
pip install -r requirements.txt
```

## 8. Application Preview

Screenshots of the movie recommendation application will be added here.

## Dataset Attribution and License

This project uses the [MovieLens ml-latest-small dataset](https://grouplens.org/datasets/movielens/), provided by GroupLens Research at the University of Minnesota.

The dataset is redistributed under the original MovieLens usage license. Please refer to the original license for its terms and conditions.

**Citation:**

Harper, F. M., & Konstan, J. A. (2015). The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems*, 5(4), 19:1–19:19.

https://doi.org/10.1145/2827872

This project is not affiliated with or endorsed by the University of Minnesota or GroupLens Research.