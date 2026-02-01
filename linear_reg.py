import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge

def learn_user_preferences(user_ratings, alpha=1.0):
    """
    Parameters:
        user_ratings: ratings array
        alpha: ridge factor (default 1.0)
    
    Returns:
        tuple: (coef, r2_score)
            coef: ndarray with user preferences (theta coefficients)
            r2_score: float, R² score of the model
    """
    # Keep only movies that the user rated (non-zero ratings)
    rated = user_ratings != 0
    
    X = genre_matrix[rated]
    y = user_ratings[rated]
    
    # Train ridge model
    model = Ridge(alpha=alpha, fit_intercept=False)
    model.fit(X, y)
    
    # Calculate R² score
    r2_score = model.score(X, y)
    
    return model.coef_, r2_score

def recommend(username, movies=5):
    """
    Parameters:
        username: name string
        movies: number of predictions (default 5)
    
    Returns:
        String list of predicted movies
    """
    idx = reviews.index.get_loc(username)
    
    # Mark movies already rated by the user
    already_seen = reviews.iloc[idx] != 0
    
    scores = predicted_ratings[idx].copy()
    scores[already_seen] = -np.inf
    
    best_movies = np.argsort(scores)[-movies:][::-1]
    
    return reviews.columns[best_movies].tolist()

# READ DATASETS AND CONVERT TO NUMPY MATRIX
reviews = pd.read_csv("user_reviews.csv", index_col=1)
genres = pd.read_csv("movie_genres.csv", index_col=1)

reviews.drop(['Unnamed: 0'], axis=1, inplace=True)
genres.drop(['Unnamed: 0'], axis=1, inplace=True)

common_movies = reviews.columns.intersection(genres.index)
reviews = reviews[common_movies]
genres = genres.loc[common_movies]

ratings_matrix = reviews.to_numpy()
genre_matrix = genres.to_numpy()

# LEARN THETA COEFFICIENTS FOR EACH USER
theta_coefficients = []
r2_scores = []

for i in range(ratings_matrix.shape[0]):
    coef, r2 = learn_user_preferences(ratings_matrix[i])
    theta_coefficients.append(coef)
    r2_scores.append(r2)

theta_coefficients = np.array(theta_coefficients)

# CALCULATE R² SCORE
avg_r2 = np.mean(r2_scores)
print("Coefficient of determination R²:")
print(f"R² mean: {avg_r2:.4f}")
print(f"R² minimum: {np.min(r2_scores):.4f}")
print(f"R² maximum: {np.max(r2_scores):.4f}")

predicted_ratings = theta_coefficients @ genre_matrix.T

for n in ["Vincent", "Edgar", "Addilyn", "Marlee", "Javier"]:
    print(f"{n}: {recommend(n, movies=5)}\n")