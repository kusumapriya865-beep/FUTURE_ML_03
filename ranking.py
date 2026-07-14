import os
import joblib
import logging
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from typing import List, Dict, Any

from config import DEFAULT_WEIGHTS, RESUME_RANKER_PATH

logger = logging.getLogger(__name__)

class CandidateRanker:
    """
    Ranks candidates based on a composite score and a Machine Learning model.
    """
    
    def __init__(self, model_path: str = RESUME_RANKER_PATH):
        self.model_path = model_path
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.is_trained = False
        self.weights = DEFAULT_WEIGHTS
        
        self._load_model()

    def _load_model(self):
        if os.path.exists(self.model_path):
            try:
                self.model = joblib.load(self.model_path)
                self.is_trained = True
                logger.info("Loaded pre-trained Random Forest ranker.")
            except Exception as e:
                logger.error(f"Failed to load ranking model: {e}")
                self.is_trained = False

    def calculate_composite_score(self, similarity: float, skill_match: float, exp_score: float, edu_score: float) -> float:
        """
        Calculates a rule-based composite score (0-100).
        """
        score = (
            similarity * self.weights["cosine_similarity"] +
            skill_match * self.weights["skill_match"] +
            exp_score * self.weights["experience"] +
            edu_score * self.weights["education"]
        )
        return min(max(score, 0.0), 100.0)

    def train_model(self, X: pd.DataFrame, y: pd.Series):
        """
        Trains the RandomForestRegressor on features X and labels y.
        """
        try:
            self.model.fit(X, y)
            self.is_trained = True
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
            joblib.dump(self.model, self.model_path)
            logger.info(f"Trained and saved ranking model to {self.model_path}")
        except Exception as e:
            logger.error(f"Error training ranking model: {e}")

    def generate_synthetic_training_data(self, n_samples: int = 1000):
        """
        Generates synthetic data to pre-train the model based on the composite formula.
        In a real scenario, 'y' would be actual human recruiter ratings.
        """
        np.random.seed(42)
        sim = np.random.uniform(0, 100, n_samples)
        skill = np.random.uniform(0, 100, n_samples)
        exp = np.random.uniform(0, 100, n_samples)
        edu = np.random.choice([30.0, 70.0, 85.0, 100.0], n_samples)
        
        X = pd.DataFrame({
            'similarity': sim,
            'skill_match': skill,
            'experience_score': exp,
            'education_score': edu
        })
        
        # Labels are the composite score + some noise
        y = (
            X['similarity'] * self.weights["cosine_similarity"] +
            X['skill_match'] * self.weights["skill_match"] +
            X['experience_score'] * self.weights["experience"] +
            X['education_score'] * self.weights["education"]
        )
        # Add random noise to simulate human variance
        y += np.random.normal(0, 5, n_samples)
        y = np.clip(y, 0, 100)
        
        self.train_model(X, y)

    def rank_candidates(self, candidates_data: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        Ranks candidates using the trained ML model. If not trained, trains it on synthetic data.
        
        Args:
            candidates_data: List of dicts, each containing:
                name, similarity, skill_match, experience_score, education_score, etc.
                
        Returns:
            pd.DataFrame: Ranked candidates.
        """
        if not candidates_data:
            return pd.DataFrame()
            
        df = pd.DataFrame(candidates_data)
        
        # Ensure model is trained
        if not self.is_trained:
            logger.info("Model not trained. Generating synthetic training data...")
            self.generate_synthetic_training_data()
            
        # Extract features for prediction
        features = df[['similarity', 'skill_match', 'experience_score', 'education_score']]
        
        # Predict ML Score
        ml_scores = self.model.predict(features)
        df['ML_Score'] = np.clip(ml_scores, 0, 100).round(2)
        
        # Add rule-based score for reference
        df['Rule_Score'] = df.apply(lambda row: round(self.calculate_composite_score(
            row['similarity'], row['skill_match'], row['experience_score'], row['education_score']
        ), 2), axis=1)
        
        # Final Score is ML Score for this project
        df['Final_Score'] = df['ML_Score']
        
        # Sort descending and assign Rank
        df = df.sort_values(by='Final_Score', ascending=False).reset_index(drop=True)
        df.index += 1
        df.reset_index(inplace=True)
        df.rename(columns={'index': 'Rank'}, inplace=True)
        
        return df
