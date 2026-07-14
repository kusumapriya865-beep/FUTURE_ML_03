import os
import joblib
import logging
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List

from config import TFIDF_VECTORIZER_PATH

logger = logging.getLogger(__name__)

class SimilarityCalculator:
    """
    Computes text similarity between resumes and job descriptions using TF-IDF and Cosine Similarity.
    """
    
    def __init__(self, vectorizer_path: str = TFIDF_VECTORIZER_PATH):
        self.vectorizer_path = vectorizer_path
        self.vectorizer = TfidfVectorizer(
            max_features=1000, 
            ngram_range=(1, 2), 
            stop_words='english'
        )
        self.is_fitted = False
        
        self._load_vectorizer()

    def _load_vectorizer(self):
        if os.path.exists(self.vectorizer_path):
            try:
                self.vectorizer = joblib.load(self.vectorizer_path)
                self.is_fitted = True
                logger.info("Loaded pre-trained TF-IDF vectorizer.")
            except Exception as e:
                logger.error(f"Failed to load vectorizer: {e}")
                self.is_fitted = False

    def fit(self, texts: List[str]):
        """
        Fits the TF-IDF vectorizer on a corpus of text (usually all resumes + JD).
        Saves the fitted vectorizer to disk.
        """
        if not texts:
            return
            
        try:
            self.vectorizer.fit(texts)
            self.is_fitted = True
            os.makedirs(os.path.dirname(self.vectorizer_path), exist_ok=True)
            joblib.dump(self.vectorizer, self.vectorizer_path)
            logger.info(f"Fitted and saved TF-IDF vectorizer to {self.vectorizer_path}")
        except Exception as e:
            logger.error(f"Error fitting vectorizer: {e}")

    def calculate_similarity(self, resume_text: str, job_desc_text: str) -> float:
        """
        Calculates cosine similarity between a preprocessed resume and a preprocessed job description.
        Returns a score between 0.0 and 100.0.
        """
        if not resume_text or not job_desc_text:
            return 0.0
            
        if not self.is_fitted:
            # If not fitted, fit on just these two documents temporarily
            logger.warning("Vectorizer not fitted globally. Fitting on current documents.")
            vectors = self.vectorizer.fit_transform([resume_text, job_desc_text])
        else:
            vectors = self.vectorizer.transform([resume_text, job_desc_text])
            
        # vectors[0] is resume, vectors[1] is JD
        similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
        
        return round(float(similarity) * 100, 2)
