import re
import string
import spacy
import nltk
from nltk.corpus import stopwords
import logging

# Configure logger
logger = logging.getLogger(__name__)

class TextPreprocessor:
    """
    A class to handle text cleaning and preprocessing tasks such as tokenization,
    lowercasing, stopword removal, lemmatization, and punctuation removal.
    """
    
    def __init__(self, spacy_model: str = "en_core_web_sm"):
        """
        Initializes the preprocessor, loading spaCy and NLTK resources.
        """
        try:
            self.nlp = spacy.load(spacy_model)
        except OSError:
            logger.warning(f"spaCy model '{spacy_model}' not found. Downloading...")
            spacy.cli.download(spacy_model)
            self.nlp = spacy.load(spacy_model)
            
        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            logger.warning("NLTK stopwords not found. Downloading...")
            nltk.download('stopwords')
            nltk.download('punkt')
            nltk.download('wordnet')
            self.stop_words = set(stopwords.words('english'))

    def clean_text(self, text: str) -> str:
        """
        Cleans the input text by:
        - Lowercasing
        - Removing URLs and emails
        - Removing phone numbers
        - Removing punctuation and special characters
        - Removing numbers
        - Trimming whitespace
        
        Args:
            text (str): The raw input text.
            
        Returns:
            str: The cleaned text.
        """
        if not text:
            return ""
            
        # Lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
        
        # Remove emails
        text = re.sub(r'\S+@\S+', ' ', text)
        
        # Remove phone numbers (various formats)
        text = re.sub(r'\+?\d[\d -]{8,12}\d', ' ', text)
        
        # Replace newlines/tabs with space
        text = re.sub(r'\s+', ' ', text)
        
        # Remove punctuation & special symbols, but keep a few relevant ones like + (for C++) and # (for C#)
        # We can substitute punctuation with space except '+' and '#' when attached to letters.
        # Let's keep alphanumeric characters, whitespace, '+', and '#'
        text = re.sub(r'[^\w\s\+#]', ' ', text)
        
        # Remove numbers that are not part of terms (like 2, 2023, etc.), but keep '3' in python3 or web3
        text = re.sub(r'\b\d+\b', ' ', text)
        
        # Remove multiple spaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text

    def lemmatize_and_tokenize(self, text: str) -> list[str]:
        """
        Tokenizes and lemmatizes the cleaned text, removing stopwords.
        
        Args:
            text (str): The cleaned text.
            
        Returns:
            list[str]: A list of clean tokens (lemmatized).
        """
        if not text:
            return []
            
        # Clean the text first
        cleaned = self.clean_text(text)
        
        # Process with spaCy
        doc = self.nlp(cleaned)
        
        tokens = []
        for token in doc:
            # Check if token is stopword or punctuation or whitespace
            if not token.is_stop and token.text not in self.stop_words and not token.is_space:
                # Use lemma if valid, otherwise clean text representation
                lemma = token.lemma_.strip()
                if lemma and lemma not in string.punctuation:
                    tokens.append(lemma)
                    
        return tokens

    def preprocess(self, text: str) -> str:
        """
        Full preprocessing pipeline. Returns a single space-separated string of clean lemmatized tokens.
        
        Args:
            text (str): The raw text.
            
        Returns:
            str: Preprocessed space-separated text.
        """
        tokens = self.lemmatize_and_tokenize(text)
        return " ".join(tokens)
