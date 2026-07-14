import re
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

class FeatureEngineer:
    """
    Extracts numerical and categorical features from resume text, 
    such as years of experience and education level.
    """
    
    @staticmethod
    def extract_years_of_experience(text: str) -> float:
        """
        Estimates the years of experience from the resume text using regex heuristics.
        Finds patterns like "5 years of experience", "10+ years", etc.
        If not found, looks at date ranges.
        
        Args:
            text (str): Raw resume text.
            
        Returns:
            float: Estimated years of experience.
        """
        text = text.lower()
        
        # 1. Explicit mentions: "X years of experience", "X+ years", "over X years"
        # Matches numbers written as digits
        exp_pattern = r'(\d{1,2})(?:\+)?\s*(?:years?|yrs?)(?:\s*of)?\s*(?:experience|exp)?'
        matches = re.findall(exp_pattern, text)
        if matches:
            try:
                # Get the max explicitly mentioned experience (within reason, say < 40)
                years = [float(y) for y in matches if float(y) < 40]
                if years:
                    return max(years)
            except ValueError:
                pass
                
        # 2. Date ranges (e.g., 2015-2020, 2018 to Present)
        # Very rough heuristic: count distinct years mentioned or ranges
        year_pattern = r'\b(199\d|20[0-2]\d)\b'
        years_found = [int(y) for y in re.findall(year_pattern, text)]
        
        if len(years_found) >= 2:
            min_year = min(years_found)
            max_year = max(years_found)
            # Cap at 40 years to avoid anomalies like birth year
            diff = max_year - min_year
            if 0 < diff <= 40:
                return float(diff)
                
        return 0.0
        
    @staticmethod
    def extract_education_level(text: str) -> str:
        """
        Determines the highest education level from the text.
        
        Returns:
            str: 'PhD', 'Master', 'Bachelor', or 'None'
        """
        text = text.lower()
        
        if re.search(r'\b(phd|doctorate|d\.phil)\b', text):
            return "PhD"
        elif re.search(r'\b(master|m\.s|ms|m\.a|ma|m\.b\.a|mba)\b', text):
            return "Master"
        elif re.search(r'\b(bachelor|b\.s|bs|b\.a|ba|b\.tech|btech|degree)\b', text):
            return "Bachelor"
        else:
            return "None"
            
    @staticmethod
    def calculate_experience_score(exp_years: float, required_exp: float = 3.0) -> float:
        """
        Calculates a score between 0 and 100 based on years of experience relative to requirement.
        """
        if exp_years == 0:
            return 20.0 # Baseline for 0 explicitly found years
            
        if exp_years >= required_exp:
            return 100.0
        else:
            # Proportional score
            return (exp_years / required_exp) * 100.0
            
    @staticmethod
    def calculate_education_score(edu_level: str) -> float:
        """
        Returns a score from 0 to 100 based on education level.
        """
        scores = {
            "PhD": 100.0,
            "Master": 85.0,
            "Bachelor": 70.0,
            "None": 30.0
        }
        return scores.get(edu_level, 30.0)

    @classmethod
    def extract_features(cls, text: str, required_exp: float = 3.0) -> Dict[str, Any]:
        """
        Extracts all features and computes their scores.
        """
        exp_years = cls.extract_years_of_experience(text)
        edu_level = cls.extract_education_level(text)
        
        return {
            "years_of_experience": exp_years,
            "education_level": edu_level,
            "experience_score": cls.calculate_experience_score(exp_years, required_exp),
            "education_score": cls.calculate_education_score(edu_level)
        }
