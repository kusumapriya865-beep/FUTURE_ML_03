import os
import csv
import logging
import spacy
from spacy.matcher import PhraseMatcher
from typing import Dict, List, Set
from collections import defaultdict
import re

from config import SKILLS_DB_PATH, DEFAULT_SKILL_CATEGORIES, SPACY_MODEL

logger = logging.getLogger(__name__)

class SkillExtractor:
    """
    Extracts skills from text based on a predefined skills database and categorized rules.
    """
    
    def __init__(self, spacy_model: str = SPACY_MODEL, skills_db_path: str = SKILLS_DB_PATH):
        self.skills_db_path = skills_db_path
        
        try:
            self.nlp = spacy.load(spacy_model)
        except OSError:
            logger.warning(f"spaCy model '{spacy_model}' not found. Downloading...")
            spacy.cli.download(spacy_model)
            self.nlp = spacy.load(spacy_model)
            
        self.matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        self.skills_dict = self._load_or_create_skills_db()
        self._build_matcher()

    def _load_or_create_skills_db(self) -> Dict[str, List[str]]:
        """
        Loads the skills database from CSV. If not present, creates it using DEFAULT_SKILL_CATEGORIES.
        Returns a dictionary mapping Category -> List of Skills.
        """
        if not os.path.exists(self.skills_db_path):
            logger.info(f"Skills DB not found at {self.skills_db_path}. Creating from defaults.")
            os.makedirs(os.path.dirname(self.skills_db_path), exist_ok=True)
            with open(self.skills_db_path, mode='w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(["Category", "Skill"])
                for category, skills in DEFAULT_SKILL_CATEGORIES.items():
                    for skill in skills:
                        writer.writerow([category, skill])
            return DEFAULT_SKILL_CATEGORIES

        skills_dict = defaultdict(list)
        try:
            with open(self.skills_db_path, mode='r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    category = row.get("Category", "Other")
                    skill = row.get("Skill", "").strip().lower()
                    if skill:
                        skills_dict[category].append(skill)
            return dict(skills_dict)
        except Exception as e:
            logger.error(f"Failed to read skills DB: {e}")
            return DEFAULT_SKILL_CATEGORIES

    def _build_matcher(self):
        """
        Builds the spaCy PhraseMatcher with terms from the skills dictionary.
        """
        for category, skills in self.skills_dict.items():
            patterns = [self.nlp.make_doc(skill) for skill in skills]
            self.matcher.add(category, patterns)

    def extract_skills(self, text: str) -> Dict[str, Set[str]]:
        """
        Extracts skills from text and groups them by category.
        
        Args:
            text (str): The raw resume text.
            
        Returns:
            Dict[str, Set[str]]: A dictionary mapping Category -> Set of extracted skills.
        """
        if not text:
            return {}
            
        extracted = defaultdict(set)
        
        # We need a lightly cleaned text to preserve things like C++ which phrase matcher might struggle with
        # if tokenized weirdly.
        text_lower = text.lower()
        
        # 1. Regex fallbacks for special characters that spaCy might mis-tokenize
        # E.g., C++, C#, .NET
        special_skills = {
            "c++": r"\bc\+\+\b",
            "c#": r"\bc#\b",
            ".net": r"\.net\b",
            "asp.net": r"\basp\.net\b"
        }
        
        for skill, pattern in special_skills.items():
            if re.search(pattern, text_lower):
                # Find which category this belongs to
                for cat, skills in self.skills_dict.items():
                    if skill in skills:
                        extracted[cat].add(skill)
        
        # 2. Use spaCy PhraseMatcher
        doc = self.nlp(text_lower)
        matches = self.matcher(doc)
        
        for match_id, start, end in matches:
            category = self.nlp.vocab.strings[match_id]
            skill = doc[start:end].text
            extracted[category].add(skill)
            
        return dict(extracted)
        
    def get_all_skills_flat(self, extracted_skills: Dict[str, Set[str]]) -> Set[str]:
        """
        Flattens the categorized skills dict into a single set of skills.
        """
        flat_skills = set()
        for skills in extracted_skills.values():
            flat_skills.update(skills)
        return flat_skills
