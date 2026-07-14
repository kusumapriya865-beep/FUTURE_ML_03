import os

# Base Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESUMES_DIR = os.path.join(DATA_DIR, "resumes")
SAMPLE_RESUMES_DIR = os.path.join(DATA_DIR, "sample_resumes")
MODELS_DIR = os.path.join(BASE_DIR, "models")
NOTEBOOKS_DIR = os.path.join(BASE_DIR, "notebooks")
IMAGES_DIR = os.path.join(BASE_DIR, "images")

# Ensure all directories exist
for directory in [DATA_DIR, RESUMES_DIR, SAMPLE_RESUMES_DIR, MODELS_DIR, NOTEBOOKS_DIR, IMAGES_DIR]:
    os.makedirs(directory, exist_ok=True)

# File Paths
SKILLS_DB_PATH = os.path.join(DATA_DIR, "skills_database.csv")
SAMPLE_JD_PATH = os.path.join(DATA_DIR, "job_description.txt")
EXTRACTED_RESUMES_PATH = os.path.join(DATA_DIR, "extracted_resumes.csv")
TFIDF_VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
RESUME_RANKER_PATH = os.path.join(MODELS_DIR, "resume_ranker.pkl")

# NLP Config
SPACY_MODEL = "en_core_web_sm"

# Scoring weights (must sum up to 1.0)
DEFAULT_WEIGHTS = {
    "cosine_similarity": 0.30,
    "skill_match": 0.40,
    "experience": 0.20,
    "education": 0.10
}

# Skill Categories & Defaults (used if database is not created yet)
DEFAULT_SKILL_CATEGORIES = {
    "Programming Languages": [
        "python", "java", "c++", "c#", "javascript", "typescript", "ruby", "php", 
        "swift", "kotlin", "go", "rust", "scala", "r", "sql", "html", "css"
    ],
    "Frameworks": [
        "react", "angular", "vue", "django", "flask", "spring", "laravel", 
        "express", "asp.net", "fastapi", "next.js", "bootstrap", "tailwind"
    ],
    "Machine Learning": [
        "tensorflow", "pytorch", "scikit-learn", "keras", "xgboost", 
        "pandas", "numpy", "opencv", "matplotlib", "seaborn"
    ],
    "NLP": [
        "spacy", "nltk", "transformers", "bert", "gpt", "word2vec", 
        "gensim", "llm", "langchain", "huggingface"
    ],
    "Cloud & DevOps": [
        "aws", "azure", "gcp", "docker", "kubernetes", "jenkins", 
        "git", "ci/cd", "terraform", "ansible"
    ],
    "Database": [
        "mysql", "mongodb", "postgresql", "sqlite", "redis", "oracle", 
        "cassandra", "dynamodb"
    ],
    "Soft Skills": [
        "leadership", "communication", "problem solving", "teamwork", 
        "time management", "creativity", "adaptability", "critical thinking"
    ]
}
