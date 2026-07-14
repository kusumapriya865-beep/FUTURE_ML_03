import os
import logging
import sys

# Configure basic logging to console
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

from utils import generate_sample_data
from config import SAMPLE_RESUMES_DIR, SAMPLE_JD_PATH
from preprocessing import TextPreprocessor
from resume_parser import ResumeParser
from skill_extractor import SkillExtractor
from feature_engineering import FeatureEngineer
from similarity import SimilarityCalculator
from ranking import CandidateRanker
from report_generator import ReportGenerator

def run_tests():
    print("--- 1. Testing Sample Data Generation ---")
    generate_sample_data()
    if not os.path.exists(SAMPLE_JD_PATH):
        print("FAIL: JD not generated.")
        sys.exit(1)
        
    print("--- 2. Testing Preprocessor & NLP Init ---")
    preprocessor = TextPreprocessor()
    jd_raw = open(SAMPLE_JD_PATH, 'r', encoding='utf-8').read()
    jd_clean = preprocessor.clean_text(jd_raw)
    
    print("--- 3. Testing Skill Extractor ---")
    extractor = SkillExtractor()
    jd_skills_dict = extractor.extract_skills(jd_clean)
    jd_skills = extractor.get_all_skills_flat(jd_skills_dict)
    
    print(f"Extracted {len(jd_skills)} skills from JD.")
    
    print("--- 4. Testing Parser & Feature Engineering ---")
    candidates_data = []
    all_texts = [jd_clean]
    
    files = [f for f in os.listdir(SAMPLE_RESUMES_DIR) if f.endswith(('.pdf', '.docx', '.txt'))]
    if not files:
        print("FAIL: No resumes generated.")
        sys.exit(1)
        
    for f in files[:3]: # test on 3
        path = os.path.join(SAMPLE_RESUMES_DIR, f)
        raw_text = ResumeParser.parse(path)
        clean_text = preprocessor.clean_text(raw_text)
        all_texts.append(clean_text)
        
        cand_skills_dict = extractor.extract_skills(clean_text)
        cand_skills = extractor.get_all_skills_flat(cand_skills_dict)
        match_pct = (len(cand_skills.intersection(jd_skills)) / len(jd_skills)) * 100 if jd_skills else 100
        
        features = FeatureEngineer.extract_features(clean_text)
        
        candidates_data.append({
            'Name': f,
            'clean_text': clean_text,
            'skills_set': cand_skills,
            'skill_match': match_pct,
            **features
        })
        
    print("--- 5. Testing Similarity & Ranking ---")
    sim_calc = SimilarityCalculator()
    sim_calc.fit(all_texts)
    
    for cand in candidates_data:
        cand['similarity'] = sim_calc.calculate_similarity(cand['clean_text'], jd_clean)
        
    ranker = CandidateRanker()
    df = ranker.rank_candidates(candidates_data)
    print(df[['Rank', 'Name', 'Final_Score', 'similarity', 'experience_score']])
    
    print("--- 6. Testing Reporting ---")
    if not df.empty:
        pdf_bytes = ReportGenerator.export_to_pdf(df)
        csv_bytes = ReportGenerator.export_to_csv(df)
        print(f"Generated PDF of {len(pdf_bytes)} bytes and CSV of {len(csv_bytes)} bytes.")
        
    print("SUCCESS: All System Tests Passed!")

if __name__ == "__main__":
    run_tests()
