import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
import time

# Internal imports
from config import SAMPLE_JD_PATH
from preprocessing import TextPreprocessor
from resume_parser import ResumeParser
from skill_extractor import SkillExtractor
from feature_engineering import FeatureEngineer
from similarity import SimilarityCalculator
from ranking import CandidateRanker
from report_generator import ReportGenerator
from utils import generate_sample_data, SAMPLE_RESUMES_DIR

# --- Page Config ---
st.set_page_config(page_title="AI Resume Screening System", page_icon="📄", layout="wide")

# --- Custom CSS for Premium UI ---
st.markdown("""
<style>
    .main {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    .metric-card {
        background: linear-gradient(145deg, #1f2937, #111827);
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        text-align: center;
        margin-bottom: 20px;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        background: -webkit-linear-gradient(#3b82f6, #8b5cf6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-title {
        font-size: 1.1rem;
        color: #9CA3AF;
        margin-top: 5px;
    }
    .stButton>button {
        background: linear-gradient(90deg, #3b82f6, #8b5cf6);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(139, 92, 246, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# --- Initialization ---
@st.cache_resource
def load_modules():
    preprocessor = TextPreprocessor()
    extractor = SkillExtractor()
    similarity = SimilarityCalculator()
    ranker = CandidateRanker()
    
    # Generate samples if not present
    if not os.path.exists(SAMPLE_JD_PATH):
        generate_sample_data()
        
    return preprocessor, extractor, similarity, ranker

with st.spinner("Initializing AI Models..."):
    preprocessor, extractor, similarity_calc, ranker = load_modules()

# --- Sidebar ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3135/3135768.png", width=80)
st.sidebar.title("Configuration")

# JD Uploader
st.sidebar.subheader("Job Description")
jd_file = st.sidebar.file_uploader("Upload JD (.txt)", type=["txt"])
default_jd = ""
if os.path.exists(SAMPLE_JD_PATH):
    with open(SAMPLE_JD_PATH, 'r', encoding='utf-8') as f:
        default_jd = f.read()

jd_text_input = st.sidebar.text_area("Or Paste JD Here:", value="" if jd_file else default_jd, height=200)

if jd_file:
    jd_text = jd_file.getvalue().decode("utf-8")
else:
    jd_text = jd_text_input

# Resume Uploader
st.sidebar.subheader("Resumes")
resume_files = st.sidebar.file_uploader("Upload Resumes (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"], accept_multiple_files=True)
use_sample_resumes = st.sidebar.checkbox("Use Sample Resumes", value=True if not resume_files else False)

# Weights Config
st.sidebar.subheader("Scoring Weights")
w_sim = st.sidebar.slider("Semantic Similarity Weight", 0.0, 1.0, 0.3)
w_skill = st.sidebar.slider("Skill Match Weight", 0.0, 1.0, 0.4)
w_exp = st.sidebar.slider("Experience Weight", 0.0, 1.0, 0.2)
w_edu = st.sidebar.slider("Education Weight", 0.0, 1.0, 0.1)

# Normalize weights
total_weight = w_sim + w_skill + w_exp + w_edu
if total_weight > 0:
    ranker.weights = {
        "cosine_similarity": w_sim / total_weight,
        "skill_match": w_skill / total_weight,
        "experience": w_exp / total_weight,
        "education": w_edu / total_weight
    }

# --- Main Content ---
st.title("🚀 AI-Powered Resume Screening & Ranking")
st.markdown("Automate candidate evaluation using NLP and Machine Learning.")

if st.sidebar.button("Run Analysis", use_container_width=True):
    if not jd_text.strip():
        st.error("Please provide a Job Description.")
        st.stop()
        
    resumes_to_process = []
    
    # Collect files
    if resume_files:
        for f in resume_files:
            resumes_to_process.append({'name': f.name, 'source': f, 'is_path': False})
    elif use_sample_resumes and os.path.exists(SAMPLE_RESUMES_DIR):
        for fname in os.listdir(SAMPLE_RESUMES_DIR):
            if fname.endswith(('.pdf', '.docx', '.txt')):
                path = os.path.join(SAMPLE_RESUMES_DIR, fname)
                resumes_to_process.append({'name': fname, 'source': path, 'is_path': True})
                
    if not resumes_to_process:
        st.error("No resumes found to process.")
        st.stop()

    with st.spinner("Parsing resumes and running AI analysis..."):
        # Process JD
        jd_clean = preprocessor.clean_text(jd_text)
        jd_skills_dict = extractor.extract_skills(jd_clean)
        jd_skills = extractor.get_all_skills_flat(jd_skills_dict)
        
        candidates_data = []
        all_texts = [jd_clean]
        
        # Process each resume
        progress_bar = st.progress(0)
        for i, res_info in enumerate(resumes_to_process):
            try:
                # 1. Parse
                raw_text = ResumeParser.parse(res_info['source'], filename=res_info['name'])
                clean_text = preprocessor.clean_text(raw_text)
                all_texts.append(clean_text)
                
                # 2. Extract Skills
                cand_skills_dict = extractor.extract_skills(clean_text)
                cand_skills = extractor.get_all_skills_flat(cand_skills_dict)
                
                # Skill Match %
                if jd_skills:
                    matched_skills = cand_skills.intersection(jd_skills)
                    skill_match_pct = (len(matched_skills) / len(jd_skills)) * 100
                else:
                    skill_match_pct = 100.0 if cand_skills else 0.0
                    
                # 3. Extract Features
                features = FeatureEngineer.extract_features(clean_text)
                
                candidates_data.append({
                    'Name': res_info['name'],
                    'clean_text': clean_text,
                    'skills_set': cand_skills,
                    'skill_match': skill_match_pct,
                    **features
                })
            except Exception as e:
                st.error(f"Error processing {res_info['name']}: {e}")
            progress_bar.progress((i + 1) / len(resumes_to_process))
            
        # 4. Calculate Similarity
        # Fit vectorizer on current batch if we want context of this batch, or just use pre-trained.
        similarity_calc.fit(all_texts)
        for cand in candidates_data:
            cand['similarity'] = similarity_calc.calculate_similarity(cand['clean_text'], jd_clean)
            
        # 5. Rank
        df_ranked = ranker.rank_candidates(candidates_data)
        st.session_state['df_ranked'] = df_ranked
        st.session_state['jd_skills'] = jd_skills
        time.sleep(0.5)
        progress_bar.empty()

# --- Results Dashboard ---
if 'df_ranked' in st.session_state and not st.session_state['df_ranked'].empty:
    df = st.session_state['df_ranked']
    jd_skills = st.session_state['jd_skills']
    
    # 1. Metric Cards
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(df)}</div>
            <div class="metric-title">Candidates Analyzed</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        top_name = df.iloc[0]['Name'] if not df.empty else "N/A"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="font-size: 1.8rem;">{top_name}</div>
            <div class="metric-title">Top Candidate</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        avg_score = df['Final_Score'].mean()
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{avg_score:.1f}%</div>
            <div class="metric-title">Average Score</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.divider()
    
    # 2. Main Table & Tabs
    tab1, tab2, tab3 = st.tabs(["🏆 Leaderboard", "📊 Analytics", "🧠 Explainable AI"])
    
    with tab1:
        st.subheader("Candidate Rankings")
        display_cols = ['Rank', 'Name', 'Final_Score', 'similarity', 'skill_match', 'years_of_experience', 'education_level']
        st.dataframe(df[display_cols].style.background_gradient(subset=['Final_Score'], cmap='viridis'), use_container_width=True)
        
        # Export Buttons
        st.markdown("### Export Reports")
        c1, c2, c3 = st.columns(3)
        c1.download_button("📥 Download CSV", ReportGenerator.export_to_csv(df), "ranked_candidates.csv", "text/csv", use_container_width=True)
        c2.download_button("📥 Download Excel", ReportGenerator.export_to_excel(df), "ranked_candidates.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
        c3.download_button("📄 Download PDF Report", ReportGenerator.export_to_pdf(df), "screening_report.pdf", "application/pdf", use_container_width=True)
        
    with tab2:
        st.subheader("Data Insights")
        colA, colB = st.columns(2)
        
        with colA:
            # Score Distribution
            fig1 = px.bar(df, x='Name', y='Final_Score', title="Candidate Scores", color='Final_Score', color_continuous_scale='Bluered_r')
            st.plotly_chart(fig1, use_container_width=True)
            
        with colB:
            # Skill Gaps (Overall)
            all_cand_skills = set()
            for s in df['skills_set']:
                all_cand_skills.update(s)
            missing = jd_skills - all_cand_skills
            
            coverage = len(jd_skills) - len(missing)
            fig2 = px.pie(values=[coverage, len(missing)], names=['Covered Skills', 'Missing Skills'], title="Overall Skill Coverage", hole=0.4, color_discrete_sequence=['#10b981', '#ef4444'])
            st.plotly_chart(fig2, use_container_width=True)
            
    with tab3:
        st.subheader("Understand the Score")
        selected_cand_name = st.selectbox("Select a Candidate to inspect:", df['Name'].tolist())
        cand_row = df[df['Name'] == selected_cand_name].iloc[0].to_dict()
        
        col_xai1, col_xai2 = st.columns([2, 1])
        with col_xai1:
            st.markdown("### AI Breakdown")
            explanation = ReportGenerator.generate_explanation(cand_row, jd_skills)
            # Format nicely
            st.info(explanation)
            
        with col_xai2:
            st.markdown("### Feature Breakdown")
            spider_df = pd.DataFrame(dict(
                r=[cand_row['similarity'], cand_row['skill_match'], cand_row['experience_score'], cand_row['education_score']],
                theta=['Semantic Sim', 'Skill Match', 'Experience', 'Education']
            ))
            fig = px.line_polar(spider_df, r='r', theta='theta', line_close=True, range_r=[0, 100])
            fig.update_traces(fill='toself', line_color='#8b5cf6')
            st.plotly_chart(fig, use_container_width=True)
else:
    st.info("👈 Please configure the sidebar and click **Run Analysis** to see results.")
