# Resume Screening and Candidate Ranking System 🚀

![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)
![License MIT](https://img.shields.io/badge/license-MIT-green.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)

An end-to-end, AI-powered Resume Screening and Candidate Ranking System designed to automate and enhance the recruitment process. This system leverages advanced Natural Language Processing (NLP) and Machine Learning techniques to extract skills, compute semantic similarity, evaluate experience, and rank candidates objectively against a Job Description.

## 🌟 Features

- **Robust Multi-format Parsing:** Seamlessly extracts text from `PDF`, `DOCX`, and `TXT` files (using `pdfplumber`, `PyPDF2`, `python-docx`).
- **Intelligent Preprocessing:** Cleans and normalizes text, removes stopwords, and performs lemmatization using `spaCy` and `NLTK`.
- **Advanced Skill Extraction:** Automatically detects and categorizes technical skills, frameworks, and soft skills using a customizable skills database and spaCy's `PhraseMatcher`.
- **Automated Feature Engineering:** Programmatically extracts candidate's Years of Experience and highest Education Level.
- **Semantic Text Similarity:** Employs `TF-IDF` and `Cosine Similarity` to evaluate how closely a resume matches the job description.
- **Machine Learning Ranking:** Utilizes a `RandomForestRegressor` to compute an objective, final ranking score.
- **Explainable AI (XAI):** Provides human-readable breakdowns explaining *why* a candidate received a specific score and highlights missing critical skills.
- **Interactive Dashboard:** Beautiful, dark-mode Streamlit dashboard with interactive Plotly charts, data tables, and radar plots.
- **Professional Exports:** Download ranking reports in CSV, Excel, or formatted PDF documents.

## 📂 Project Structure

```text
Resume-Screening-System/
│
├── data/
│   ├── resumes/              # User-uploaded resumes
│   ├── sample_resumes/       # Auto-generated sample resumes (PDF, DOCX, TXT)
│   ├── job_description.txt   # Target Job Description
│   └── skills_database.csv   # Categorized skills taxonomy
│
├── models/
│   ├── tfidf_vectorizer.pkl  # Trained TF-IDF Vectorizer
│   └── resume_ranker.pkl     # Trained ML Ranking Model
│
├── notebooks/
│   ├── EDA.ipynb             # Exploratory Data Analysis
│   └── Resume_Analysis.ipynb # Prototyping & Model Training
│
├── app.py                    # Streamlit Dashboard (Main Entry Point)
├── config.py                 # Configuration and Scoring Weights
├── feature_engineering.py    # Experience and Education Extraction
├── preprocessing.py          # NLP Text Cleaning and Tokenization
├── ranking.py                # ML Model and Rule-Based Scoring
├── report_generator.py       # XAI Explanations & PDF/CSV/Excel Exports
├── resume_parser.py          # PDF/DOCX/TXT Parsers
├── skill_extractor.py        # SpaCy-based Skill Phrase Matcher
├── test_system.py            # Automated Unit/Integration Tests
├── utils.py                  # Dataset Bootstrapping & Helpers
│
├── requirements.txt          # Python Dependencies
├── README.md                 # Project Documentation
└── LICENSE                   # MIT License
```

## ⚙️ Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/Resume-Screening-System.git
   cd Resume-Screening-System
   ```

2. **Create and activate a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   *(Note: The system will automatically download the necessary spaCy `en_core_web_sm` model and NLTK data on first run if they are not already installed.)*

## 🚀 Usage

### 1. Launch the Dashboard
Run the Streamlit application:
```bash
streamlit run app.py
```

### 2. How to Use
1. **Configure Weights:** On the left sidebar, adjust the scoring weights (Similarity, Skills, Experience, Education).
2. **Upload Job Description:** Upload a `.txt` file or paste the Job Description directly in the text area.
3. **Upload Resumes:** Select one or multiple `.pdf`, `.docx`, or `.txt` resumes. (If none are uploaded, the system will use the auto-generated sample dataset).
4. **Run Analysis:** Click **Run Analysis** to process the resumes.
5. **Explore Results:** 
   - View the **Leaderboard** table.
   - Click the **Analytics** tab to view score distribution and skill gap coverage.
   - Click the **Explainable AI** tab to select a candidate and read a detailed breakdown of their score.
6. **Export:** Download the results as a professional PDF report, CSV, or Excel file from the Leaderboard tab.

## 🧪 Testing

To run the automated backend test suite and generate synthetic sample data:
```bash
python test_system.py
```
This script will verify parsing, NLP extraction, model training, and PDF generation.

## 🔮 Future Improvements
- **LLM Integration:** Integrate OpenAI/Llama-3 for deeper context understanding and generative resume summaries.
- **Advanced Experience Parsing:** Utilize named entity recognition (NER) specifically trained on resume layouts for highly accurate date extraction.
- **Bias Mitigation:** Implement anonymization features to strip names/genders before processing to ensure unbiased screening.

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
