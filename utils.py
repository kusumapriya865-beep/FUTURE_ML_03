import os
import random
import logging
from config import SAMPLE_RESUMES_DIR, SAMPLE_JD_PATH

from reportlab.pdfgen import canvas
import docx

logger = logging.getLogger(__name__)

SAMPLE_JOB_DESC = """
Machine Learning Engineer

We are looking for a skilled Machine Learning Engineer with 3+ years of experience to join our team.

Responsibilities:
- Build, train, and deploy machine learning models.
- Work closely with data scientists to optimize pipelines.
- Develop NLP and computer vision solutions.
- Collaborate using Agile methodologies.

Requirements:
- Bachelor or Master degree in Computer Science or related field.
- Strong programming skills in Python and C++.
- Experience with TensorFlow, PyTorch, and Scikit-learn.
- Familiarity with NLP tools like spaCy and NLTK.
- Experience deploying models to Cloud platforms (AWS, GCP).
- Database knowledge (PostgreSQL, MongoDB).
- Excellent communication and problem-solving skills.
"""

SAMPLE_CANDIDATES = [
    {
        "name": "Alice Smith",
        "text": "Alice Smith\n\nSoftware Engineer with 4 years of experience.\nEducation: Master of Science in Computer Science.\nSkills: Python, TensorFlow, PyTorch, AWS, SQL, Problem Solving, Communication.\nI have worked extensively with NLP models including BERT and spaCy.",
        "format": "pdf"
    },
    {
        "name": "Bob Johnson",
        "text": "Bob Johnson\n\nData Scientist with 2 years of experience.\nEducation: Bachelor of Science.\nSkills: Python, Scikit-learn, Pandas, PostgreSQL, Machine Learning, Data Analysis, Teamwork.\nExperience in predictive modeling and data visualization using Matplotlib.",
        "format": "docx"
    },
    {
        "name": "Charlie Brown",
        "text": "Charlie Brown\n\nSenior AI Researcher with 10+ years of experience.\nEducation: PhD in Artificial Intelligence.\nSkills: Python, C++, PyTorch, AWS, GCP, Docker, Kubernetes, NLTK, spaCy, Leadership.\nLed a team of 15 engineers to deploy large language models.",
        "format": "pdf"
    },
    {
        "name": "Diana Ross",
        "text": "Diana Ross\n\nBackend Developer with 5 yrs experience.\nEducation: Bachelor degree.\nSkills: Java, Spring, MySQL, MongoDB, AWS, Git, Communication.\nBuilding scalable REST APIs for microservices architecture.",
        "format": "txt"
    },
    {
        "name": "Evan Wright",
        "text": "Evan Wright\n\nML Engineer with 3 years of experience.\nEducation: MS in Data Science.\nSkills: Python, C++, TensorFlow, Scikit-learn, spaCy, PostgreSQL, GCP, Problem Solving.\nDeveloped end-to-end ML pipelines for image recognition.",
        "format": "docx"
    },
    # Generating a mix of 10 more synthetic profiles
    *[{
        "name": f"Candidate {i}",
        "text": f"Candidate {i}\n\nExperience: {random.randint(0, 8)} years of experience in tech.\nEducation: {random.choice(['PhD', 'Master', 'Bachelor', 'High School'])}.\nSkills: {', '.join(random.sample(['Python', 'Java', 'C++', 'TensorFlow', 'PyTorch', 'Scikit-learn', 'AWS', 'GCP', 'PostgreSQL', 'MongoDB', 'React', 'spaCy', 'NLTK', 'Communication', 'Teamwork', 'Leadership'], k=random.randint(4, 9)))}.\nLooking for new opportunities in Machine Learning.",
        "format": random.choice(["pdf", "docx", "txt"])
    } for i in range(6, 16)]
]

def generate_pdf_resume(filepath: str, text: str):
    c = canvas.Canvas(filepath)
    textobject = c.beginText()
    textobject.setTextOrigin(50, 800)
    textobject.setFont("Helvetica", 12)
    for line in text.split('\n'):
        textobject.textLine(line)
    c.drawText(textobject)
    c.save()

def generate_docx_resume(filepath: str, text: str):
    doc = docx.Document()
    for line in text.split('\n'):
        doc.add_paragraph(line)
    doc.save(filepath)

def generate_txt_resume(filepath: str, text: str):
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(text)

def generate_sample_data():
    """
    Generates 15 sample resumes in PDF, DOCX, and TXT formats and 1 job description.
    """
    logger.info("Generating sample dataset...")
    
    # Job Description
    with open(SAMPLE_JD_PATH, 'w', encoding='utf-8') as f:
        f.write(SAMPLE_JOB_DESC.strip())
        
    # Resumes
    for cand in SAMPLE_CANDIDATES:
        name = cand["name"].replace(" ", "_")
        fmt = cand["format"]
        text = cand["text"]
        
        filepath = os.path.join(SAMPLE_RESUMES_DIR, f"{name}.{fmt}")
        
        if fmt == 'pdf':
            generate_pdf_resume(filepath, text)
        elif fmt == 'docx':
            generate_docx_resume(filepath, text)
        else:
            generate_txt_resume(filepath, text)
            
    logger.info(f"Generated {len(SAMPLE_CANDIDATES)} sample resumes in {SAMPLE_RESUMES_DIR}")
