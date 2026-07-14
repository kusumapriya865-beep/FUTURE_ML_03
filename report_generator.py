import os
import io
import pandas as pd
from typing import Dict, Any, List
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

class ReportGenerator:
    """
    Handles explainable AI (XAI) text generation for scores and export functionality (PDF, CSV, Excel).
    """

    @staticmethod
    def generate_explanation(candidate: Dict[str, Any], jd_skills: set) -> str:
        """
        Generates a human-readable explanation of why the candidate received their score.
        """
        cand_skills = candidate.get('skills_set', set())
        matched = cand_skills.intersection(jd_skills)
        missing = jd_skills - cand_skills
        
        sim_score = candidate.get('similarity', 0.0)
        exp_years = candidate.get('years_of_experience', 0.0)
        edu = candidate.get('education_level', 'None')
        score = candidate.get('Final_Score', 0.0)
        
        exp_str = f"{exp_years} years" if exp_years > 0 else "entry-level experience"
        
        explanation = f"Candidate scored {score}% overall.\n\n"
        explanation += f"• Semantic Similarity: {sim_score}% match to the Job Description text.\n"
        explanation += f"• Skills: Matched {len(matched)} of {len(jd_skills)} required skills.\n"
        explanation += f"• Experience: Has {exp_str}.\n"
        explanation += f"• Education: Highest level matched is {edu}.\n\n"
        
        if missing:
            missing_str = ", ".join(list(missing)[:5])
            if len(missing) > 5:
                missing_str += " and more..."
            explanation += f"Missing Key Skills: {missing_str}"
        else:
            explanation += "Candidate has all requested skills!"
            
        return explanation

    @staticmethod
    def export_to_csv(df: pd.DataFrame) -> bytes:
        """
        Exports the ranked candidates dataframe to CSV bytes.
        """
        if 'skills_set' in df.columns:
            df = df.drop(columns=['skills_set'])
        return df.to_csv(index=False).encode('utf-8')

    @staticmethod
    def export_to_excel(df: pd.DataFrame) -> bytes:
        """
        Exports the ranked candidates dataframe to Excel bytes.
        """
        output = io.BytesIO()
        if 'skills_set' in df.columns:
            df = df.drop(columns=['skills_set'])
            
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='Ranked_Candidates')
        return output.getvalue()

    @staticmethod
    def export_to_pdf(df: pd.DataFrame, top_n: int = 10) -> bytes:
        """
        Exports a beautiful PDF report of the top candidates using ReportLab.
        """
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter)
        styles = getSampleStyleSheet()
        elements = []
        
        # Title
        title_style = styles['Heading1']
        title_style.alignment = 1 # Center
        elements.append(Paragraph("Resume Screening & Ranking Report", title_style))
        elements.append(Spacer(1, 12))
        
        elements.append(Paragraph(f"Top {top_n} Candidates", styles['Heading2']))
        elements.append(Spacer(1, 12))
        
        # Data preparation for table
        display_cols = ['Rank', 'Name', 'Final_Score', 'similarity', 'skill_match', 'years_of_experience']
        available_cols = [col for col in display_cols if col in df.columns]
        
        table_data = [available_cols] # Header row
        
        for _, row in df.head(top_n).iterrows():
            row_data = [str(row[col]) for col in available_cols]
            table_data.append(row_data)
            
        # Create Table
        table = Table(table_data)
        
        # Add Style
        style = TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#2a3f5f")),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor("#f4f4f4")),
            ('TEXTCOLOR', (0, 1), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ])
        table.setStyle(style)
        
        elements.append(table)
        
        # Build PDF
        doc.build(elements)
        return buffer.getvalue()
