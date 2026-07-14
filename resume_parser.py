import os
import io
import pdfplumber
import docx
import logging
from typing import Union, BinaryIO

# Configure logger
logger = logging.getLogger(__name__)

class ResumeParser:
    """
    A class that extracts text from resumes of different file types:
    PDF, DOCX, and TXT. Supports both file paths and binary streams (BytesIO).
    """

    @staticmethod
    def parse_pdf(file_source: Union[str, BinaryIO]) -> str:
        """
        Parses a PDF file source (file path or BytesIO stream) and returns the extracted text.
        Tries pdfplumber first, then falls back to PyPDF2/pypdf if needed.
        """
        text = ""
        # Try pdfplumber
        try:
            if isinstance(file_source, str):
                with pdfplumber.open(file_source) as pdf:
                    text_list = []
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text_list.append(page_text)
                    text = "\n".join(text_list)
            else:
                # Binary Stream
                with pdfplumber.open(file_source) as pdf:
                    text_list = []
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text_list.append(page_text)
                    text = "\n".join(text_list)
        except Exception as e:
            logger.warning(f"pdfplumber failed: {e}. Attempting fallback to PyPDF2/pypdf.")
            
        # Fallback to PyPDF2/pypdf if pdfplumber extracted nothing or failed
        if not text.strip():
            try:
                # Seek back to start if stream
                if not isinstance(file_source, str) and hasattr(file_source, 'seek'):
                    file_source.seek(0)
                    
                # We try import pypdf or PyPDF2
                try:
                    from pypdf import PdfReader
                except ImportError:
                    from PyPDF2 import PdfReader
                
                reader = PdfReader(file_source)
                text_list = []
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_list.append(page_text)
                text = "\n".join(text_list)
            except Exception as ex:
                logger.error(f"PDF extraction failed completely: {ex}")
                raise ValueError(f"Could not parse PDF file: {ex}")
                
        return text

    @staticmethod
    def parse_docx(file_source: Union[str, BinaryIO]) -> str:
        """
        Parses a DOCX file source (file path or BytesIO stream) and returns the extracted text.
        """
        try:
            if isinstance(file_source, str):
                doc = docx.Document(file_source)
            else:
                if hasattr(file_source, 'seek'):
                    file_source.seek(0)
                doc = docx.Document(io.BytesIO(file_source.read()) if not isinstance(file_source, io.BytesIO) else file_source)
            
            # Read paragraphs
            text_list = [p.text for p in doc.paragraphs]
            
            # Read tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = [cell.text for cell in row.cells]
                    text_list.append(" | ".join(row_text))
                    
            return "\n".join(text_list)
        except Exception as e:
            logger.error(f"DOCX extraction failed: {e}")
            raise ValueError(f"Could not parse DOCX file: {e}")

    @staticmethod
    def parse_txt(file_source: Union[str, BinaryIO]) -> str:
        """
        Parses a TXT file source (file path or BytesIO stream) and returns the extracted text.
        """
        try:
            if isinstance(file_source, str):
                with open(file_source, 'r', encoding='utf-8', errors='ignore') as f:
                    return f.read()
            else:
                if hasattr(file_source, 'seek'):
                    file_source.seek(0)
                # Decode bytes to string
                content = file_source.read()
                if isinstance(content, bytes):
                    return content.decode('utf-8', errors='ignore')
                return content
        except Exception as e:
            logger.error(f"TXT extraction failed: {e}")
            raise ValueError(f"Could not parse TXT file: {e}")

    @classmethod
    def parse(cls, file_source: Union[str, BinaryIO], filename: str = None) -> str:
        """
        Detects file extension and extracts text accordingly.
        
        Args:
            file_source (str | BinaryIO): Path to the file, or file-like stream object.
            filename (str): Name of the file (required if file_source is a stream to resolve format).
            
        Returns:
            str: Raw extracted text.
        """
        # Determine format
        if isinstance(file_source, str):
            _, ext = os.path.splitext(file_source.lower())
        elif filename:
            _, ext = os.path.splitext(filename.lower())
        else:
            raise ValueError("Filename must be provided when parsing a stream.")

        if ext == '.pdf':
            return cls.parse_pdf(file_source)
        elif ext in ['.docx', '.doc']:
            return cls.parse_docx(file_source)
        elif ext == '.txt':
            return cls.parse_txt(file_source)
        else:
            raise ValueError(f"Unsupported file format: {ext}. System accepts PDF, DOCX, and TXT.")
