"""
Resume parser module for extracting text and structured sections from PDF, DOCX, and raw text.
"""

import io
import re
from typing import Dict, Any, List, Optional, Union
from utils.text_processor import clean_text

class ResumeParser:
    """
    Extracts text and identifies structured candidate details from resumes.
    """
    
    # Common section header patterns
    SECTION_PATTERNS = {
        "education": r"(?i)(?:^|\n)\s*(?:education|academic background|academics|educational qualifications|degrees?)\s*[:\n-]",
        "experience": r"(?i)(?:^|\n)\s*(?:work experience|professional experience|employment history|experience|internships?|work history)\s*[:\n-]",
        "projects": r"(?i)(?:^|\n)\s*(?:projects|technical projects|academic projects|key projects|personal projects)\s*[:\n-]",
        "skills": r"(?i)(?:^|\n)\s*(?:technical skills|skills & expertise|skills|core competencies|technologies|tools & technologies)\s*[:\n-]",
        "certifications": r"(?i)(?:^|\n)\s*(?:certifications?|licenses|courses & certifications|professional certificates)\s*[:\n-]",
        "achievements": r"(?i)(?:^|\n)\s*(?:achievements|honors & awards|awards|accomplishments)\s*[:\n-]",
        "summary": r"(?i)(?:^|\n)\s*(?:professional summary|summary|objective|career objective|about me|profile)\s*[:\n-]"
    }

    @staticmethod
    def extract_text_from_pdf(file_input: Union[str, bytes, io.BytesIO]) -> str:
        """
        Extract text from PDF file path or byte stream using pdfplumber with pypdf fallback.
        """
        text = ""
        # Convert bytes to BytesIO if necessary
        if isinstance(file_input, bytes):
            file_input = io.BytesIO(file_input)
            
        # Try pdfplumber first
        try:
            import pdfplumber
            with pdfplumber.open(file_input) as pdf:
                for page in pdf.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text += extracted + "\n"
            if text.strip():
                return clean_text(text)
        except Exception:
            pass
            
        # Fallback to pypdf / PyPDF2
        if isinstance(file_input, io.BytesIO):
            file_input.seek(0)
            
        try:
            try:
                import pypdf
                reader = pypdf.PdfReader(file_input)
            except ImportError:
                import PyPDF2 as pypdf
                reader = pypdf.PdfReader(file_input)
                
            for page in reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
        except Exception as e:
            raise ValueError(f"Failed to extract text from PDF: {str(e)}")
            
        if not text.strip():
            raise ValueError("The uploaded PDF appears to be empty or contains only scanned images without extractable text.")
            
        return clean_text(text)

    @staticmethod
    def extract_text_from_docx(file_input: Union[str, bytes, io.BytesIO]) -> str:
        """
        Extract text from DOCX file path or byte stream using python-docx.
        """
        if isinstance(file_input, bytes):
            file_input = io.BytesIO(file_input)
            
        try:
            import docx
            doc = docx.Document(file_input)
            full_text = []
            
            # Extract paragraphs
            for para in doc.paragraphs:
                if para.text.strip():
                    full_text.append(para.text)
                    
            # Extract table cells
            for table in doc.tables:
                for row in table.rows:
                    row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if row_text:
                        full_text.append(" | ".join(row_text))
                        
            text = "\n".join(full_text)
            if not text.strip():
                raise ValueError("The uploaded DOCX file is empty.")
            return clean_text(text)
        except Exception as e:
            raise ValueError(f"Failed to extract text from DOCX: {str(e)}")

    @classmethod
    def extract_contact_info(cls, text: str) -> Dict[str, str]:
        """
        Extract candidate name, email, phone, and links from text.
        """
        # Email extraction
        email_match = re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", text)
        email = email_match.group(0) if email_match else "Not detected"
        
        # Phone extraction (standard formats including international, dashes, parentheses)
        phone_match = re.search(r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b", text)
        phone = phone_match.group(0) if phone_match else "Not detected"
        
        # LinkedIn extraction
        linkedin_match = re.search(r"(?:https?:\/\/)?(?:www\.)?linkedin\.com\/in\/[A-Za-z0-9_-]+", text, re.IGNORECASE)
        linkedin = linkedin_match.group(0) if linkedin_match else "Not detected"
        
        # GitHub extraction
        github_match = re.search(r"(?:https?:\/\/)?(?:www\.)?github\.com\/[A-Za-z0-9_-]+", text, re.IGNORECASE)
        github = github_match.group(0) if github_match else "Not detected"
        
        # Name heuristic: scan first 5 lines for a clean 2-4 word title-cased or uppercase name
        name = "Not detected"
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        for line in lines[:5]:
            # Skip lines containing email, phone, web links, or section keywords
            if "@" in line or "http" in line or "linkedin" in line or "github" in line or "resume" in line.lower() or "curriculum" in line.lower():
                continue
            words = line.split()
            if 2 <= len(words) <= 4:
                # Check if all words are alphabetic (allowing periods for initials)
                clean_words = [w for w in words if w.isalpha() or w.replace(".", "").isalpha()]
                if len(clean_words) == len(words):
                    # Check if all uppercase or titlecase
                    if all(w.isupper() for w in words) or all(w[0].isupper() for w in words):
                        name = " ".join(clean_words).title()
                        break
                
        return {
            "name": name,
            "email": email,
            "phone": phone,
            "linkedin": linkedin,
            "github": github
        }

    @classmethod
    def segment_sections(cls, text: str) -> Dict[str, str]:
        """
        Segment the resume into recognized sections.
        """
        sections: Dict[str, str] = {
            "summary": "Not detected",
            "education": "Not detected",
            "experience": "Not detected",
            "projects": "Not detected",
            "skills": "Not detected",
            "certifications": "Not detected",
            "achievements": "Not detected"
        }
        
        # Find start indices of all matching sections
        matches = []
        for sec_name, pattern in cls.SECTION_PATTERNS.items():
            for m in re.finditer(pattern, text):
                matches.append((m.start(), sec_name, m.end()))
                
        if not matches:
            return sections
            
        # Sort matches by position in the document
        matches.sort(key=lambda x: x[0])
        
        for i, (start_idx, sec_name, end_header_idx) in enumerate(matches):
            next_start_idx = matches[i + 1][0] if i + 1 < len(matches) else len(text)
            content = text[end_header_idx:next_start_idx].strip()
            if content:
                # If section already had content, append or keep longer
                if sections[sec_name] == "Not detected" or len(content) > len(sections[sec_name]):
                    sections[sec_name] = content
                    
        return sections

    @classmethod
    def parse_resume(cls, text: str) -> Dict[str, Any]:
        """
        Parse raw resume text into full metadata and structured segments.
        """
        cleaned = clean_text(text)
        contact = cls.extract_contact_info(cleaned)
        sections = cls.segment_sections(cleaned)
        
        return {
            "raw_text": cleaned,
            "contact": contact,
            "sections": sections,
            "detected_sections_list": [k for k, v in sections.items() if v != "Not detected"]
        }
