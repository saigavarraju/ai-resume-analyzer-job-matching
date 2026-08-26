"""
Job description parser module for extracting requirements, experience levels, and skills.
"""

import re
from typing import Dict, Any, List, Set, Optional
from utils.text_processor import clean_text
from utils.skill_extractor import SkillExtractor

class JobParser:
    """
    Parses and analyzes job descriptions to extract requirements, qualifications, and skills.
    """

    EXPERIENCE_PATTERNS = [
        r"(?i)(\d+\+?\s*(?:to\s*\d+)?\s*(?:years?|yrs?)(?:\s+of)?\s+(?:professional\s+|relevant\s+|industry\s+)?experience(?:\s+in\s+[^.\n]+)?)",
        r"(?i)(entry[- ]level|mid[- ]level|senior[- ]level|lead|staff|principal|junior|internship)"
    ]

    EDUCATION_PATTERNS = [
        r"(?i)(?:bachelor'?s?|master'?s?|ph\.?d\.?|doctorate|b\.?s\.?|m\.?s\.?|b\.?tech|m\.?tech|bba|mba)(?:\s+(?:degree|in|of)\s+[A-Za-z\s,/]+)?",
    ]

    SECTION_HEADERS = {
        "required": r"(?i)(?:^|\n)\s*(?:required qualifications?|requirements?|minimum qualifications?|what you('ll| will) need|must have|what we are looking for|basic qualifications?)\s*[:\n-]",
        "preferred": r"(?i)(?:^|\n)\s*(?:preferred qualifications?|nice to have|bonus points|preferred skills?|additional qualifications?|desired skills?)\s*[:\n-]",
        "responsibilities": r"(?i)(?:^|\n)\s*(?:responsibilities|what you('ll| will) do|key responsibilities|duties|role & responsibilities|the role)\s*[:\n-]"
    }

    def __init__(self, skill_extractor: Optional[SkillExtractor] = None):
        self.skill_extractor = skill_extractor or SkillExtractor()

    def parse_job_description(self, text: str) -> Dict[str, Any]:
        """
        Parse raw job description into structured requirements and extracted skills.
        """
        cleaned = clean_text(text)
        if not cleaned:
            return {
                "raw_text": "",
                "experience_requirements": [],
                "education_requirements": [],
                "sections": {"required": "", "preferred": "", "responsibilities": ""},
                "skills": {
                    "all_skills": [],
                    "required_skills": [],
                    "preferred_skills": [],
                    "by_category": {}
                }
            }

        # Extract experience requirements
        exp_reqs: Set[str] = set()
        for pat in self.EXPERIENCE_PATTERNS:
            for m in re.finditer(pat, cleaned):
                match_str = m.group(0).strip()
                if len(match_str) > 3:
                    exp_reqs.add(match_str)

        # Extract education requirements
        edu_reqs: Set[str] = set()
        for pat in self.EDUCATION_PATTERNS:
            for m in re.finditer(pat, cleaned):
                match_str = m.group(0).strip()
                if len(match_str) > 2:
                    edu_reqs.add(match_str)

        # Segment sections (Required vs Preferred vs Responsibilities)
        sections = self._segment_job_sections(cleaned)

        # Extract skills across all text
        all_skills_data = self.skill_extractor.extract_skills(cleaned)
        all_skills = all_skills_data["skills"]
        by_category = all_skills_data["by_category"]

        # If explicit required and preferred sections exist, segment skills
        required_skills: Set[str] = set()
        preferred_skills: Set[str] = set()

        if sections["required"]:
            req_data = self.skill_extractor.extract_skills(sections["required"])
            required_skills.update(req_data["skills"])

        if sections["preferred"]:
            pref_data = self.skill_extractor.extract_skills(sections["preferred"])
            preferred_skills.update(pref_data["skills"])

        # If no explicit sections were parsed, treat all extracted skills as required
        if not required_skills and not preferred_skills:
            required_skills = set(all_skills)
        elif not required_skills and preferred_skills:
            required_skills = set(all_skills) - preferred_skills
        elif required_skills and not preferred_skills:
            preferred_skills = set(all_skills) - required_skills

        return {
            "raw_text": cleaned,
            "experience_requirements": sorted(list(exp_reqs)),
            "education_requirements": sorted(list(edu_reqs)),
            "sections": sections,
            "skills": {
                "all_skills": all_skills,
                "required_skills": sorted(list(required_skills)),
                "preferred_skills": sorted(list(preferred_skills)),
                "by_category": by_category
            }
        }

    def _segment_job_sections(self, text: str) -> Dict[str, str]:
        """Segment job description into required, preferred, and responsibilities blocks."""
        sections = {"required": "", "preferred": "", "responsibilities": ""}
        matches = []

        for sec_name, pattern in self.SECTION_HEADERS.items():
            for m in re.finditer(pattern, text):
                matches.append((m.start(), sec_name, m.end()))

        if not matches:
            return sections

        matches.sort(key=lambda x: x[0])

        for i, (start_idx, sec_name, end_header_idx) in enumerate(matches):
            next_start_idx = matches[i + 1][0] if i + 1 < len(matches) else len(text)
            content = text[end_header_idx:next_start_idx].strip()
            if content:
                sections[sec_name] = content

        return sections
