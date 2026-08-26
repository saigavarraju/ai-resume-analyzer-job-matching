"""
Skill extraction engine with taxonomy categorization and alias normalization.
"""

import os
import json
import re
from typing import Dict, List, Set, Any, Tuple, Optional

_SKILLS_DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "skills.json")

class SkillExtractor:
    """
    Extracts skills from text using a curated taxonomy, regex boundaries,
    and extensive alias mappings.
    """
    
    def __init__(self, skills_file: Optional[str] = None):
        self.skills_path = skills_file or _SKILLS_DATA_PATH
        self.categories: Dict[str, List[str]] = {}
        self.aliases: Dict[str, str] = {}
        self.canonical_skills: Set[str] = set()
        self.skill_to_category: Dict[str, str] = {}
        self._compiled_patterns: List[Tuple[re.Pattern, str]] = []
        self._load_skills()
        self._build_regex_patterns()
        
    def _load_skills(self) -> None:
        """Load skills and aliases from JSON file."""
        if not os.path.exists(self.skills_path):
            raise FileNotFoundError(f"Skills dictionary file not found at: {self.skills_path}")
            
        with open(self.skills_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        self.categories = data.get("categories", {})
        self.aliases = data.get("aliases", {})
        
        for category, skill_list in self.categories.items():
            for skill in skill_list:
                self.canonical_skills.add(skill)
                self.skill_to_category[skill] = category
                
        # Ensure aliased targets exist in canonical list
        for alias, canonical in self.aliases.items():
            if canonical not in self.skill_to_category:
                # Default to Tools & Methodologies if not found
                self.skill_to_category[canonical] = "Tools & Methodologies"
            self.canonical_skills.add(canonical)
            
    def _build_regex_patterns(self) -> None:
        """
        Compile regular expressions for all canonical skills and aliases.
        Sort by descending length to match longer multi-word phrases first.
        """
        all_terms = []
        
        # Add canonical skills
        for skill in self.canonical_skills:
            all_terms.append((skill, skill))
            
        # Add aliases
        for alias, canonical in self.aliases.items():
            all_terms.append((alias, canonical))
            
        # Sort terms by length descending so "Machine Learning" matches before "Learning"
        all_terms.sort(key=lambda x: len(x[0]), reverse=True)
        
        self._compiled_patterns = []
        for term, canonical in all_terms:
            # Special escaping for tech keywords with symbols (+, #, ., -)
            escaped_term = re.escape(term)
            
            # For short 1-letter terms like 'C' or 'R', enforce strict boundary
            if len(term) == 1:
                pattern_str = rf"(?<![a-zA-Z0-9+#.-]){escaped_term}(?![a-zA-Z0-9+#.-])"
            elif term.endswith("+") or term.endswith("#"):
                pattern_str = rf"(?<![a-zA-Z0-9]){escaped_term}"
            else:
                pattern_str = rf"\b{escaped_term}\b"
                
            try:
                regex = re.compile(pattern_str, re.IGNORECASE)
                self._compiled_patterns.append((regex, canonical))
            except re.error:
                continue

    def extract_skills(self, text: str) -> Dict[str, Any]:
        """
        Extract all matching skills from text and return structured results.
        
        Returns:
            Dict containing:
                - 'skills': List of unique canonical skill names (sorted alphabetically)
                - 'by_category': Dict mapping Category Name -> List of extracted skills
                - 'skill_count': Total unique skills detected
                - 'category_counts': Count of skills per category
        """
        if not text:
            return {
                "skills": [],
                "by_category": {cat: [] for cat in self.categories.keys()},
                "skill_count": 0,
                "category_counts": {cat: 0 for cat in self.categories.keys()}
            }
            
        detected_skills: Set[str] = set()
        
        for regex, canonical in self._compiled_patterns:
            if regex.search(text):
                detected_skills.add(canonical)
                
        # Group by category
        by_category: Dict[str, List[str]] = {cat: [] for cat in self.categories.keys()}
        for skill in detected_skills:
            cat = self.skill_to_category.get(skill, "Other")
            if cat not in by_category:
                by_category[cat] = []
            by_category[cat].append(skill)
            
        # Sort skills in each category
        for cat in by_category:
            by_category[cat].sort()
            
        category_counts = {cat: len(skills) for cat, skills in by_category.items()}
        
        return {
            "skills": sorted(list(detected_skills)),
            "by_category": by_category,
            "skill_count": len(detected_skills),
            "category_counts": category_counts
        }

    def add_custom_skill(self, skill_name: str, category: str = "Tools & Methodologies", aliases: Optional[List[str]] = None) -> None:
        """Dynamically register a new skill and rebuild search patterns."""
        self.canonical_skills.add(skill_name)
        self.skill_to_category[skill_name] = category
        if category not in self.categories:
            self.categories[category] = []
        if skill_name not in self.categories[category]:
            self.categories[category].append(skill_name)
            
        if aliases:
            for alias in aliases:
                self.aliases[alias] = skill_name
                
        self._build_regex_patterns()
