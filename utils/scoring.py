"""
Scoring engine for Resume-to-Job Compatibility and Resume Quality Evaluation.
"""

from typing import Dict, List, Set, Any, Optional
from utils.similarity import calculate_keyword_similarity, calculate_semantic_similarity
from utils.text_processor import get_text_statistics

DEFAULT_WEIGHTS = {
    "skill_weight": 0.50,
    "semantic_weight": 0.30,
    "keyword_weight": 0.20
}

def calculate_compatibility_score(
    resume_text: str,
    job_text: str,
    resume_skills: List[str],
    job_skills_data: Dict[str, Any],
    weights: Optional[Dict[str, float]] = None
) -> Dict[str, Any]:
    """
    Calculate the transparent compatibility score between a resume and job description.
    
    Args:
        resume_text: Raw or cleaned resume text.
        job_text: Raw or cleaned job description text.
        resume_skills: List of canonical skills detected in the resume.
        job_skills_data: Dict of parsed job skills containing 'required_skills' and 'preferred_skills'.
        weights: Custom weights dict for skill, semantic, and keyword components.
        
    Returns:
        Dict with overall score, individual component scores, matched/missing skill lists, and match tier.
    """
    w = weights or DEFAULT_WEIGHTS
    skill_w = w.get("skill_weight", 0.50)
    sem_w = w.get("semantic_weight", 0.30)
    kw_w = w.get("keyword_weight", 0.20)
    
    resume_skill_set = set(resume_skills)
    
    required_skills = set(job_skills_data.get("required_skills", []))
    preferred_skills = set(job_skills_data.get("preferred_skills", []))
    all_job_skills = set(job_skills_data.get("all_skills", []))
    
    # Target skills for primary match calculation
    target_skills = required_skills if required_skills else all_job_skills
    
    # Identify Matched and Missing Skills
    matched_skills = sorted(list(resume_skill_set.intersection(all_job_skills)))
    missing_skills = sorted(list(all_job_skills - resume_skill_set))
    
    matched_required = sorted(list(resume_skill_set.intersection(target_skills)))
    missing_required = sorted(list(target_skills - resume_skill_set))
    
    matched_preferred = sorted(list(resume_skill_set.intersection(preferred_skills)))
    missing_preferred = sorted(list(preferred_skills - resume_skill_set))
    
    # Skill match score calculation
    if len(target_skills) > 0:
        base_skill_score = (len(matched_required) / len(target_skills)) * 100.0
        # Optional bonus for preferred skills up to 10 extra points (capped at 100)
        bonus = (len(matched_preferred) / len(preferred_skills) * 10.0) if preferred_skills else 0.0
        skill_match_score = min(100.0, base_skill_score + bonus)
    elif len(all_job_skills) > 0:
        skill_match_score = (len(matched_skills) / len(all_job_skills)) * 100.0
    else:
        # Fallback if no specific skills found in job
        skill_match_score = 50.0
        
    # Calculate Keyword Similarity (TF-IDF + Cosine)
    keyword_sim_score = calculate_keyword_similarity(resume_text, job_text)
    
    # Calculate Semantic Similarity (Sentence Transformers + Cosine)
    semantic_sim_score = calculate_semantic_similarity(resume_text, job_text)
    
    # Calculate Weighted Overall Score
    overall_match_score = (
        (skill_w * skill_match_score) +
        (sem_w * semantic_sim_score) +
        (kw_w * keyword_sim_score)
    )
    overall_match_score = round(max(0.0, min(100.0, overall_match_score)), 1)
    skill_match_score = round(skill_match_score, 1)
    semantic_sim_score = round(semantic_sim_score, 1)
    keyword_sim_score = round(keyword_sim_score, 1)
    
    # Determine Match Tier & Badge
    if overall_match_score >= 80:
        match_tier = "Exceptional Match"
        tier_color = "#10b981" # Emerald Green
    elif overall_match_score >= 65:
        match_tier = "Strong Match"
        tier_color = "#3b82f6" # Royal Blue
    elif overall_match_score >= 50:
        match_tier = "Moderate Match"
        tier_color = "#f59e0b" # Amber
    else:
        match_tier = "Low Alignment"
        tier_color = "#ef4444" # Red
        
    return {
        "overall_match_score": overall_match_score,
        "skill_match_score": skill_match_score,
        "semantic_sim_score": semantic_sim_score,
        "keyword_sim_score": keyword_sim_score,
        "weights": {
            "skill": int(skill_w * 100),
            "semantic": int(sem_w * 100),
            "keyword": int(kw_w * 100)
        },
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "matched_required": matched_required,
        "missing_required": missing_required,
        "matched_preferred": matched_preferred,
        "missing_preferred": missing_preferred,
        "total_job_skills_count": len(all_job_skills),
        "matched_skills_count": len(matched_skills),
        "missing_skills_count": len(missing_skills),
        "match_tier": match_tier,
        "tier_color": tier_color
    }

def calculate_resume_quality_score(
    resume_text: str,
    contact_info: Dict[str, str],
    sections: Dict[str, str],
    detected_skills: List[str]
) -> Dict[str, Any]:
    """
    Calculate an objective 0-100 Resume Quality Score based on industry ATS and recruiter rubrics:
    - Section Completeness (30 pts)
    - Quantifiable Metrics & Results (25 pts)
    - Skill Breadth & Depth (25 pts)
    - Length, Formatting & Contact Details (20 pts)
    """
    stats = get_text_statistics(resume_text)
    word_count = stats["word_count"]
    metrics_count = stats["quantifiable_metrics_count"]
    bullet_count = stats["bullet_count"]
    
    score_breakdown = {}
    
    # 1. Section Completeness (Max 30 pts)
    sec_pts = 0
    if sections.get("experience") != "Not detected":
        sec_pts += 10
    if sections.get("education") != "Not detected":
        sec_pts += 8
    if sections.get("skills") != "Not detected":
        sec_pts += 6
    if sections.get("projects") != "Not detected":
        sec_pts += 4
    if sections.get("summary") != "Not detected" or sections.get("certifications") != "Not detected":
        sec_pts += 2
    sec_pts = min(30, sec_pts)
    score_breakdown["section_completeness"] = {"score": sec_pts, "max": 30, "label": "Key Sections Coverage"}
    
    # 2. Quantifiable Impact & Metrics (Max 25 pts)
    # Rewards presence of numbers, percentages, dollar values
    if metrics_count >= 6:
        metric_pts = 25
    elif metrics_count >= 4:
        metric_pts = 20
    elif metrics_count >= 2:
        metric_pts = 14
    elif metrics_count >= 1:
        metric_pts = 8
    else:
        metric_pts = 2
    score_breakdown["quantifiable_metrics"] = {
        "score": metric_pts, 
        "max": 25, 
        "label": f"Quantifiable Metrics ({metrics_count} detected)"
    }
    
    # 3. Skill Breadth & Depth (Max 25 pts)
    num_skills = len(detected_skills)
    if num_skills >= 15:
        skill_pts = 25
    elif num_skills >= 10:
        skill_pts = 20
    elif num_skills >= 6:
        skill_pts = 15
    elif num_skills >= 3:
        skill_pts = 10
    else:
        skill_pts = 5
    score_breakdown["skill_breadth"] = {
        "score": skill_pts, 
        "max": 25, 
        "label": f"Technical Skills Breadth ({num_skills} skills)"
    }
    
    # 4. Contact Info & Format Structure (Max 20 pts)
    contact_pts = 0
    if contact_info.get("email") != "Not detected":
        contact_pts += 5
    if contact_info.get("phone") != "Not detected":
        contact_pts += 5
    if contact_info.get("linkedin") != "Not detected" or contact_info.get("github") != "Not detected":
        contact_pts += 4
        
    # Word count appropriateness (ideal range: 350 - 850 words)
    if 350 <= word_count <= 850:
        length_pts = 6
    elif 250 <= word_count <= 1200:
        length_pts = 4
    else:
        length_pts = 2
        
    format_pts = contact_pts + length_pts
    score_breakdown["contact_formatting"] = {
        "score": format_pts, 
        "max": 20, 
        "label": "Contact & Length Optimization"
    }
    
    total_quality_score = sec_pts + metric_pts + skill_pts + format_pts
    total_quality_score = max(0, min(100, total_quality_score))
    
    # Generate explanations
    feedback_notes = []
    if sec_pts < 25:
        missing_secs = [k.title() for k, v in sections.items() if v == "Not detected" and k in ["experience", "education", "projects", "skills"]]
        if missing_secs:
            feedback_notes.append(f"Add clear section headings for: {', '.join(missing_secs)}.")
    if metric_pts < 18:
        feedback_notes.append("Incorporate more quantifiable achievements (e.g. 'boosted performance by 25%', 'managed 10M+ records').")
    if skill_pts < 18:
        feedback_notes.append("List additional relevant technical libraries, databases, and DevOps tools.")
    if contact_info.get("linkedin") == "Not detected" and contact_info.get("github") == "Not detected":
        feedback_notes.append("Include professional profile links (LinkedIn / GitHub).")
        
    if not feedback_notes:
        feedback_notes.append("Excellent structure, quantifiable impact, and comprehensive skill coverage!")
        
    return {
        "total_quality_score": total_quality_score,
        "breakdown": score_breakdown,
        "feedback_notes": feedback_notes,
        "metrics_found": stats["quantifiable_metrics"]
    }
