"""
Recommendation and candidate strength/weakness analysis engine with optional LLM integration.
"""

import os
from typing import Dict, List, Any, Optional

def generate_strengths_and_weaknesses(
    resume_data: Dict[str, Any],
    job_data: Dict[str, Any],
    compatibility_data: Dict[str, Any],
    quality_data: Dict[str, Any]
) -> Dict[str, List[str]]:
    """
    Generate dynamic, evidence-grounded candidate strengths and weak areas.
    """
    strengths: List[str] = []
    weaknesses: List[str] = []
    
    matched_skills = compatibility_data.get("matched_skills", [])
    missing_skills = compatibility_data.get("missing_skills", [])
    missing_required = compatibility_data.get("missing_required", [])
    overall_score = compatibility_data.get("overall_match_score", 0)
    semantic_score = compatibility_data.get("semantic_sim_score", 0)
    
    sections = resume_data.get("sections", {})
    contact = resume_data.get("contact", {})
    metrics = quality_data.get("metrics_found", [])
    
    # Analyze Strengths
    if len(matched_skills) >= 5:
        top_skills = ", ".join(matched_skills[:4])
        strengths.append(f"Strong technical alignment with key requirements: **{top_skills}**.")
        
    if semantic_score >= 65:
        strengths.append("High semantic alignment between past experience descriptions and job responsibilities.")
        
    if len(metrics) >= 3:
        strengths.append(f"Strong focus on quantifiable results and business impact ({len(metrics)}+ metrics detected such as {', '.join(metrics[:2])}).")
        
    if sections.get("projects") != "Not detected" and sections.get("experience") != "Not detected":
        strengths.append("Well-rounded portfolio showcasing both practical industry experience and applied technical projects.")
        
    if contact.get("github") != "Not detected" or contact.get("linkedin") != "Not detected":
        strengths.append("Includes verified professional links (GitHub / LinkedIn) for portfolio inspection.")
        
    if not strengths:
        strengths.append("Candidate demonstrates foundational technical vocabulary and relevant educational background.")
        
    # Analyze Weaknesses / Gaps
    if missing_required:
        top_missing = ", ".join(missing_required[:4])
        weaknesses.append(f"Missing core mandatory qualifications requested in the job description: **{top_missing}**.")
    elif missing_skills:
        top_missing = ", ".join(missing_skills[:3])
        weaknesses.append(f"Lacks secondary or preferred technologies mentioned by the employer: **{top_missing}**.")
        
    if len(metrics) < 2:
        weaknesses.append("Descriptions lack measurable impact metrics (e.g. percentages, scale, speed improvements, or dollar values).")
        
    if sections.get("certifications") == "Not detected":
        weaknesses.append("No industry certifications or specialized credentials were recognized.")
        
    if semantic_score < 50:
        weaknesses.append("Resume terminology and narrative structure diverge from the target job role's domain vocabulary.")
        
    if not weaknesses:
        weaknesses.append("Minor gaps only; resume already aligns closely with the employer's baseline expectations.")
        
    return {
        "strengths": strengths,
        "weaknesses": weaknesses
    }

def generate_actionable_recommendations(
    resume_data: Dict[str, Any],
    job_data: Dict[str, Any],
    compatibility_data: Dict[str, Any],
    quality_data: Dict[str, Any],
    use_llm: bool = True
) -> Dict[str, Any]:
    """
    Generate tailored, actionable resume improvement steps.
    Uses rule-based NLP engine by default and optionally upgrades with LLM if API key is present.
    """
    matched_skills = compatibility_data.get("matched_skills", [])
    missing_skills = compatibility_data.get("missing_skills", [])
    missing_required = compatibility_data.get("missing_required", [])
    
    recs: List[str] = []
    
    # 1. Skill Gap Recommendations
    if missing_required:
        skills_str = ", ".join([f"**{s}**" for s in missing_required[:4]])
        recs.append(f"**Prioritize Missing Required Skills**: If you have hands-on experience with {skills_str}, explicitly weave them into your Technical Skills and Experience bullet points.")
    elif missing_skills:
        skills_str = ", ".join([f"**{s}**" for s in missing_skills[:3]])
        recs.append(f"**Add Preferred Tools**: Enhance your competitive edge by mentioning relevant experience or coursework in {skills_str}.")

    # 2. Measurable Impact Optimization
    metrics_count = len(quality_data.get("metrics_found", []))
    if metrics_count < 3:
        recs.append("**Quantify Achievements with the Google XYZ Formula**: Frame bullet points as: *'Accomplished [X], as measured by [Y], by doing [Z]'* (e.g., *'Decreased API response time by 35% by implementing Redis caching'*).")
    else:
        recs.append("**Refine Metric Placement**: Ensure high-impact metrics (% improvements, scale of users/data) appear in the first half of your experience bullets for quick recruiter scanning.")

    # 3. Keyword & ATS Optimization
    recs.append("**Optimize for ATS Keyword Scanning**: Match the exact phrasing of target tools and job responsibilities rather than using obscure acronyms or colloquialisms.")

    # 4. Project Demonstration Advice
    if missing_skills:
        sample_missing = missing_skills[0]
        recs.append(f"**Build or Highlight a Target Project**: Consider featuring a GitHub project or case study demonstrating practical proficiency in **{sample_missing}**.")

    # Check for Optional LLM generation
    llm_recommendation_text = None
    api_key = os.environ.get("OPENAI_API_KEY")
    
    if use_llm and api_key and len(api_key.strip()) > 5:
        llm_recommendation_text = _call_openai_llm(
            resume_text=resume_data.get("raw_text", ""),
            job_text=job_data.get("raw_text", ""),
            matched=matched_skills,
            missing=missing_skills,
            api_key=api_key
        )

    return {
        "rule_based_recommendations": recs,
        "llm_recommendations": llm_recommendation_text,
        "is_llm_used": bool(llm_recommendation_text)
    }

def _call_openai_llm(
    resume_text: str,
    job_text: str,
    matched: List[str],
    missing: List[str],
    api_key: str
) -> Optional[str]:
    """
    Call OpenAI API to generate customized natural language advisory.
    Fails safely without raising exceptions if offline or key is invalid.
    """
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        
        prompt = f"""
You are an expert Executive Career Coach and Technical Recruiter.
Analyze this resume against the job description.

Matched Skills: {', '.join(matched[:10])}
Missing Skills: {', '.join(missing[:10])}

Resume Preview:
{resume_text[:1200]}

Job Description Preview:
{job_text[:1200]}

Provide 3 concise, highly actionable, and encouraging recommendations to optimize this resume for the job. Use Markdown formatting.
"""
        response = client.chat.completions.create(
            model=os.environ.get("OPENAI_MODEL", "gpt-3.5-turbo"),
            messages=[
                {"role": "system", "content": "You are a professional technical resume coach."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=350,
            temperature=0.7
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"[Info] Optional LLM call skipped or unavailable: {e}")
        return None
