"""
PDF Report Generator for AI Resume Analyzer & Job Matching.
Generates styled, professional PDF reports using ReportLab.
"""

import io
from datetime import datetime
from typing import Dict, Any, List

def generate_pdf_report(
    candidate_name: str,
    contact_info: Dict[str, str],
    compatibility_data: Dict[str, Any],
    quality_data: Dict[str, Any],
    strengths_weaknesses: Dict[str, List[str]],
    recommendations_data: Dict[str, Any],
    job_title: str = "Target Position"
) -> bytes:
    """
    Generate a professional PDF report containing the complete analysis, scores, skill tables,
    and recommendations.
    
    Returns:
        bytes: The compiled PDF document in bytes.
    """
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib import colors
        from reportlab.lib.units import inch
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, KeepTogether
        )
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    except ImportError as e:
        raise ImportError(f"ReportLab is required to generate PDF reports: {e}")

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()
    
    # Custom Brand Colors
    PRIMARY = colors.HexColor("#1e293b")   # Slate 800
    ACCENT = colors.HexColor("#2563eb")    # Royal Blue
    SUCCESS = colors.HexColor("#059669")   # Emerald Green
    DANGER = colors.HexColor("#dc2626")    # Red
    LIGHT_BG = colors.HexColor("#f8fafc")  # Slate 50
    BORDER_CLR = colors.HexColor("#e2e8f0")

    # Typography Styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=PRIMARY,
        alignment=TA_LEFT
    )
    
    subtitle_style = ParagraphStyle(
        "DocSubTitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#64748b")
    )
    
    section_heading = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=PRIMARY,
        spaceBefore=12,
        spaceAfter=6
    )
    
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#334155")
    )
    
    bullet_style = ParagraphStyle(
        "Bullet",
        parent=body_style,
        leftIndent=12,
        firstLineIndent=-8,
        spaceAfter=4
    )

    elements = []

    # 1. Header & Metadata
    elements.append(Paragraph("AI Resume Analyzer & Job Matching Report", title_style))
    date_str = datetime.now().strftime("%B %d, %Y - %I:%M %p")
    cand_str = f"<b>Candidate:</b> {candidate_name or 'Candidate'} &nbsp;|&nbsp; <b>Target Role:</b> {job_title} &nbsp;|&nbsp; <b>Generated:</b> {date_str}"
    elements.append(Paragraph(cand_str, subtitle_style))
    elements.append(Spacer(1, 10))
    elements.append(HRFlowable(width="100%", thickness=1.5, color=ACCENT, spaceAfter=12))

    # 2. Executive Scores Table
    overall_score = compatibility_data.get("overall_match_score", 0)
    skill_score = compatibility_data.get("skill_match_score", 0)
    semantic_score = compatibility_data.get("semantic_sim_score", 0)
    keyword_score = compatibility_data.get("keyword_sim_score", 0)
    quality_score = quality_data.get("total_quality_score", 0)
    tier = compatibility_data.get("match_tier", "Standard")

    score_data = [
        [
            Paragraph(f"<b>Overall Match</b><br/><font size=14 color='#2563eb'><b>{overall_score}%</b></font><br/><font size=8 color='#64748b'>{tier}</font>", TA_CENTER_STYLE(styles)),
            Paragraph(f"<b>Skill Match</b><br/><font size=14 color='#059669'><b>{skill_score}%</b></font><br/><font size=8 color='#64748b'>Weight: 50%</font>", TA_CENTER_STYLE(styles)),
            Paragraph(f"<b>Semantic Match</b><br/><font size=14 color='#0284c7'><b>{semantic_score}%</b></font><br/><font size=8 color='#64748b'>Weight: 30%</font>", TA_CENTER_STYLE(styles)),
            Paragraph(f"<b>Keyword Match</b><br/><font size=14 color='#7c3aed'><b>{keyword_score}%</b></font><br/><font size=8 color='#64748b'>Weight: 20%</font>", TA_CENTER_STYLE(styles)),
            Paragraph(f"<b>Resume Quality</b><br/><font size=14 color='#d97706'><b>{quality_score}/100</b></font><br/><font size=8 color='#64748b'>ATS Rubric</font>", TA_CENTER_STYLE(styles)),
        ]
    ]

    score_table = Table(score_data, colWidths=[106, 106, 106, 106, 106])
    score_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), LIGHT_BG),
        ('BOX', (0, 0), (-1, -1), 1, BORDER_CLR),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_CLR),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    elements.append(score_table)
    elements.append(Spacer(1, 14))

    # 3. Skills Matrix (Matched vs Missing)
    elements.append(Paragraph("Technical Skills Alignment Matrix", section_heading))
    
    matched_skills = compatibility_data.get("matched_skills", [])
    missing_skills = compatibility_data.get("missing_skills", [])
    
    matched_text = ", ".join(matched_skills) if matched_skills else "No direct matching skills detected."
    missing_text = ", ".join(missing_skills) if missing_skills else "None! All detected job skills matched."
    
    skills_table_data = [
        [
            Paragraph("<b>Matched Skills (Present in Resume)</b>", ParagraphStyle("H1", parent=body_style, textColor=SUCCESS, fontName="Helvetica-Bold")),
            Paragraph("<b>Missing Skills (Required / Preferred by Job)</b>", ParagraphStyle("H2", parent=body_style, textColor=DANGER, fontName="Helvetica-Bold"))
        ],
        [
            Paragraph(f"<font color='#065f46'><b>✓ {len(matched_skills)} skills:</b></font><br/>{matched_text}", body_style),
            Paragraph(f"<font color='#991b1b'><b>✗ {len(missing_skills)} skills:</b></font><br/>{missing_text}", body_style)
        ]
    ]
    
    skills_table = Table(skills_table_data, colWidths=[265, 265])
    skills_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor("#f0fdf4")),
        ('BACKGROUND', (1, 0), (1, -1), colors.HexColor("#fef2f2")),
        ('BOX', (0, 0), (-1, -1), 1, BORDER_CLR),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, BORDER_CLR),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
    ]))
    elements.append(skills_table)
    elements.append(Spacer(1, 14))

    # 4. Candidate Strengths & Areas for Improvement
    elements.append(Paragraph("Candidate Strengths & Identified Gaps", section_heading))
    strengths = strengths_weaknesses.get("strengths", [])
    weaknesses = strengths_weaknesses.get("weaknesses", [])
    
    import re
    for s in strengths:
        clean_s = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", s)
        clean_s = re.sub(r"\*(.*?)\*", r"<i>\1</i>", clean_s)
        elements.append(Paragraph(f"<font color='#059669'><b>+</b></font> {clean_s}", bullet_style))
        
    for w in weaknesses:
        clean_w = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", w)
        clean_w = re.sub(r"\*(.*?)\*", r"<i>\1</i>", clean_w)
        elements.append(Paragraph(f"<font color='#dc2626'><b>-</b></font> {clean_w}", bullet_style))
        
    elements.append(Spacer(1, 12))

    # 5. Actionable Improvement Recommendations
    elements.append(Paragraph("Actionable Improvement Recommendations", section_heading))
    recs = recommendations_data.get("rule_based_recommendations", [])
    for rec in recs:
        clean_r = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", rec)
        clean_r = re.sub(r"\*(.*?)\*", r"<i>\1</i>", clean_r)
        elements.append(Paragraph(f"• {clean_r}", bullet_style))

    # 6. Optional AI Coach Advisory
    llm_recs = recommendations_data.get("llm_recommendations")
    if llm_recs:
        elements.append(Spacer(1, 10))
        elements.append(Paragraph("AI Executive Coach Advisory", section_heading))
        clean_llm = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", llm_recs)
        clean_llm = re.sub(r"\*(.*?)\*", r"<i>\1</i>", clean_llm)
        clean_llm = clean_llm.replace("\n", "<br/>")
        elements.append(Paragraph(clean_llm, body_style))

    # 7. Privacy & Disclaimer Footer
    elements.append(Spacer(1, 16))
    elements.append(HRFlowable(width="100%", thickness=0.5, color=BORDER_CLR, spaceAfter=8))
    elements.append(Paragraph(
        "<i>Notice: This report was generated automatically using NLP and Machine Learning algorithms. "
        "Candidate resumes are processed in-memory and are not permanently stored.</i>",
        ParagraphStyle("Footer", parent=subtitle_style, fontSize=8, alignment=TA_CENTER)
    ))

    doc.build(elements)
    buffer.seek(0)
    return buffer.getvalue()

def TA_CENTER_STYLE(styles):
    """Helper to return centered paragraph style."""
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.enums import TA_CENTER
    return ParagraphStyle("CenterCell", parent=styles["Normal"], alignment=TA_CENTER, leading=12)
