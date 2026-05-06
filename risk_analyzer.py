"""
Risk Analyzer — flag risky clauses and assign severity scores.

Usage:
  from risk_analyzer import analyze_document, ClauseRisk
  risks = analyze_document(clauses)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Literal

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

from extractor import Clause


# ─── Risk Data Structures ────────────────────────────────────────────────────

@dataclass
class ClauseRisk:
    """Risk assessment for a single clause."""
    clause_id: str
    risk_level: Literal[1, 2, 3]   # 1=high, 2=medium, 3=low
    risk_category: str              # e.g. "liability_cap", "auto_renewal", "ip_assignment"
    flags: list[str]               # Specific risky phrases detected
    explanation: str                # Why this is risky
    recommendation: str             # Suggested action

    @property
    def risk_label(self) -> str:
        return {1: "🔴 High Risk", 2: "🟡 Medium Risk", 3: "🟢 Low Risk"}[self.risk_level]

    @property
    def risk_icon(self) -> str:
        return {1: "🚨", 2: "⚠️", 3: "✅"}[self.risk_level]


# ─── Keyword Risk Detection ─────────────────────────────────────────────────

# High-risk phrases that trigger immediate flags
HIGH_RISK_KEYWORDS = {
    "liability_cap": ["unlimited liability", "sole discretion", "waive", "waiver of", "hold harmless"],
    "indemnification": ["indemnify", "indemnification", "defend, indemnify", "hold harmless and indemnify"],
    "auto_renewal": ["automatically renew", "auto-renew", "renewal term", "term shall automatically"],
    "ip_assignment": ["assign all intellectual property", "work for hire", "assigns all rights", "transfer of IP"],
    "penalty": ["penalty of", "liquidated damages", "late fee of", "forfeit", "punitive damages"],
    "governing_law": ["exclusive jurisdiction", "binding arbitration", "venue shall be"],
    "termination": ["terminate for convenience", "immediate termination", "Termination without cause"],
    "data_breach": ["data breach", "security incident", "breach of data", "notify within 24 hours"],
}

MEDIUM_RISK_KEYWORDS = {
    "confidentiality": ["confidential information", "non-disclosure", "proprietary", "trade secret"],
    "limitation": ["limitation of liability", "cap of liability", "aggregate liability"],
    "payment": ["net 90 days", "late payment", "interest on arrears", "set-off"],
    "non_compete": ["non-compete", "non-solicitation", "compete with", "restrictive covenant"],
    "assignment": ["assign this agreement", "delegate its obligations", "successors and assigns"],
    "amendment": ["amend this agreement", "modification requires", "written amendment"],
}


def detect_keyword_risks(text: str) -> list[tuple[str, list[str]]]:
    """Scan clause text for high/medium risk keywords. Returns list of (category, matches)."""
    text_lower = text.lower()
    found = []

    for category, keywords in HIGH_RISK_KEYWORDS.items():
        matches = [kw for kw in keywords if kw in text_lower]
        if matches:
            found.append((category, matches))

    for category, keywords in MEDIUM_RISK_KEYWORDS.items():
        matches = [kw for kw in keywords if kw in text_lower]
        if matches:
            found.append((category, matches))

    return found


# ─── LLM Risk Analysis ──────────────────────────────────────────────────────

def analyze_clause_llm(
    clause: Clause,
    model_name: str = "qwen3.5:9b",
    base_url: str = "http://localhost:11434",
) -> ClauseRisk:
    """Use LLM to assess the risk level of a single clause."""
    model = ChatOllama(model=model_name, base_url=base_url, temperature=0.1)

    # Pre-detect keyword risks
    keyword_risks = detect_keyword_risks(clause.text)
    keyword_info = ""
    if keyword_risks:
        keyword_info = "FLAGGED KEYWORD CATEGORIES: " + ", ".join(
            f"{cat}: {', '.join(matches)}" for cat, matches in keyword_risks
        )

    prompt = f"""You are a contract risk analyst. Assess the risk level of the following clause.

Risk levels:
- 1 (HIGH RISK): Immediate material risk — could cause significant financial/reputational harm, is one-sided, or contains non-standard terms that favor one party heavily
- 2 (MEDIUM RISK): Notable risk that should be reviewed — non-standard terms, ambiguous language, or terms that could be unfavorable under certain circumstances
- 3 (LOW RISK): Standard, balanced clause. Minor or no risk.

Provide a JSON object (not an array):
{{
  "risk_level": 1-3,
  "risk_category": "e.g. liability_cap, indemnification, auto_renewal, ip_assignment, penalty, termination, confidentiality, general",
  "flags": ["specific risky phrases or terms found in the clause"],
  "explanation": "plain-language explanation of the risk",
  "recommendation": "concrete action to take (e.g. 'negotiate cap', 'delete clause', 'seek legal counsel')"
}}

{keyword_info}

CLAUSE [{clause.id}] ({clause.type}):
{clause.text[:1000]}

JSON:"""

    try:
        response = model.invoke([HumanMessage(content=prompt)])
        return _parse_risk_response(response.content.strip(), clause.id, keyword_risks, clause.type)
    except Exception:
        # Fallback based on keyword detection
        if keyword_risks:
            cats = [c for c, _ in keyword_risks]
            high = any(c in ["liability_cap", "indemnification", "ip_assignment", "penalty", "auto_renewal"] for c in cats)
            return ClauseRisk(
                clause_id=clause.id,
                risk_level=1 if high else 2,
                risk_category=", ".join(cats),
                flags=[m for _, matches in keyword_risks for m in matches],
                explanation="Risky terms detected via keyword analysis.",
                recommendation="Review this clause carefully.",
            )
        return ClauseRisk(
            clause_id=clause.id,
            risk_level=3,
            risk_category=clause.type,
            flags=[],
            explanation="No obvious risk indicators found.",
            recommendation="Standard clause — proceed.",
        )


def _parse_risk_response(
    text: str,
    clause_id: str,
    keyword_risks: list,
    clause_type: str,
) -> ClauseRisk:
    """Parse LLM JSON response into a ClauseRisk object."""
    import json

    if text.startswith("```"):
        lines = text.strip().split("\n")
        text = "\n".join(lines[1:-1])

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = __import__("re").search(r'\{[\s\S]+\}', text)
        if match:
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError:
                data = {}
        else:
            data = {}

    # Combine keyword flags with LLM flags
    kw_flags = [m for _, matches in keyword_risks for m in matches]
    llm_flags = data.get("flags", [])
    all_flags = list(dict.fromkeys(kw_flags + llm_flags))  # dedupe preserve order

    risk_level = min(max(int(data.get("risk_level", 3)), 1), 3)
    risk_category = data.get("risk_category", clause_type)
    if not risk_category or risk_category == "general":
        risk_category = clause_type

    return ClauseRisk(
        clause_id=clause_id,
        risk_level=risk_level,
        risk_category=risk_category,
        flags=all_flags,
        explanation=data.get("explanation", ""),
        recommendation=data.get("recommendation", ""),
    )


# ─── Full Document Analysis ─────────────────────────────────────────────────

def analyze_document(
    clauses: list[Clause],
    model_name: str = "qwen3.5:9b",
    base_url: str = "http://localhost:11434",
) -> list[ClauseRisk]:
    """Analyze all clauses and return risk assessments."""
    risks = []
    for clause in clauses:
        risk = analyze_clause_llm(clause, model_name=model_name, base_url=base_url)
        risks.append(risk)
    return risks


def summarize_risk_profile(risks: list[ClauseRisk]) -> dict:
    """Generate a risk profile summary from a list of clause risks."""
    by_level = {1: [], 2: [], 3: []}
    for r in risks:
        by_level[r.risk_level].append(r)

    return {
        "total_clauses": len(risks),
        "high_risk": len(by_level[1]),
        "medium_risk": len(by_level[2]),
        "low_risk": len(by_level[3]),
        "risk_score": round(
            (len(by_level[1]) * 3 + len(by_level[2]) * 2 + len(by_level[3]) * 1) / max(len(risks), 1), 2
        ),
        "flagged_categories": list(dict.fromkeys(r.risk_category for r in risks if r.risk_level <= 2)),
    }
