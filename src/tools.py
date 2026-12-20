import json
import os
from datetime import datetime

try:
    from langchain_core.tools import tool
except ImportError:
    def tool(fn):
        fn.name = fn.__name__
        fn.invoke = lambda kwargs: fn(**kwargs)
        return fn

ACRONYM_GLOSSARY = {
    "bscc": "Bihar Student Credit Card MNSSBY education loan bonafide fee structure",
    "pms": "Post Matric Scholarship pmsonline income caste domicile certificate",
    "nsp": "National Scholarship Portal Pragati Saksham biometric verification",
    "back": "carry-over backlog examination registration year-back promotion credits",
    "backlog": "carry-over backlog examination registration year-back promotion credits",
    "year back": "carry-over backlog promotion credits first year",
    "clc": "College Leaving Certificate Transfer Certificate TC no-dues caution money",
    "tc": "Transfer Certificate College Leaving Certificate no-dues caution money",
    "cia": "Continuous Internal Assessment mid-semester class test attendance marks",
    "ufm": "Unfair Means examination hall prohibited items smartwatch cancellation",
    "le": "Lateral Entry BCECE LE diploma second year bridge courses",
    "ugeac": "UGEAC BCECEB first-year admission physical reporting document checklist",
}


def build_portal_tools(retriever, ticket_file="outputs/escalated_tickets.json"):
    """Binds the vector retriever and nodal-cell ticket store into LangChain @tool functions."""

    @tool
    def search_institutional_circulars(query: str, category: str = "ALL") -> str:
        """
        Search verified Bihar Government Engineering & Polytechnic circulars and SOPs.
        Use category='ALL' unless filtering specifically to:
        'Academics & Attendance', 'BEU Examinations', 'Admissions & Counseling',
        'Scholarships & Financial Aid', or 'Hostel & Campus Rules'.
        """
        result = retriever.search(query_text=query, top_k=3, category_filter=category)
        return json.dumps(result, indent=2)

    @tool
    def expand_academic_acronyms(query: str) -> str:
        """
        Expand Bihar technical education abbreviations and student slang (e.g., BSCC, PMS,
        CLC, TC, CIA, UFM, LE, back paper) into formal BEU/DSTTE terminology for better retrieval.
        """
        lower_q = query.lower()
        matched = []
        for abbr, expansion in ACRONYM_GLOSSARY.items():
            if abbr in lower_q.split() or abbr in lower_q:
                matched.append(f"{abbr.upper()} -> {expansion}")
        if not matched:
            return json.dumps({"expanded_query": query, "notes": "No domain acronyms detected."})
        expanded = f"{query} | Context: {'; '.join(matched)}"
        return json.dumps({"expanded_query": expanded, "matches": matched}, indent=2)

    @tool
    def raise_nodal_officer_ticket(student_query: str, target_cell: str, reason: str) -> str:
        """
        Create a structured helpdesk escalation ticket for a College Nodal Officer ONLY when
        a genuine institutional/academic question cannot be answered from existing circulars.
        target_cell should be one of: 'Examination Cell', 'Scholarship Nodal Cell',
        'Admission & Academic Cell', or 'Hostel & Accounts Office'.
        """
        os.makedirs(os.path.dirname(ticket_file), exist_ok=True)
        existing = []
        if os.path.exists(ticket_file):
            with open(ticket_file, "r", encoding="utf-8") as f:
                try:
                    existing = json.load(f)
                except json.JSONDecodeError:
                    existing = []

        ticket = {
            "ticket_id": f"DSTTE-GEC-{len(existing) + 1001}",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "target_cell": target_cell,
            "student_query": student_query,
            "reason": reason,
            "status": "OPEN_FOR_NODAL_REVIEW",
        }
        existing.append(ticket)
        with open(ticket_file, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2)

        return json.dumps({"ticket_created": True, "ticket": ticket}, indent=2)

    return [
        search_institutional_circulars,
        expand_academic_acronyms,
        raise_nodal_officer_ticket,
    ]
