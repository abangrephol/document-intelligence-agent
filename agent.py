"""
CLI for Document Intelligence Agent.

Usage:
  python agent.py path/to/contract.pdf
  python agent.py path/to/contract.pdf --question "What is the termination clause?"
"""

import argparse
import sys

from extractor import extract_pdf, segment_into_clauses
from risk_analyzer import analyze_document, summarize_risk_profile
from retriever import store_clauses, retrieve, answer_question


def main():
    parser = argparse.ArgumentParser(description="Analyze a contract PDF")
    parser.add_argument("pdf", help="Path to PDF file")
    parser.add_argument("--question", "-q", help="Ask a question about the document")
    parser.add_argument("--model", default="qwen3.5:9b")
    args = parser.parse_args()

    print("=" * 60)
    print("Document Intelligence Agent")
    print("=" * 60)

    # 1. Extract
    print(f"\n[1/4] Extracting text from: {args.pdf}")
    text = extract_pdf(args.pdf)
    print(f"      Extracted {len(text)} chars")

    # 2. Segment
    print("\n[2/4] Segmenting into clauses...")
    clauses = segment_into_clauses(text, model_name=args.model)
    print(f"      Found {len(clauses)} clauses")

    # 3. Analyze risk
    print("\n[3/4] Analyzing risk...")
    risks = analyze_document(clauses, model_name=args.model)
    summary = summarize_risk_profile(risks)
    print(f"      High risk: {summary['high_risk']} | Medium: {summary['medium_risk']} | Low: {summary['low_risk']}")
    print(f"      Overall risk score: {summary['risk_score']:.2f}/3.0")
    if summary["flagged_categories"]:
        print(f"      Flagged: {', '.join(summary['flagged_categories'])}")

    # 4. Print high-risk clauses
    high_risks = [r for r in risks if r.risk_level == 1]
    if high_risks:
        print(f"\n🚨 HIGH RISK CLAUSES ({len(high_risks)}):")
        for risk in high_risks:
            clause = next((c for c in clauses if c.id == risk.clause_id), None)
            if clause:
                print(f"\n  [{risk.clause_id}] {risk.risk_category}")
                print(f"  {clause.text[:200]}...")
                print(f"  → {risk.recommendation}")

    # 5. Q&A
    if args.question:
        print(f"\n[Q&A] Storing clauses for retrieval...")
        risk_dict = {r.clause_id: r for r in risks}
        from extractor import make_collection_name
        coll_name = make_collection_name(args.pdf)
        store_clauses(coll_name, clauses, risk_assignments=risk_dict)

        print(f"\nQ: {args.question}")
        results = retrieve(args.question, coll_name, n_results=3)
        answer = answer_question(args.question, coll_name, results)
        print(f"\nA: {answer}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
