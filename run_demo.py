"""Command-line demo: indexes a document and answers 6 test questions.

    python run_demo.py                    # API backend, sample handbook (.txt)
    python run_demo.py local              # local flan-t5 backend (no API key)
    python run_demo.py api sample_docs/course_handbook.pdf   # try the PDF version

Results are printed and saved to demo_output.md (handy for screenshots).
"""
import sys

from rag import RAGAssistant, get_llm

QUESTIONS = [
    "What are the attendance requirements?",
    "How many semesters does the program contain?",
    "What are the examination policies?",
    "What CGPA is needed to graduate?",
    "Who is the Vice Chancellor of the university?",  # not in the document -> should refuse
    "How is the final grade calculated?",
]

backend = sys.argv[1] if len(sys.argv) > 1 else "api"
document = sys.argv[2] if len(sys.argv) > 2 else "sample_docs/course_handbook.txt"

assistant = RAGAssistant(get_llm(backend))
n = assistant.ingest(document)
print(f"Indexed {n} chunks from {assistant.doc_name}\n")

lines = [f"# Demo output ({backend} backend, {assistant.doc_name})\n"]
for q in QUESTIONS:
    r = assistant.ask(q)
    pages = sorted({s["page"] for s in r["sources"]})
    print(f"Q: {q}\nA: {r['answer']}\n")
    lines.append(f"**Q:** {q}\n\n**A:** {r['answer']}\n")
    lines.append(
        f"Retrieved from page(s) {', '.join(map(str, pages))}; "
        "chunk similarity scores: " + ", ".join(str(s["score"]) for s in r["sources"]) + "\n"
    )

with open("demo_output.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("Saved demo_output.md")
