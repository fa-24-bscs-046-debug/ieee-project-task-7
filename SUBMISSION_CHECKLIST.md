# Week 7 Submission Checklist (deadline: 14 December 2026)

| # | Deliverable | Where it is | Status |
|---|-------------|-------------|--------|
| 1 | Working RAG application or notebook | `app.py`, `run_demo.py`, `RAG_Document_Assistant.ipynb` | ✅ in repo, you must run it once with your key |
| 2 | GitHub repository with the code | push this folder (steps below) | ⬜ you |
| 3 | README.md (project, setup, tech, workflow) | `README.md` | ✅ |
| 4 | Screenshots of the app answering questions | `screenshots/` | ⬜ you (steps below) |
| 5 | Short document on the five concepts | `docs/Five_Modern_AI_Concepts_Week7.pdf`, `CONCEPTS.md` | ✅ |

## A. Get an API key and run it (5 minutes)
1. Create a free key at your LLM provider (e.g. Groq), then `cp .env.example .env` and paste the key into `LLM_API_KEY`.
2. `pip install -r requirements.txt`
3. `streamlit run app.py`

## B. Take the screenshots (save into `screenshots/`)
1. `01_attendance.png`: click **Use sample handbook**, ask *What are the attendance requirements?* Show the answer.
2. `02_retrieved_context.png`: open **Retrieved context** under the same answer (shows chunks + similarity scores).
3. `03_not_in_document.png`: ask *Who is the Vice Chancellor of the university?* The answer should be "I could not find this in the document."
4. Optional extras: the other test questions, or uploading `sample_docs/course_handbook.pdf`.
5. Also run `python run_demo.py` once and commit the generated `demo_output.md`.

## C. Push to GitHub
```bash
git init
git add .
git commit -m "Week 7: RAG document assistant"
git branch -M main
git remote add origin https://github.com/<your-username>/rag-document-assistant.git
git push -u origin main
```
Check that `.env` is **not** in the repo (it is in `.gitignore`; never commit your API key).

## D. Before you submit
- [ ] Repo is public (or shared with the mentors) and the README renders with your screenshots.
- [ ] You can explain embeddings, the vector database, retrieval, and the LLM's role (`DEMO_GUIDE.md`).
- [ ] You tested at least 3-5 questions, including one that is not in the document.
