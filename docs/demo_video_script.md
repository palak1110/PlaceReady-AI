# PlaceReady AI — 2–3 Minute Demo Video Script

**Target Duration:** ~2 minutes 40 seconds  
**Presenter:** Final-Year Engineering Student / Developer  
**Screen Setup:** PlaceReady AI open in Chrome (`https://yw2vxyehwdd7kc5kwpqpyt.streamlit.app/` or local `http://localhost:8501`) + VS Code / terminal ready for a quick `pytest` peek.

---

## [0:00 – 0:25] Hook & Problem Statement
- **Visual:** Show the clean, minimal **PlaceReady AI** workspace (`PlaceReady AI` header, **Student Resume (Plain Text)** and **Target Job Description** text boxes).
- **Narration:**  
  *"Every placement season, final-year engineering students list keywords like Docker, Redis, or PostgreSQL on their resumes without knowing which gaps actually hurt them in technical interviews—and generic chatbots often hallucinate match scores or invent fake resume strengths.*  
  *I built **PlaceReady AI**, an Intelligent Placement Readiness Agent powered by **LangGraph**, **Groq (`openai/gpt-oss-120b`)**, **Pydantic**, and **Streamlit**."*

## [0:25 – 0:55] Architecture & Security Highlights
- **Visual:** Click `>` to expand the collapsed sidebar (showing `Groq API Key: Configured`, `openai/gpt-oss-120b`, `Max LLM Calls / Run: 2`, and the `40 / 25 / 20 / 10 / 5` rubric), then point to the **Privacy Notice** above **Analyze Readiness**.
- **Narration:**  
  *"PlaceReady AI runs a **7-node LangGraph workflow** optimized to make **at most two Groq LLM calls** per analysis. Input validation, skill deduplication, evidence auditing, deterministic scoring, and resource URL encoding all run in Python.*  
  *Before sending data to Groq, we show a clear Privacy Notice, process resumes in memory with zero permanent storage, and isolate inputs as untrusted text to block prompt injection."*

## [0:55 – 1:35] Live Demo: Sample Analysis & 7-Node Workflow Pipeline
- **Visual:** Click **Load Sample Data** to populate Aarav Sharma's B.Tech CS resume and the SDE Backend/Full-Stack JD, then click **Analyze Readiness**. Highlight the **Workflow Pipeline** stepper (`01 · Input Validation & Sanitization` through `07 · Final Placement Readiness Report`).
- **Narration:**  
  *"Let's click **Load Sample Data** and run **Analyze Readiness**.*  
  *You can watch the 7-node **Workflow Pipeline** progress step by step: Node 1 validates the inputs, Node 2 extracts structured facts and requirements via Groq, Node 3 audits project proof and semantic matches, Node 4 computes the deterministic score, Node 5 builds the mandatory-first 7-day plan and 5 interview questions, Node 6 generates URL-encoded search links, and Node 7 compiles the final report."*

## [1:35 – 2:20] Results Walkthrough: 4-Tier Evidence, Roadmap & PDF Export
- **Visual:** Scroll through the 5 summary metrics (`Readiness Alignment` ~`71.7 / 100`, `Demonstrated`, `Related Evidence`, `Mentioned Only`, `Missing`), the **Alignment Score** gauge, **Score Breakdown** chart & table, **Skill Comparison & Resume Evidence** table, **7-Day Revision Roadmap** (check Day 1), **5 Tailored Interview Questions**, **Learning & Documentation Links**, and the **Download PDF Report (.pdf)** + **Download Markdown (.md)** buttons.
- **Narration:**  
  *"Look at how PlaceReady AI classifies every deduplicated requirement into **four evidence tiers**: **FastAPI** and **React** are **Demonstrated** in CampusConnect, while **PostgreSQL** counts as **Related or indirect evidence** for SQL—giving partial credit without falsely claiming advanced SQL mastery. **Docker**, **Redis**, and **AWS** are flagged as **Mentioned without project evidence**, and **CI/CD with GitHub Actions** is **Missing**.*  
  *Every category in the **Score Breakdown** adds up exactly to the displayed total, with an explicit notice that this measures resume alignment rather than hiring probability.*  
  *Below that, the **7-Day Revision Roadmap** prioritizes mandatory skill gaps ahead of optional skills with interactive checkboxes, followed by **5 project-grounded interview questions**, **URL-encoded official docs and tutorial search links**, and a full multi-page **PDF** and **Markdown** export."*

## [2:20 – 2:45] Safe Failure & Automated Testing Wrap-Up
- **Visual:** Click **Clear Inputs** and click **Analyze Readiness** with empty boxes to show `01 · FAILED` (`Analysis halted safely: ...` with no score), then briefly show `.\.venv\Scripts\python.exe -m pytest -v` (`27 passed`) in the terminal.
- **Narration:**  
  *"Finally, if someone submits an empty resume, an irrelevant job description, a prompt injection, or hits a Groq API rate limit, PlaceReady AI halts safely without fabricating a score—verified across **27 passing Pytest tests** spanning Backend, Data Analyst, Data Engineer, and Frontend roles.*  
  *Thank you for watching!"*
