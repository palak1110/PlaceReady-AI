# PlaceReady AI — 2–3 Minute Demo Video Script

**Target Duration:** ~2 minutes 40 seconds  
**Presenter:** Final-Year Engineering Student / Developer  
**Screen Setup:** PlaceReady AI running locally in Chrome (`http://localhost:8501`) + VS Code / terminal open in the background for a quick test-suite peek.

---

## [0:00 – 0:25] Hook & Problem Statement
- **Visual:** Show the PlaceReady AI landing page hero banner and 4 feature cards.
- **Narration:**  
  *"Every placement season, final-year engineering students copy keywords like Docker or FastAPI onto their resumes without knowing which gaps actually hurt them in technical interviews—and generic AI chatbots often hallucinate match scores or invent fake resume strengths.*  
  *I built **PlaceReady AI**, an Intelligent Placement Readiness Agent powered by **LangGraph**, **Groq (`openai/gpt-oss-120b`)**, **Pydantic**, and **Streamlit**."*

## [0:25 – 0:55] Architecture & Security Highlights
- **Visual:** Scroll briefly to the sidebar (showing API key configured status, max 2 LLM calls, 40/20/25/10/5 rubric) and point to the Data Transmission & Privacy Notice above the Analyze button.
- **Narration:**  
  *"PlaceReady AI runs a **7-node LangGraph workflow** optimized to make **at most two Groq LLM calls** per analysis. Everything else—input validation, evidence auditing, rubric scoring, and resource URL encoding—runs deterministically in Python.*  
  *Before sending anything to Groq, we display a clear privacy notice, never permanently store resume data, and treat both inputs as untrusted text to block prompt injection."*

## [0:55 – 1:35] Live Demo: Sample Analysis & 7-Node Progress
- **Visual:** Click **Load Sample Data**, show the populated B.Tech student resume and SDE-1 Backend/Full-Stack JD, then click **Analyze Readiness**. Highlight the 7-node workflow progress bar completing Node 1 through Node 7.
- **Narration:**  
  *"Let's load our sample final-year CS student resume and Backend/Full-Stack job description, then click **Analyze Readiness**.*  
  *You can watch all 7 LangGraph nodes execute in real time: Node 1 validates the inputs, Node 2 extracts structured facts via Groq, Node 3 audits project proof, Node 4 computes the deterministic score, Node 5 creates the 7-day plan and 5 interview questions, Node 6 builds URL-encoded search links, and Node 7 compiles the final report."*

## [1:35 – 2:20] Walkthrough of Results & Interactive Features
- **Visual:** Scroll through the Readiness Score Gauge, Skill Evidence Distribution chart, Deterministic Rubric table, Detailed Skill Comparison table (pointing out *Demonstrated* vs *Mentioned without project evidence* vs *Missing*), 7-Day Roadmap checkboxes, 5 Interview Questions, Curated Search Links, and the **Download Markdown Report** button.
- **Narration:**  
  *"Notice how PlaceReady AI separates skills like **FastAPI** and **PostgreSQL**—which are **Demonstrated** in CampusConnect—from **Docker** and **Redis**, which were only listed without project proof, and **AWS / GitHub Actions**, which are **Missing**.*  
  *The score is calculated strictly by our Python rubric—never invented by the LLM—and includes a clear disclaimer that it measures resume alignment, not hiring probability.*  
  *Students can check off their **7-day practical roadmap**, review **5 interview questions** grounded in their own projects, open **URL-encoded official docs and tutorial search links**, and export the complete **Markdown report**."*

## [2:20 – 2:45] Safe Failure & Automated Testing Wrap-Up
- **Visual:** Switch briefly to terminal showing `pytest` passing, and/or demonstrate clearing the resume and clicking **Analyze Readiness** to show Node 1's safe rejection with zero LLM calls.
- **Narration:**  
  *"Finally, if someone submits an empty resume, an irrelevant job description, a prompt injection, or hits an API rate limit, PlaceReady AI fails safely without generating a fake score—verified across our automated Pytest suite.*  
  *Thank you for watching!"*
