# Local AI Job Search & Layout-Preserving CV Tailoring Agent

An end-to-end, privacy-first job discovery and resume alignment pipeline. It scrapes live job postings directly via backend endpoints (eliminating fragile browser automation like Selenium), scores and ranks roles locally using Ollama (`qwen3:8b`), serves an interactive local web dashboard, and performs in-place PDF resume tailoring that preserves your original document's exact layout, fonts, headers, and colors.

---

## Core Architecture & Features

- **Direct API Job Scraping (`run_pipeline.py`)**: Queries LinkedIn and Indeed concurrently via `python-jobspy` without opening a browser, bypassing DOM breakages and login walls. Deduplicates listings by URL and hydrates full job descriptions.
- **Local LLM Technical Screening (`qwen3:8b`)**: Evaluates every job description against your configured expertise profile using a local Ollama instance—assigning a `1“10` fit score, seniority tier, technical focus area, and a concise rationale.
- **Interactive Local Web Portal (`server.py`)**: A FastAPI dashboard that automatically launches in your browser (`http://127.0.0.1:8000`) with score badges, salary estimates, expandable full descriptions, and one-click actions.
- **Layout-Preserving PDF Tailoring (`tailor_engine.py`)**: Uses `PyMuPDF` (`fitz`) to perform targeted, in-place text redaction and replacement on your master PDF resume. It subtly aligns phrasing and keywords to the target job without fabricating experience—keeping your original headers, footers, colors, and typography intact.

---

## Project Structure

```text
job-search-agent2/
├ ─ config_collector.yaml   # Search queries, locations, day filters, and candidate profile
├   run_pipeline.py         # Scraper, Ollama batch evaluator, and HTML/Markdown generator
├ ─ server.py               # FastAPI dashboard server and CV tailoring API endpoint
├ ─ tailor_engine.py        # PyMuPDF in-place PDF editor and Ollama prompt engine
├ ─ requirements.txt        # Python dependencies
├   CV/                     # Drop your master resume PDF here (any filename)
├   tailored_cvs/           # Auto-generated tailored PDF resumes
└   data_folder/
    └   output/             # Generated HTML portal, Markdown briefing, and raw CSV
```

---

## Prerequisites

1. **Python 3.10+**
2. **Ollama** installed and running locally with the evaluation model pulled:
   ```bash
   ollama serve
   ollama pull qwen3:8b
   ```

---

## Installation & Setup

1. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Add your Master CV:**
   Place your base resume PDF inside the `CV/` directory (the script automatically detects any `.pdf` file inside `CV/`):
   ```bash
   mkdir -p CV
   cp /path/to/your_resume.pdf CV/
   ```

4. **Configure your search (`config_collector.yaml`):**
   Open `config_collector.yaml` and customize:
   - `queries`: Job titles to search (e.g., "Machine Learning Engineer", "Computer Vision Engineer").
   - `locations`: Target cities or "United States" for remote roles.
   - `days_old`: Maximum age of job postings in days (e.g., `7` for the past week).
   - `candidate_profile.expertise`: Your core technical skills used by the LLM to score fit.

---

## How to Use

### Step 1: Scrape & Score Jobs
Run the pipeline to collect postings, evaluate descriptions with Ollama, and generate the portal:
```bash
python3 run_pipeline.py config_collector.yaml
```
*Outputs are saved to `data_folder/output/target_jobs_portal.html` and `data_folder/output/target_jobs_briefing.md`.*

### Step 2: Launch the Interactive Portal & Tailor CVs
Start the local web server:
```bash
python3 server.py
```
- Your default web browser will automatically open **http://127.0.0.1:8000**.
- Browse ranked roles, inspect the LLM's fit rationale, and expand full job descriptions.
- Click **Tailor CV** on any target role:
  - The backend extracts text from your PDF in `CV/`, identifies 3–5 targeted phrasing adjustments via `qgen3:8b` (`qwen3:8b`), and logs the exact `OLD -> NEW` edits in your terminal.
  - A customized PDF is saved into `tailored_cvs/` and a direct download link appears right on the job card.

---

## Troubleshooting

- **Ollama Connection Refused:** Ensure the Ollama background service is active (`ollama serve`) and listening on `http://127.0.0.1:11434`.
- **No PDF Found Error:** Verify at least one `.pdf` file exists inside the `CV/` folder before clicking **Tailor CV**.
- **0 Jobs Returned:** Increase `days_old` (e.g., from `7` to `30`) in `config_collector.yaml` and re-run `run_pipeline.py`.
