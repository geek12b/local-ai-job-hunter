#!/usr/bin/env python3
import os
import sys
import json
import urllib.request
import yaml
import pandas as pd
from tqdm import tqdm
from jobspy import scrape_jobs

def load_config(config_path="config_collector.yaml") -> dict:
    if not os.path.exists(config_path):
        print(f"[-] Config file not found at {config_path}")
        sys.exit(1)
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def run_scraper(cfg: dict) -> pd.DataFrame:
    s_cfg = cfg["search"]
    queries = s_cfg.get("queries", [])
    locations = s_cfg.get("locations", ["Chicago, IL"])
    sites = s_cfg.get("sites", ["indeed", "linkedin"])
    limit = s_cfg.get("results_per_query", 25)
    if "days_old" in s_cfg:
        hours = int(s_cfg["days_old"]) * 24
    else:
        hours = s_cfg.get("hours_old", 720)
    country = s_cfg.get("country_indeed", "USA")

    collected = []
    print("\n" + "="*50)
    print("PHASE 1: SCRAPING ACTIVE ROLES")
    print("="*50)

    for q in queries:
        for loc in locations:
            is_remote_flag = (loc.lower() in ["united states", "remote", "usa"])
            print(f"[+] Searching: {q} | Location: {loc}")
            try:
                jobs = scrape_jobs(
                    site_name=sites,
                    search_term=q,
                    location=loc,
                    results_wanted=limit,
                    hours_old=hours,
                    country_indeed=country,
                    is_remote=is_remote_flag,
                    fetch_description=True
                )
                if not jobs.empty:
                    print(f"    --> Found {len(jobs)} jobs.")
                    collected.append(jobs)
                else:
                    print("    --> 0 results returned.")
            except Exception as e:
                print(f"    --> Error querying {q} in {loc}: {e}")

    if not collected:
        print("[-] No jobs collected. Exiting.")
        sys.exit(0)

    all_jobs = pd.concat(collected, ignore_index=True)
    deduped = all_jobs.drop_duplicates(subset=["job_url"]).copy()
    print(f"\n[+] Total unique roles scraped: {len(deduped)}")
    return deduped

def evaluate_with_ollama(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    o_cfg = cfg["ollama"]
    c_cfg = cfg["candidate_profile"]
    
    ollama_url = o_cfg.get("url", "http://127.0.0.1:11434/api/generate")
    model_name = o_cfg.get("model", "qwen3:8b")
    timeout = o_cfg.get("timeout_seconds", 45)

    expertise_str = "\n- ".join(c_cfg.get("expertise", []))

    eval_prompt_template = """You are an elite technical recruiter evaluating listings for a Senior/Staff Machine Learning Engineer and AI Researcher.

Candidate Background:
- """ + expertise_str + """
Target Location: Chicago, IL or Remote US.

Listing to Evaluate:
Title: {title}
Company: {company}
Location: {location}
Description:
{description}

Respond ONLY with valid JSON in this exact schema:
{{
  "fit_score": <int 1-10>,
  "seniority": "<Junior|Mid|Senior|Staff|Principal|Research>",
  "focus_area": "<CV|NLP|RAG_Agents|GenAI|MLOps|General_SWE|Data_Eng>",
  "match_verdict": "<Target|Borderline|Skip>",
  "rationale": "<1-2 precise sentences explaining technical alignment or gap>"
}}
"""

    has_desc = df[df["description"].notna() & (df["description"].str.strip() != "")].copy()
    print("\n" + "="*50)
    print(f"PHASE 2: LOCAL LLM EVALUATION ({model_name})")
    print(f"Evaluating {len(has_desc)} descriptions...")
    print("="*50)

    results = []
    for _, row in tqdm(has_desc.iterrows(), total=len(has_desc), desc="Scoring"):
        desc_text = str(row["description"])[:2500]
        prompt = eval_prompt_template.format(
            title=row.get("title", "N/A"),
            company=row.get("company", "N/A"),
            location=row.get("location", "N/A"),
            description=desc_text
        )

        payload = {
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0, "num_predict": 256}
        }

        req = urllib.request.Request(
            ollama_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )

        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                parsed = json.loads(data.get("response", "{}"))
                results.append(parsed)
        except Exception:
            results.append({
                "fit_score": 0,
                "seniority": "Unknown",
                "focus_area": "Unknown",
                "match_verdict": "Error",
                "rationale": "Evaluation timeout or invalid JSON."
            })

    eval_results_df = pd.DataFrame(results)
    merged = pd.concat([has_desc.reset_index(drop=True), eval_results_df.reset_index(drop=True)], axis=1)
    merged["fit_score"] = pd.to_numeric(merged["fit_score"], errors="coerce").fillna(0).astype(int)
    merged = merged.sort_values(by="fit_score", ascending=False).reset_index(drop=True)
    return merged

def format_salary(row):
    min_a = row.get("min_amount")
    max_a = row.get("max_amount")
    interval = row.get("interval")
    if pd.notna(min_a) and pd.notna(max_a):
        return f"${int(min_a):,} - ${int(max_a):,} / {interval}"
    elif pd.notna(min_a):
        return f"${int(min_a):,} / {interval}"
    return "Not Listed"

def generate_markdown(df: pd.DataFrame, out_path: str):
    top_jobs = df[df["fit_score"] >= 6]
    now_str = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    md_lines = [
        "# Prioritized AI/ML Roles Briefing",
        f"**Generated:** {now_str}",
        f"**Total High-Match Opportunities (Score >= 6):** {len(top_jobs)}\n",
        "| Score | Verdict | Title | Company | Location | Focus | Salary | Direct Link |",
        "| :---: | :---: | :--- | :--- | :--- | :---: | :--- | :--- |"
    ]

    for _, r in top_jobs.iterrows():
        url = r.get("job_url", "#")
        link_str = f"[View Listing]({url})"
        score_val = r.get("fit_score")
        verdict_val = r.get("match_verdict")
        title_val = r.get("title")
        company_val = r.get("company")
        loc_val = r.get("location")
        focus_val = r.get("focus_area")
        salary_val = r.get("salary_display")
        md_lines.append(
            f"| **{score_val}**/10 | `{verdict_val}` | {title_val} | **{company_val}** | {loc_val} | {focus_val} | {salary_val} | {link_str} |"
        )

    md_lines.append("\n## Technical Fit Breakdown & Rationale\n")
    for _, r in top_jobs.head(20).iterrows():
        md_lines.append(f"### {r.get('title')} @ {r.get('company')} (Score: {r.get('fit_score')}/10)")
        md_lines.append(f"- **Role Type / Seniority:** {r.get('focus_area')} | {r.get('seniority')}")
        md_lines.append(f"- **Location:** {r.get('location')} ({r.get('site')})")
        md_lines.append(f"- **Salary:** {r.get('salary_display')}")
        md_lines.append(f"- **AI Evaluator Rationale:** *{r.get('rationale')}*")
        md_lines.append(f"- **Link:** {r.get('job_url')}\n")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print(f"[+] Saved Markdown Briefing: {out_path}")

def generate_html_portal(df: pd.DataFrame, out_path: str, min_score: int = 5):
    display_df = df[df["fit_score"] >= min_score].copy()
    if display_df.empty:
        display_df = df.head(25).copy()

    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI/ML Opportunity Dossier</title>
<style>
  :root {
    --bg-dark: #090d16;
    --card-bg: #131b2e;
    --card-border: #1e293b;
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --accent: #38bdf8;
    --accent-hover: #0284c7;
    --badge-high-bg: #064e3b;
    --badge-high-txt: #34d399;
    --badge-mid-bg: #78350f;
    --badge-mid-txt: #fde047;
    --meta-bg: #0b1120;
  }
  * { box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background-color: var(--bg-dark);
    color: var(--text-primary);
    margin: 0;
    padding: 30px 20px;
  }
  .wrapper { max-width: 1100px; margin: 0 auto; }
  header {
    margin-bottom: 25px;
    padding-bottom: 15px;
    border-bottom: 1px solid var(--card-border);
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
  }
  header h1 { margin: 0; font-size: 26px; font-weight: 700; color: #fff; }
  header p { margin: 6px 0 0; color: var(--text-secondary); font-size: 14px; }
  .counter {
    background: #1e293b;
    padding: 6px 14px;
    border-radius: 8px;
    font-weight: 600;
    font-size: 14px;
    color: var(--accent);
  }
  .card {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 10px;
    padding: 22px;
    margin-bottom: 20px;
    transition: transform 0.15s ease, border-color 0.15s ease;
  }
  .card:hover {
    border-color: #334155;
    transform: translateY(-2px);
  }
  .card-top {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 15px;
  }
  .title-group { flex: 1; }
  .job-title {
    font-size: 20px;
    font-weight: 700;
    color: var(--accent);
    text-decoration: none;
    line-height: 1.3;
  }
  .job-title:hover { text-decoration: underline; }
  .company-sub {
    font-size: 15px;
    color: var(--text-secondary);
    margin-top: 5px;
    font-weight: 500;
  }
  .badge-cluster {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    align-items: center;
  }
  .badge {
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }
  .score-badge {
    padding: 6px 12px;
    border-radius: 8px;
    font-size: 14px;
    font-weight: 800;
  }
  .badge-high { background: var(--badge-high-bg); color: var(--badge-high-txt); border: 1px solid #059669; }
  .badge-mid { background: var(--badge-mid-bg); color: var(--badge-mid-txt); border: 1px solid #d97706; }
  .badge-info { background: #1e293b; color: #cbd5e1; }
  .meta-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 10px;
    background: var(--meta-bg);
    border-radius: 8px;
    padding: 12px 16px;
    margin: 16px 0;
    font-size: 13px;
  }
  .meta-grid div strong { color: var(--text-secondary); font-weight: 600; }
  .rationale-box {
    background: rgba(56, 189, 248, 0.05);
    border-left: 3px solid var(--accent);
    padding: 10px 14px;
    margin: 14px 0;
    border-radius: 0 6px 6px 0;
    font-size: 14px;
    color: #e2e8f0;
    line-height: 1.5;
  }
  details { margin-top: 14px; }
  summary {
    cursor: pointer;
    font-size: 13px;
    font-weight: 600;
    color: var(--accent);
    outline: none;
    user-select: none;
  }
  summary:hover { color: #7dd3fc; }
  .description-view {
    background: #080c14;
    border: 1px solid var(--card-border);
    border-radius: 6px;
    padding: 16px;
    margin-top: 10px;
    font-size: 13px;
    line-height: 1.6;
    color: #cbd5e1;
    white-space: pre-wrap;
    max-height: 350px;
    overflow-y: auto;
  }
  .actions {
    margin-top: 16px;
    display: flex;
    justify-content: flex-end;
  }
  .apply-button {
    background: var(--accent);
    color: #040914;
    font-weight: 700;
    text-decoration: none;
    padding: 8px 18px;
    border-radius: 6px;
    font-size: 13px;
    display: inline-block;
  }
  .apply-button:hover { background: var(--accent-hover); }
</style>
</head>
<body>
<div class="wrapper">
  <header>
    <div>
      <h1>Target Engineering Opportunities</h1>
      <p>Filtered and ranked against candidate technical profile</p>
    </div>
    <div class="counter">Active Targets: """ + str(len(display_df)) + """</div>
  </header>
"""

    for idx, r in display_df.reset_index(drop=True).iterrows():
        score = int(r.get("fit_score", 0))
        score_class = "badge-high" if score >= 8 else ("badge-mid" if score >= 6 else "badge-info")
        url = r.get("job_url", "#")
        desc = str(r.get("description", "No raw description text provided."))[:5000]

        html += f"""
  <div class="card">
    <div class="card-top">
      <div class="title-group">
        <a class="job-title" href="{url}" target="_blank">{r.get('title', 'Untitled')}</a>
        <div class="company-sub">{r.get('company', 'Unknown')} &bull; {r.get('location', 'N/A')}</div>
      </div>
      <div class="badge-cluster">
        <span class="score-badge {score_class}">{score}/10 Fit</span>
        <span class="badge badge-info">{r.get('match_verdict', 'N/A')}</span>
        <span class="badge badge-info">{r.get('seniority', 'N/A')}</span>
      </div>
    </div>

    <div class="meta-grid">
      <div><strong>Focus:</strong> {r.get('focus_area', 'General')}</div>
      <div><strong>Comp:</strong> {r.get('salary_display', 'Not Listed')}</div>
      <div><strong>Board:</strong> {str(r.get('site', 'N/A')).capitalize()}</div>
      <div><strong>Posted:</strong> {r.get('date_posted', 'Recent')}</div>
    </div>

    <div class="rationale-box">
      <strong>LLM Assessment:</strong> {r.get('rationale', 'N/A')}
    </div>

    <details>
      <summary>Read Full Job Description</summary>
      <div class="description-view">{desc}</div>
    </details>

    <div class="actions" style="gap: 10px; align-items: center;">
      <span id="status_{idx}" style="font-size: 12px; color: #94a3b8;"></span>
      <button class="apply-button" style="background: #10b981; border: none; cursor: pointer;" onclick="tailorCV('{url}', 'status_{idx}')">Tailor CV</button>
      <a class="apply-button" href="{url}" target="_blank">View Listing &rarr;</a>
    </div>
  </div>
"""

    html += """
</div>
<script>
async function tailorCV(jobUrl, statusId) {
  const el = document.getElementById(statusId);
  el.textContent = "Tailoring CV with local LLM...";
  el.style.color = "#38bdf8";
  try {
    const res = await fetch("/api/tailor", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({job_url: jobUrl})
    });
    const data = await res.json();
    if (res.ok) {
      el.innerHTML = `<a href="/download/${data.filename}" target="_blank" style="color: #34d399; font-weight: bold; text-decoration: underline;">Generated: ${data.filename}</a>`;
    } else {
      el.textContent = "Error: " + (data.detail || "Failed to tailor CV");
      el.style.color = "#f87171";
    }
  } catch (err) {
    el.textContent = "Server offline. Run python3 server.py";
    el.style.color = "#f87171";
  }
}
</script>
</body>
</html>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[+] Saved HTML Dashboard: {out_path}")

def main():
    config_file = sys.argv[1] if len(sys.argv) > 1 else "config_collector.yaml"
    cfg = load_config(config_file)

    out_dir = cfg["output"].get("directory", "data_folder/output")
    os.makedirs(out_dir, exist_ok=True)

    df = run_scraper(cfg)
    raw_csv_path = os.path.join(out_dir, cfg["output"].get("raw_csv", "collected_raw_jobs.csv"))
    df.to_csv(raw_csv_path, index=False)

    evaluated_df = evaluate_with_ollama(df, cfg)
    evaluated_df["salary_display"] = evaluated_df.apply(format_salary, axis=1)

    md_path = os.path.join(out_dir, cfg["output"].get("summary_markdown", "target_jobs_briefing.md"))
    html_path = os.path.join(out_dir, cfg["output"].get("interactive_html", "target_jobs_portal.html"))
    min_score = cfg["candidate_profile"].get("min_fit_score_html", 5)

    generate_markdown(evaluated_df, md_path)
    generate_html_portal(evaluated_df, html_path, min_score=min_score)

    print("\n" + "="*50)
    print("PIPELINE EXECUTION COMPLETE")
    print(f"1. Interactive HTML Portal : {html_path}")
    print(f"2. Markdown Briefing Table : {md_path}")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()
