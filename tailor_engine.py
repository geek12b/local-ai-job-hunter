import os
import glob
import re
import json
import urllib.request
import fitz  # PyMuPDF

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL_NAME = "qwen3:8b"
CV_DIR = "CV"
OUTPUT_DIR = "tailored_cvs"

def get_base_cv_path() -> str:
    """Finds any PDF file inside the CV directory."""
    if not os.path.exists(CV_DIR):
        os.makedirs(CV_DIR, exist_ok=True)
        return ""
    pdfs = glob.glob(os.path.join(CV_DIR, "*.pdf"))
    if not pdfs:
        return ""
    # Returns the first found PDF (or most recently modified)
    pdfs.sort(key=os.path.getmtime, reverse=True)
    return pdfs[0]

def extract_text_from_doc(doc) -> str:
    full_text = []
    for page in doc:
        full_text.append(page.get_text("text"))
    return "\n".join(full_text)

def sanitize_filename(text: str) -> str:
    clean = re.sub(r'[^a-zA-Z0-9_\-]', '_', str(text).strip())
    return re.sub(r'_+', '_', clean)[:40]

def query_ollama_tailor(base_cv_text: str, job_title: str, company: str, job_description: str) -> list:
    system_prompt = (
        "You are an expert technical resume editor. "
        "Your task is to identify 3 to 5 sentences or bullet points in the candidate CV and adjust their phrasing "
        "to align better with the target job's keywords and focus area.\n"
        "STRICT CONSTRAINTS:\n"
        "1. DO NOT invent fake experiences, jobs, or metrics.\n"
        "2. The 'original' string MUST be an exact copy-paste of a full phrase or sentence existing in the CV.\n"
        "3. Keep 'tailored' roughly the same length as 'original' so the PDF layout does not break.\n"
        "4. Return STRICT JSON list:\n"
        "[\n"
        "  {\"original\": \"exact phrase from CV\", \"tailored\": \"tailored phrase with matching keywords\"}\n"
        "]"
    )

    prompt = f"""Target Role: {job_title} at {company}

Job Requirements:
{job_description[:2000]}

Current CV Text:
{base_cv_text[:3500]}

JSON Output:"""

    payload = {
        "model": MODEL_NAME,
        "prompt": f"{system_prompt}\n\n{prompt}",
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.1, "num_predict": 1024}
    }

    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            raw = data.get("response", "[]")
            res = json.loads(raw)
            if isinstance(res, list):
                return res
            elif isinstance(res, dict) and "replacements" in res:
                return res["replacements"]
    except Exception as e:
        print(f"[-] Ollama response parse error: {e}")
    return []

def apply_replacements_in_place(doc, replacements: list) -> list:
    applied_changes = []
    print("\n" + "="*50)
    print("APPLYING IN-PLACE CV ADJUSTMENTS:")
    print("="*50)

    for item in replacements:
        orig = item.get("original", "").strip()
        new_text = item.get("tailored", "").strip()
        if not orig or not new_text or orig == new_text:
            continue

        matched = False
        for page_num, page in enumerate(doc):
            rects = page.search_for(orig)
            
            # Fallback search with first 6 words if exact line break differed
            if not rects and len(orig.split()) > 5:
                snippet = " ".join(orig.split()[:5])
                rects = page.search_for(snippet)
                if rects:
                    orig = snippet

            if rects:
                matched = True
                rect = rects[0]
                
                # Extract style metadata around target area
                font_size = 9.5
                font_name = "helv"
                font_color = (0, 0, 0)
                
                blocks = page.get_text("dict")["blocks"]
                for b in blocks:
                    if "lines" in b:
                        for l in b["lines"]:
                            for s in l["spans"]:
                                if orig in s["text"]:
                                    font_size = s.get("size", 9.5)
                                    font_color = fitz.sRGB_to_rgb(s.get("color", 0))
                                    break

                # Redact old text
                page.add_redact_annot(rect, fill=(1, 1, 1))
                page.apply_redactions()

                # Insert aligned phrasing
                page.insert_textbox(
                    rect,
                    new_text,
                    fontsize=font_size,
                    fontname=font_name,
                    color=font_color,
                    align=0
                )
                
                applied_changes.append({"original": orig, "tailored": new_text})
                print(f"[PAGE {page_num + 1}]")
                print(f"  [-] OLD: {orig}")
                print(f"  [+] NEW: {new_text}\n")
                break

        if not matched:
            print(f"[!] Target text not found in PDF: '{orig[:40]}...'")

    print(f"[+] Total modifications applied: {len(applied_changes)}")
    print("="*50 + "\n")
    return applied_changes

def run_cv_tailoring(job_info: dict) -> dict:
    base_cv_path = get_base_cv_path()
    if not base_cv_path:
        return {
            "status": "error", 
            "message": f"No PDF file found inside the '{CV_DIR}/' folder. Please place your CV PDF there."
        }

    print(f"\n[+] Using Base CV: {base_cv_path}")
    doc = fitz.open(base_cv_path)
    cv_text = extract_text_from_doc(doc)

    if not cv_text.strip():
        doc.close()
        return {"status": "error", "message": "Failed to read text from base CV."}

    focus = sanitize_filename(job_info.get("focus_area", "General"))
    site = sanitize_filename(job_info.get("site", "jobboard"))
    posted = sanitize_filename(job_info.get("date_posted", "recent"))
    title = sanitize_filename(job_info.get("title", "role"))

    filename = f"Tailored_CV_{focus}_{site}_{posted}_{title}.pdf"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_filepath = os.path.join(OUTPUT_DIR, filename)

    try:
        replacements = query_ollama_tailor(
            base_cv_text=cv_text,
            job_title=job_info.get("title", "Role"),
            company=job_info.get("company", "Company"),
            job_description=job_info.get("description", "")
        )

        applied = apply_replacements_in_place(doc, replacements)
        doc.save(output_filepath, garbage=4, deflate=True)
        doc.close()

        return {
            "status": "success",
            "filename": filename,
            "filepath": os.path.abspath(output_filepath),
            "changes_count": len(applied)
        }
    except Exception as e:
        doc.close()
        return {"status": "error", "message": str(e)}
