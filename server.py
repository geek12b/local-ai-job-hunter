import os
import sys
import threading
import webbrowser
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
from tailor_engine import run_cv_tailoring

app = FastAPI(title="Job Search & CV Tailoring Portal")

DASHBOARD_PATH = "data_folder/output/target_jobs_portal.html"
RAW_JOBS_CSV = "data_folder/output/collected_raw_jobs.csv"

class TailorRequest(BaseModel):
    job_url: str

@app.get("/", response_class=HTMLResponse)
def get_dashboard():
    if not os.path.exists(DASHBOARD_PATH):
        raise HTTPException(
            status_code=404, 
            detail="Dashboard not generated yet. Run 'python3 run_pipeline.py config_collector.yaml' first."
        )
    with open(DASHBOARD_PATH, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

@app.post("/api/tailor")
def tailor_cv_endpoint(req: TailorRequest):
    if not os.path.exists(RAW_JOBS_CSV):
        raise HTTPException(status_code=404, detail="Job database not found.")
    
    df = pd.read_csv(RAW_JOBS_CSV)
    match = df[df["job_url"] == req.job_url]
    if match.empty:
        raise HTTPException(status_code=404, detail="Job listing not found in local database.")
    
    job_row = match.iloc[0].to_dict()
    result = run_cv_tailoring(job_row)
    if result["status"] == "error":
        raise HTTPException(status_code=500, detail=result["message"])
    return result

@app.get("/download/{filename}")
def download_cv(filename: str):
    file_path = os.path.join("tailored_cvs", filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Requested file does not exist.")
    return FileResponse(file_path, media_type="application/pdf", filename=filename)

def open_browser():
    webbrowser.open_new("http://127.0.0.1:8000")

if __name__ == "__main__":
    import uvicorn
    # Automatically open default browser after server initializes
    threading.Timer(1.2, open_browser).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)
