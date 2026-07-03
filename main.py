"""
Plastic Ledger - Environmental Forensic AI System
FastAPI Backend Entry Point
"""
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api import segmentation, classification, backtracking, degradation, pipeline

app = FastAPI(
    title="Plastic Ledger API",
    description="AI-powered environmental forensic system for microplastic detection and source attribution",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(segmentation.router, prefix="/api/v1/segmentation", tags=["Segmentation"])
app.include_router(classification.router, prefix="/api/v1/classification", tags=["Classification"])
app.include_router(backtracking.router, prefix="/api/v1/backtracking", tags=["Backtracking"])
app.include_router(degradation.router, prefix="/api/v1/degradation", tags=["Degradation"])
app.include_router(pipeline.router, prefix="/api/v1/pipeline", tags=["Pipeline"])

@app.get("/health")
def health_check():
    return {"status": "operational", "system": "Plastic Ledger v1.0"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
