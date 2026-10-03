"""
api.py
FastAPI application layer for LexiCore.

Spec reference: Phase 1 report section 7.1.2 (Application Layer) and
Figure 4.1 (sequence diagram). The 3-tier architecture specifies
Streamlit -> HTTP -> FastAPI -> NLP pipeline -> SQLite.

Run with:
    uvicorn api:app --reload --port 8000

Then the interactive docs are at  http://localhost:8000/docs
(FastAPI generates these automatically from the type hints below -
worth showing in a demo.)

WHY THIS LAYER EXISTS

Before this, dashboard.py imported the pipeline modules and called them
directly. That works, but it ties the pipeline to one specific UI. Behind
an HTTP API, the same pipeline can serve a Streamlit dashboard, a mobile
app, a script, or a different frontend entirely - none of which need to
know Python or have the 387MB model on their machine.

The honest trade-off: for a single-user desktop tool this adds a network
hop between two processes on the same laptop. The benefit is architectural
(separation of concerns, independent scaling, reusability), not
performance. The spec specifies it, and it is the correct shape for a
system intended to grow beyond one user.

MODEL LOADING

LEGAL-BERT (~110M parameters) takes ~18s to initialise on CPU. The lifespan
handler below loads it once when the server starts, so no individual
request pays that cost. This is exactly the deployment pattern NFR2
assumes - in dashboard.py the same thing had to be faked with session
state.
"""

import hashlib
import os
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from segmenter import segment_pdf
from classifier import classify_clauses, load_bert
from risk_scorer import score_clauses, summarize as risk_summarize
from summarizer import summarize as build_summary
import database as db

try:
    from ner import extract_from_contract
    NER_AVAILABLE = True
except Exception:          # spaCy or its model not installed
    NER_AVAILABLE = False


# ── Response models ─────────────────────────────────────────
# Pydantic models define the shape of every response. FastAPI uses them to
# validate output, generate the OpenAPI schema, and build the /docs page.
# They are also living documentation of the API contract.

class ClauseOut(BaseModel):
    clause_index: int
    clause_text: str
    clause_type: str
    confidence: Optional[float] = None
    risk_level: str
    risk_score: int
    reasons: List[str] = []


class StatsOut(BaseModel):
    total_clauses: int
    high: int
    medium: int
    low: int
    overall_score: int
    overall_level: str


class ProvisionOut(BaseModel):
    clause_type: str
    risk_level: str
    risk_score: int
    quote: str
    reasons: List[str] = []


class SummaryOut(BaseModel):
    overview: List[str] = []
    provisions: List[ProvisionOut] = []
    risk_areas: List[tuple] = []
    method: str = ""


class AnalysisOut(BaseModel):
    contract_id: Optional[int] = None
    filename: str
    analysis_time: Optional[float] = None
    stats: StatsOut
    summary: Optional[SummaryOut] = None
    clauses: List[ClauseOut]
    entities: dict = Field(default_factory=dict)


class ContractListItem(BaseModel):
    contract_id: int
    filename: str
    upload_date: str
    total_clauses: int
    overall_score: int
    overall_level: str


class HealthOut(BaseModel):
    status: str
    model_loaded: bool
    ner_available: bool
    contracts_stored: int


# ── Lifespan: load the model once at startup ────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs once before the server accepts requests, and once on shutdown.

    Loading LEGAL-BERT here means the ~18s initialisation happens at
    startup rather than on the first user's request. This is the standard
    deployment pattern and the one NFR2's timing figures assume.
    """
    print("Starting LexiCore API...")
    db.init_db()
    try:
        load_bert()
        app.state.model_ready = True
        print("LEGAL-BERT loaded.")
    except Exception as e:
        app.state.model_ready = False
        print(f"WARNING: model not loaded - {e}")
    yield
    print("Shutting down.")


app = FastAPI(
    title="LexiCore API",
    description="Legal contract risk analysis - clause classification, "
                "risk scoring, summarisation and entity extraction.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS lets a browser-based frontend on a different port call this API.
# Streamlit runs on 8501, this runs on 8000 - different origins, so
# without this the browser would block the requests.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # single-user local tool; tighten for deploy
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Core pipeline, shared by the endpoints ──────────────────
def _run_pipeline(pdf_bytes: bytes, filename: str, with_ner: bool = True):
    """
    PDF bytes -> full analysis. Writes to a temp file because PyMuPDF
    needs a path; the directory is removed in a finally block (NFR5).
    """
    tmp_dir = tempfile.mkdtemp(prefix="lexicore_api_")
    tmp_path = os.path.join(tmp_dir, filename)

    try:
        with open(tmp_path, "wb") as f:
            f.write(pdf_bytes)

        started = time.perf_counter()

        clauses = segment_pdf(tmp_path)
        if not clauses:
            raise HTTPException(
                status_code=422,
                detail="No clauses could be extracted. The PDF may be a "
                       "scanned image with no text layer."
            )

        scored = score_clauses(classify_clauses(clauses))
        stats = risk_summarize(scored)
        summary = build_summary(scored, stats)

        entities = {}
        if with_ner and NER_AVAILABLE:
            try:
                entities = extract_from_contract(scored)
            except Exception as e:
                print(f"NER failed, continuing without it: {e}")

        elapsed = time.perf_counter() - started
        return scored, stats, summary, entities, elapsed

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _to_clause_list(scored):
    return [
        ClauseOut(
            clause_index=i,
            clause_text=c["clause_text"],
            clause_type=c["clause_type"],
            confidence=c.get("confidence"),
            risk_level=c["risk_level"],
            risk_score=c["risk_score"],
            reasons=c.get("reasons", []),
        )
        for i, c in enumerate(scored)
    ]


# ── Endpoints ───────────────────────────────────────────────
@app.get("/health", response_model=HealthOut, tags=["system"])
def health():
    """Is the server up, is the model loaded, how much is stored."""
    totals = db.stats_overview()
    return HealthOut(
        status="ok",
        model_loaded=getattr(app.state, "model_ready", False),
        ner_available=NER_AVAILABLE,
        contracts_stored=totals["contracts"],
    )


@app.post("/analyze", response_model=AnalysisOut, tags=["analysis"])
async def analyze(file: UploadFile = File(...), save: bool = True):
    """
    Upload a PDF contract and get back the full analysis.

    This is the endpoint the sequence diagram in the Phase 1 report
    describes: the frontend posts a file, the backend runs extraction,
    segmentation, classification, risk scoring, summarisation and NER,
    persists the result, and returns it.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Empty file.")

    scored, stats, summary, entities, elapsed = _run_pipeline(
        pdf_bytes, file.filename
    )

    contract_id = None
    if save:
        # Duplicate check by content hash against the DATABASE, not
        # in-memory state (P41).
        content_hash = hashlib.sha256(pdf_bytes).hexdigest()
        existing = db.find_by_hash(content_hash)
        if existing is None:
            contract_id = db.save_analysis(
                file.filename, scored, stats, summary,
                analysis_time=elapsed, content_hash=content_hash,
                entities=entities
            )
        else:
            contract_id = existing

    return AnalysisOut(
        contract_id=contract_id,
        filename=file.filename,
        analysis_time=round(elapsed, 2),
        stats=StatsOut(**stats),
        summary=SummaryOut(**summary) if summary else None,
        clauses=_to_clause_list(scored),
        entities=entities,
    )


@app.get("/contracts", response_model=List[ContractListItem], tags=["storage"])
def list_contracts(limit: int = 50):
    """Previously analysed contracts, newest first."""
    return [ContractListItem(**c) for c in db.list_contracts(limit=limit)]


@app.get("/contracts/{contract_id}", response_model=AnalysisOut,
         tags=["storage"])
def get_contract(contract_id: int):
    """
    Reload a saved analysis. Returns in the same shape as /analyze, so a
    client renders a stored result with the same code it uses for a fresh
    one - and without paying the pipeline cost again.
    """
    record = db.load_analysis(contract_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Contract not found.")

    return AnalysisOut(
        contract_id=record["contract_id"],
        filename=record["filename"],
        analysis_time=record["analysis_time"],
        stats=StatsOut(**record["stats"]),
        summary=SummaryOut(**record["summary"]) if record["summary"] else None,
        clauses=_to_clause_list(record["scored"]),
        entities=record.get("entities") or {},
    )


@app.delete("/contracts/{contract_id}", tags=["storage"])
def delete_contract(contract_id: int):
    """Delete a saved analysis and everything attached to it (CASCADE)."""
    if db.load_analysis(contract_id) is None:
        raise HTTPException(status_code=404, detail="Contract not found.")
    db.delete_contract(contract_id)
    return {"deleted": contract_id}


@app.get("/stats", tags=["system"])
def stats():
    """Aggregate figures across everything stored."""
    return db.stats_overview()