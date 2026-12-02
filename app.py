"""
Main FastAPI Application for AI-Powered Palm Reading & Intelligent Chatbot
NIBM / Kandy Innovation Centre - Digital Image Processing (ICA 01)
"""

import asyncio
import secrets
import time
import uuid
from pathlib import Path
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.biometric_engine import (
    DEFAULT_SIMILARITY_THRESHOLD,
    delete_enrolled_user,
    enroll_user_palm_template,
    list_enrolled_users_and_logs,
    run_biometric_evaluation_benchmark,
    seed_default_enrolled_users,
    verify_user_palm,
)
from backend.config import (
    ACADEMIC_DISCLAIMER_EN,
    ACADEMIC_DISCLAIMER_SI,
    FRONTEND_DIR,
    SAMPLE_PALMS_DIR,
    app_config,
)
from backend.feature_extractor import extract_palm_features, get_yolo_model
from backend.image_processor import process_palm_image_pipeline
from backend.knowledge_base import PALMISTRY_KNOWLEDGE_CHUNKS
from backend.llm_service import (
    _build_comparative_cv_summary,
    chat_with_palmistry_assistant,
    generate_palmistry_report,
    reset_llm_cooldown,
)
from backend.palmistry_rules import answer_offline_palmistry_question, build_mystic_reading
from backend.validator import validate_palm_image

app = FastAPI(
    title="Palm Reader AI: Mystic & Academic Edition",
    description="AI-Powered Dual-Palm Reading, OpenCV DIP Pipeline, YOLOv11-Pose Feature Extractor & RAG Chatbot",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_no_cache_headers(request: Request, call_next):
    """Prevents browser heuristic disk-caching of index.html, JS, CSS, and API responses."""
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith(("/js/", "/css/", "/api/")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


# In-memory session store (minimizes retention per Section 10 Privacy rules)
SESSIONS: dict[str, dict] = {}

# Server-side biometric authentication sessions (token -> session metadata)
AUTH_SESSIONS: dict[str, dict] = {}
# One-time scan challenges issued only when the user captures via camera or picks a palm photo
AUTH_CHALLENGES: dict[str, dict] = {}
AUTH_CHALLENGE_TTL_SEC = 300  # 5 minutes
AUTH_COOKIE_NAME = "palm_auth_session"
AUTH_SESSION_TTL_SEC = 4 * 3600  # 4 hours
MIN_LOGIN_THRESHOLD_PCT = 75.0


def _extract_auth_token(request: Request) -> str | None:
    token = request.headers.get("X-Auth-Token") or request.cookies.get(AUTH_COOKIE_NAME)
    if token:
        return token.strip()
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return None


def _get_valid_auth_session(request: Request) -> dict | None:
    token = _extract_auth_token(request)
    if not token:
        return None
    sess = AUTH_SESSIONS.get(token)
    if not sess:
        return None
    if time.time() > sess["expires_at"]:
        AUTH_SESSIONS.pop(token, None)
        return None
    return sess


def require_biometric_session(request: Request) -> dict:
    """Enforces server-side Palm ID biometric authentication before accessing reading/chat APIs."""
    sess = _get_valid_auth_session(request)
    if not sess:
        raise HTTPException(
            status_code=401,
            detail="Biometric Palm ID authentication required. Please scan your Left Palm to log in.",
        )
    return sess


class ConfigUpdateRequest(BaseModel):
    provider: str | None = None
    gemini_api_key: str | None = None
    openai_api_key: str | None = None
    deepseek_api_key: str | None = None
    gemini_model: str | None = None
    openai_model: str | None = None
    deepseek_model: str | None = None
    deepseek_base_url: str | None = None


class GenerateReportRequest(BaseModel):
    session_id: str
    language: str = "bilingual"


class ChatRequest(BaseModel):
    session_id: str
    message: str
    language: str = "bilingual"
    history: list[dict] = []


@app.on_event("startup")
async def startup_event() -> None:
    """Preloads the AI Pose model and initializes the SQLite Biometric Authentication database."""
    try:
        get_yolo_model()
        seed_default_enrolled_users()
    except Exception as exc:
        print(f"[WARNING] Startup initialization error: {exc}")


@app.get("/api/config")
async def get_config_status() -> dict:
    """Returns safe configuration status, sample test pairs, and RAG documentation metadata."""
    samples = [
        {
            "id": "pair1",
            "title_en": "Test Pair 01: Clear Studio Dual Palms",
            "title_si": "ආදර්ශ යුගල 01: පැහැදිලි වම් සහ දකුණු අත්ල",
            "left_url": "/assets/sample_palms/pair1_left.jpg",
            "right_url": "/assets/sample_palms/pair1_right.jpg",
            "type": "valid",
        },
        {
            "id": "pair2",
            "title_en": "Test Pair 02: Warm Natural Light Palms",
            "title_si": "ආදර්ශ යුගල 02: ස්වභාවික ආලෝකය සහිත අත්ල",
            "left_url": "/assets/sample_palms/pair2_left.jpg",
            "right_url": "/assets/sample_palms/pair2_right.jpg",
            "type": "valid",
        },
        {
            "id": "pair3",
            "title_en": "Test Pair 03: Deep Crease Dual Palms",
            "title_si": "ආදර්ශ යුගල 03: ගැඹුරු රේඛා සහිත අත්ල",
            "left_url": "/assets/sample_palms/pair3_left.jpg",
            "right_url": "/assets/sample_palms/pair3_right.jpg",
            "type": "valid",
        },
        {
            "id": "low_quality",
            "title_en": "Test Case 04: Blurry & Dark Input (Validation Error Demo)",
            "title_si": "පරීක්ෂණ අවස්ථාව 04: බොඳ වූ / අඳුරු ජායාරූපය (Error Test)",
            "left_url": "/assets/sample_palms/low_quality_blurry.jpg",
            "right_url": "/assets/sample_palms/pair1_right.jpg",
            "type": "error_demo",
        },
    ]
    return {
        "config": app_config.to_public_dict(),
        "samples": samples,
        "knowledge_base_count": len(PALMISTRY_KNOWLEDGE_CHUNKS),
        "disclaimer_en": ACADEMIC_DISCLAIMER_EN,
        "disclaimer_si": ACADEMIC_DISCLAIMER_SI,
    }


@app.post("/api/config")
async def update_config_settings(req: ConfigUpdateRequest) -> dict:
    """Updates the active LLM provider and API key from the mobile app settings modal."""
    app_config.update(
        provider=req.provider,
        gemini_api_key=req.gemini_api_key,
        openai_api_key=req.openai_api_key,
        deepseek_api_key=req.deepseek_api_key,
        gemini_model=req.gemini_model,
        openai_model=req.openai_model,
        deepseek_model=req.deepseek_model,
        deepseek_base_url=req.deepseek_base_url,
    )
    reset_llm_cooldown()
    return {
        "status": "updated",
        "config": app_config.to_public_dict(),
    }


@app.post("/api/validate-single")
async def validate_single_palm_endpoint(
    hand_side: str = Form("left"),
    file: UploadFile = File(...),
    _auth: dict = Depends(require_biometric_session),
) -> JSONResponse:
    """
    Task 01 + Quick Scan Preview: Validates a single uploaded/captured palm photo
    and returns instant quality metrics + YOLOv11-Pose neon line preview.
    """
    file_bytes = await file.read()
    is_valid, img_bgr, val_report = validate_palm_image(
        file_bytes=file_bytes,
        filename=file.filename or "palm.jpg",
        content_type=file.content_type or "image/jpeg",
        hand_side=hand_side,
    )

    if not is_valid or img_bgr is None:
        return JSONResponse(
            status_code=200,
            content={
                "valid": False,
                "validation": val_report,
                "preview": None,
            },
        )

    dip_res = process_palm_image_pipeline(img_bgr, target_size=640)
    feat_res = extract_palm_features(dip_res, hand_side=hand_side)

    return JSONResponse(
        status_code=200,
        content={
            "valid": True,
            "validation": val_report,
            "preview": {
                "annotated_mystic_b64": feat_res["annotated_mystic_b64"],
                "annotated_academic_b64": feat_res["annotated_academic_b64"],
                "scan_scores": feat_res["scan_scores"],
                "palm_shape": feat_res["palm_shape"],
                "lines": feat_res["lines"],
                "uncertainty_summary": feat_res["uncertainty_summary"],
            },
        },
    )


@app.post("/api/analyze-dual")
async def analyze_dual_palms_endpoint(
    left_palm: UploadFile = File(...),
    right_palm: UploadFile = File(...),
    language: str = Form("bilingual"),
    _auth: dict = Depends(require_biometric_session),
) -> JSONResponse:
    """
    Full End-to-End Workflow (Tasks 01, 02, 03, 04):
    1. Validates both Left and Right palm photographs
    2. Runs 6-stage OpenCV Digital Image Processing pipeline on both palms
    3. Extracts & annotates major palm lines using `palm_yolo_best.pt` + OpenCV geometry
    4. Generates Comparative Palmistry Report via Specialized RAG LLM (if API key configured)
    """
    left_bytes = await left_palm.read()
    right_bytes = await right_palm.read()
    left_name = left_palm.filename or "left.jpg"
    right_name = right_palm.filename or "right.jpg"
    left_ct = left_palm.content_type or "image/jpeg"
    right_ct = right_palm.content_type or "image/jpeg"

    def _run_cv_and_rule_pipeline() -> dict:
        l_valid, l_bgr, l_val = validate_palm_image(left_bytes, left_name, left_ct, "left")
        r_valid, r_bgr, r_val = validate_palm_image(right_bytes, right_name, right_ct, "right")

        if not l_valid or not r_valid or l_bgr is None or r_bgr is None:
            return {
                "success": False,
                "error_stage": "validation",
                "left_validation": l_val,
                "right_validation": r_val,
            }

        # Task 02: 6-Stage OpenCV DIP Pipeline
        l_dip = process_palm_image_pipeline(l_bgr, target_size=640)
        r_dip = process_palm_image_pipeline(r_bgr, target_size=640)

        # Task 03: YOLOv11-Pose + OpenCV Feature Identification
        l_feat = extract_palm_features(l_dip, hand_side="left")
        r_feat = extract_palm_features(r_dip, hand_side="right")

        # Remove internal numpy arrays before JSON serialization
        l_dip_clean = {k: v for k, v in l_dip.items() if k != "_arrays"}
        r_dip_clean = {k: v for k, v in r_dip.items() if k != "_arrays"}

        comparative_cv = _build_comparative_cv_summary(l_feat, r_feat, l_val, r_val)
        mystic_reading = build_mystic_reading(
            left_features=l_feat,
            right_features=r_feat,
            left_validation=l_val,
            right_validation=r_val,
            language=language,
        )
        return {
            "success": True,
            "left_validation": l_val,
            "right_validation": r_val,
            "left_dip": l_dip_clean,
            "right_dip": r_dip_clean,
            "left_features": l_feat,
            "right_features": r_feat,
            "comparative_cv": comparative_cv,
            "mystic_reading": mystic_reading,
        }

    # Execute CV + YOLOv11-Pose + Rule Engine in a worker thread (finishes in ~2-3s, never blocked by cloud LLM!)
    cv_res = await asyncio.to_thread(_run_cv_and_rule_pipeline)
    if not cv_res.get("success"):
        return JSONResponse(status_code=200, content=cv_res)

    session_id = str(uuid.uuid4())
    llm_configured = app_config.has_valid_key()

    SESSIONS[session_id] = {
        "session_id": session_id,
        "left_validation": cv_res["left_validation"],
        "right_validation": cv_res["right_validation"],
        "left_dip": cv_res["left_dip"],
        "right_dip": cv_res["right_dip"],
        "left_features": cv_res["left_features"],
        "right_features": cv_res["right_features"],
        "comparative_cv": cv_res["comparative_cv"],
        "mystic_reading": cv_res["mystic_reading"],
        "report": None,
    }

    # Keep only last 15 sessions in memory to respect data minimization (Section 10)
    if len(SESSIONS) > 15:
        oldest_key = next(iter(SESSIONS))
        SESSIONS.pop(oldest_key, None)

    return JSONResponse(
        status_code=200,
        content={
            "success": True,
            "session_id": session_id,
            "left_validation": cv_res["left_validation"],
            "right_validation": cv_res["right_validation"],
            "left_dip": cv_res["left_dip"],
            "right_dip": cv_res["right_dip"],
            "left_features": cv_res["left_features"],
            "right_features": cv_res["right_features"],
            "comparative_cv": cv_res["comparative_cv"],
            "mystic_reading": cv_res["mystic_reading"],
            "report": None,
            "llm_configured": llm_configured,
            "llm_error": None,
            "disclaimer_en": ACADEMIC_DISCLAIMER_EN,
            "disclaimer_si": ACADEMIC_DISCLAIMER_SI,
        },
    )


@app.post("/api/generate-report")
async def generate_report_for_session(
    req: GenerateReportRequest,
    _auth: dict = Depends(require_biometric_session),
) -> JSONResponse:
    """Generates or refreshes the Task 04 LLM report for an already-analyzed session with a strict 30s timeout."""
    session = SESSIONS.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session expired or not found. Please run dual-palm analysis again.")

    try:
        report_data = await asyncio.wait_for(
            asyncio.to_thread(
                generate_palmistry_report,
                left_features=session["left_features"],
                right_features=session["right_features"],
                left_validation=session["left_validation"],
                right_validation=session["right_validation"],
                language=req.language,
                mystic_reading=session.get("mystic_reading"),
            ),
            timeout=30.0,
        )
        session["report"] = report_data
        return JSONResponse(status_code=200, content={"success": True, "report": report_data})
    except asyncio.TimeoutError:
        return JSONResponse(
            status_code=200,
            content={
                "success": False,
                "error": "AI provider timed out after 30s. Your instant YOLOv11 Mystic Dashboard is already ready — check your API key/network or tap Regenerate.",
            },
        )
    except Exception as exc:
        return JSONResponse(status_code=200, content={"success": False, "error": str(exc)})


@app.post("/api/chat")
async def chatbot_endpoint(
    req: ChatRequest,
    _auth: dict = Depends(require_biometric_session),
) -> JSONResponse:
    """Task 05: Context-Aware AI Chatbot grounded in extracted dual-palm CV features & report."""
    session = SESSIONS.get(req.session_id)
    if not session:
        raise HTTPException(
            status_code=404,
            detail="No active palm reading session found. Please upload and analyze your Left and Right palms first.",
        )

    try:
        chat_res = await asyncio.wait_for(
            asyncio.to_thread(
                chat_with_palmistry_assistant,
                user_message=req.message,
                session_context=session,
                chat_history=req.history,
                language=req.language,
            ),
            timeout=10.0,
        )
        return JSONResponse(status_code=200, content={"success": True, **chat_res})
    except asyncio.TimeoutError:
        mystic = session.get("mystic_reading")
        if mystic:
            fallback_reply = answer_offline_palmistry_question(
                user_message=req.message,
                mystic_reading=mystic,
                language=req.language,
            )
            return JSONResponse(
                status_code=200,
                content={
                    "success": True,
                    "reply": fallback_reply,
                    "rag_sources_used": [r.get("code", "RULE") for r in mystic.get("triggered_rules", [])[:4]],
                },
            )
        return JSONResponse(
            status_code=200,
            content={"success": False, "error": "AI Chatbot timed out. Please try again."},
        )
    except Exception as exc:
        return JSONResponse(
            status_code=200,
            content={"success": False, "error": str(exc)},
        )


# ==========================================================================
# Palm-Based Biometric Authentication Endpoints (Enrollment, 1:1 Login, Audit, Evaluation)
# ==========================================================================
@app.get("/api/biometric/status")
async def biometric_status_endpoint() -> JSONResponse:
    """Returns enrolled biometric templates (without raw vectors), recent audit logs, and threshold."""
    seed_default_enrolled_users()
    data = list_enrolled_users_and_logs()
    return JSONResponse(
        status_code=200,
        content={
            "default_threshold_pct": round(DEFAULT_SIMILARITY_THRESHOLD * 100.0, 1),
            **data,
        },
    )


@app.post("/api/biometric/enroll")
async def biometric_enroll_endpoint(
    user_id: str = Form(...),
    display_name: str = Form(""),
    hand_side: str = Form("left"),
    consent_given: bool = Form(True),
    samples: list[UploadFile] = File(...),
) -> JSONResponse:
    """
    FR01 & FR07: Registers a consenting user with a unique User ID and at least 3 images
    of the same palm, constructs a reproducible biometric template, and stores it in SQLite.
    """
    raw_list: list[bytes] = []
    for f in samples:
        b = await f.read()
        if b:
            raw_list.append(b)

    res = enroll_user_palm_template(
        user_id=user_id,
        display_name=display_name or user_id,
        images_bytes_list=raw_list,
        hand_side=hand_side,
        consent_given=consent_given,
    )
    return JSONResponse(status_code=200, content=res)


@app.get("/api/biometric/challenge")
async def biometric_challenge_endpoint(source: str = "camera") -> JSONResponse:
    """Issues a short-lived, single-use biometric scan challenge bound to an explicit camera/file capture."""
    src = (source or "").strip().lower()
    if src not in ("camera", "file_upload"):
        raise HTTPException(status_code=400, detail="Invalid capture source. Must be 'camera' or 'file_upload'.")
    now = time.time()
    # Prune expired challenges
    expired = [k for k, v in AUTH_CHALLENGES.items() if now > v["expires_at"]]
    for k in expired:
        AUTH_CHALLENGES.pop(k, None)
    if len(AUTH_CHALLENGES) > 200:
        oldest = next(iter(AUTH_CHALLENGES))
        AUTH_CHALLENGES.pop(oldest, None)

    nonce = secrets.token_urlsafe(24)
    AUTH_CHALLENGES[nonce] = {"source": src, "expires_at": now + AUTH_CHALLENGE_TTL_SEC}
    return JSONResponse(status_code=200, content={"challenge": nonce, "source": src})


@app.post("/api/biometric/verify")
async def biometric_verify_endpoint(
    claimed_user_id: str = Form(...),
    threshold_pct: float = Form(75.0),
    matching_mode: str = Form("fused"),
    capture_source: str = Form(""),
    auth_challenge: str = Form(""),
    probe_palm: UploadFile = File(...),
) -> JSONResponse:
    """
    FR08 & 4B: 1:1 Biometric Verification (Left-Palm Login).
    Compares a fresh palm image against the claimed user's enrolled template and logs the attempt.
    Enforces:
      1. Explicit fresh capture via camera or file upload + single-use server challenge nonce
         (blocks stale cached pages and one-click un-scanned login bypasses).
      2. Mandatory YOLOv11-Pose palm-line detection inside verify_user_palm().
      3. Server-side minimum similarity threshold floor and HttpOnly auth session issuance.
    """
    src = (capture_source or "").strip().lower()
    nonce = (auth_challenge or "").strip()
    challenge_rec = AUTH_CHALLENGES.pop(nonce, None) if nonce else None
    now = time.time()

    if (
        src not in ("camera", "file_upload")
        or challenge_rec is None
        or now > challenge_rec["expires_at"]
        or challenge_rec["source"] != src
    ):
        resp = JSONResponse(
            status_code=200,
            content={
                "success": False,
                "outcome": "Fresh Palm Scan Required",
                "authenticated": False,
                "error": (
                    "Fresh palm scan required. Please refresh the page (Ctrl+F5) and capture your Left Palm "
                    "using the Camera or Choose Palm Photo before logging in. "
                    "(නව වම් අත්ලේ ඡායාරූපයක් ස්කෑන් කර හෝ තෝරා ලබා දී නැවත උත්සාහ කරන්න.)"
                ),
            },
        )
        resp.delete_cookie(key=AUTH_COOKIE_NAME)
        return resp

    probe_bytes = await probe_palm.read()
    if not probe_bytes:
        resp = JSONResponse(
            status_code=200,
            content={
                "success": False,
                "outcome": "Invalid Image",
                "authenticated": False,
                "error": "No palm image received. Please scan or upload your Left Palm.",
            },
        )
        resp.delete_cookie(key=AUTH_COOKIE_NAME)
        return resp

    effective_threshold_pct = max(MIN_LOGIN_THRESHOLD_PCT, min(95.0, float(threshold_pct)))
    res = verify_user_palm(
        claimed_user_id=claimed_user_id,
        probe_bytes=probe_bytes,
        threshold=effective_threshold_pct / 100.0,
        matching_mode=matching_mode,
    )

    response = JSONResponse(status_code=200, content=res)
    if res.get("authenticated"):
        token = secrets.token_urlsafe(32)
        now = time.time()
        AUTH_SESSIONS[token] = {
            "user_id": res.get("user_id"),
            "display_name": res.get("display_name"),
            "created_at": now,
            "expires_at": now + AUTH_SESSION_TTL_SEC,
        }
        # Cap stored auth sessions to prevent unbounded memory growth
        if len(AUTH_SESSIONS) > 100:
            oldest_tok = next(iter(AUTH_SESSIONS))
            AUTH_SESSIONS.pop(oldest_tok, None)

        res["auth_token"] = token
        response = JSONResponse(status_code=200, content=res)
        response.set_cookie(
            key=AUTH_COOKIE_NAME,
            value=token,
            httponly=True,
            samesite="lax",
            max_age=AUTH_SESSION_TTL_SEC,
        )
    else:
        response.delete_cookie(key=AUTH_COOKIE_NAME)
    return response


@app.post("/api/biometric/logout")
async def biometric_logout_endpoint(request: Request) -> JSONResponse:
    """Invalidates the active biometric authentication session token and clears the auth cookie."""
    token = _extract_auth_token(request)
    if token:
        AUTH_SESSIONS.pop(token, None)
    response = JSONResponse(status_code=200, content={"success": True, "authenticated": False})
    response.delete_cookie(key=AUTH_COOKIE_NAME)
    return response


@app.get("/api/biometric/session")
async def biometric_session_status_endpoint(request: Request) -> JSONResponse:
    """Returns whether the current browser/client holds a valid server-verified biometric session."""
    sess = _get_valid_auth_session(request)
    if not sess:
        return JSONResponse(status_code=200, content={"authenticated": False})
    return JSONResponse(
        status_code=200,
        content={
            "authenticated": True,
            "user_id": sess["user_id"],
            "display_name": sess["display_name"],
        },
    )


@app.get("/api/biometric/evaluate")
async def biometric_evaluate_endpoint(threshold_pct: float = 75.0) -> JSONResponse:
    """
    Section 9 & 10: Runs Genuine vs Impostor verification trials and returns FAR, FRR,
    Accuracy, Mean Latency, and Confusion Matrices for Approach A, Approach B, and Fusion.
    """
    res = run_biometric_evaluation_benchmark(threshold=float(threshold_pct) / 100.0)
    return JSONResponse(status_code=200, content=res)


@app.delete("/api/biometric/user/{user_id}")
async def biometric_delete_user_endpoint(user_id: str) -> JSONResponse:
    """Section 11: Withdraws consent and deletes a user's stored biometric template."""
    deleted = delete_enrolled_user(user_id)
    return JSONResponse(status_code=200, content={"deleted": deleted, "user_id": user_id})


# Mount static frontend assets
app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR / "assets")), name="assets")
app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="css")
app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="js")


@app.get("/manifest.json")
async def serve_manifest() -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "manifest.json"))


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "index.html"))
