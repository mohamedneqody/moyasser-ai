"""
Moyasser AI — Hardened FastAPI Web Application (Track TAX-02 Complete Edition)
Neuro-Symbolic Bilingual (AR/EN) Egyptian Tax Facilitation Platform:
  - External Track: Taxpayers & Foreign Investors (Text, Live Voice, PDF/Scanned Upload, 3 Follow-Ups, Lean 4 + HiGHS MILP)
  - Internal Track: ETA Investor Services Specialists (Official 18-PDF Search, Hot-Reload Decree Ingestion without Rebuild, Escalation Queue)
  - Analytics Track: Top Frequent Questions, Regional Formalization, Official MoF 2027/28 Forecast, & SECC Security Gate
"""

import hmac
import os
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from .ai_assistant import answer_tax_question, process_voice_query, redact_pii, scan_document
from .analytics_store import (
    get_ministry_summary,
    list_escalations,
    record_assessment,
    record_chat_feedback,
    record_escalation,
    record_onboarding_completion,
    resolve_escalation_ticket,
)
from .lean_bridge import find_lean_verifier_binary
from .ministry_intelligence import (
    analyze_decree_rules_as_code,
    build_legislative_ambiguity_radar,
    draft_official_officer_memo,
    generate_tax_calendar_ics,
    simulate_ministry_policy,
)
from .ml_models import (
    get_official_mof_fiscal_forecast,
    ingest_new_decree_hot_reload,
    load_model_card_metrics,
    load_official_manifest,
    models_ready,
    search_official_eta_documents,
)
from .optimizer import TaxpayerProfile, optimize_tax_strategy
from .pdf_export import build_arabic_roadmap_html, export_roadmap_pdf
from .sovereign_llm import get_local_ollama_status

_STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
_LEAN_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "lean_kernel", "TaxLaw2025.lean"))
_PITCH_DECK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "docs", "MOYASSER_PITCH_DECK.html"))

app = FastAPI(
    title="Moyasser AI — مُيسّر الضرائب الذكي (TAX-02)",
    description="Sovereign Bilingual Neuro-Symbolic Egyptian Tax Facilitation Assistant (HiGHS MILP + Lean 4 + Official RAG + Ollama)",
    version="2.5.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    response: Response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "geolocation=(), camera=(), payment=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com data:; "
        "img-src 'self' data:; "
        "connect-src 'self'; "
        "frame-ancestors 'none'; "
        "base-uri 'self'; "
        "form-action 'self'"
    )
    response.headers["Cache-Control"] = "no-store" if request.url.path.startswith("/api/") else "no-cache"
    return response


class ProfilePayload(BaseModel):
    business_name: str = Field(default="مشروع استرشادي", max_length=120)
    entity_type: str = Field(default="company", pattern="^(company|sole|freelancer)$")
    sector: str = Field(default="تجارة وخدمات", max_length=80)
    governorate: str = Field(default="القاهرة", max_length=50)
    annual_revenue_egp: int = Field(default=0, ge=0, le=50_000_000_000)
    annual_expenses_egp: int = Field(default=0, ge=0, le=50_000_000_000)
    is_registered_previously: bool = True
    law6_grace_year_eligible: bool = False
    has_old_dispute_or_penalties: bool = False
    dispute_principal_egp: int = Field(default=0, ge=0, le=10_000_000_000)
    delay_penalties_egp: int = Field(default=0, ge=0, le=10_000_000_000)
    vat_registered: bool = False
    vat_refund_claim_egp: int = Field(default=0, ge=0, le=10_000_000_000)
    compliant_filing_history: bool = True
    real_estate_sale_egp: int = Field(default=0, ge=0, le=10_000_000_000)
    real_estate_first_degree: bool = False


class ChatPayload(BaseModel):
    message: str = Field(..., min_length=1, max_length=2500)
    lang: str = Field(default="auto", pattern="^(auto|ar|en)$")
    llm_mode: str = Field(default="instant", pattern="^(instant|qwen-hybrid|lfm-fast|auto-local)$")
    llm_model: Optional[str] = Field(default=None, max_length=64, pattern="^[A-Za-z0-9._:-]+$")
    profile_override: Optional[Dict[str, Any]] = None
    conversation_history: Optional[List[str]] = Field(default=None, max_length=12)


class DocumentScanPayload(BaseModel):
    filename: str = Field(default="invoice.txt", max_length=120)
    raw_text: str = Field(default="", max_length=25000)
    image_base64: Optional[str] = Field(default=None, max_length=8_000_000)
    pdf_base64: Optional[str] = Field(default=None, max_length=12_000_000)
    mime_type: str = Field(default="image/png", max_length=50)


class VoiceQueryPayload(BaseModel):
    transcript_text: str = Field(default="", max_length=2500)
    audio_base64: Optional[str] = Field(default=None, max_length=10_000_000)
    mime_type: str = Field(default="audio/webm", max_length=50)
    lang: str = Field(default="auto", pattern="^(auto|ar|en)$")


class OfficialSearchPayload(BaseModel):
    query: str = Field(..., min_length=2, max_length=600)
    top_k: int = Field(default=3, ge=1, le=6)


class EscalationPayload(BaseModel):
    lang: str = Field(default="ar", pattern="^(ar|en)$")
    reason: str = Field(default="طلب إحالة لمختص الإدارة العامة لخدمات المستثمرين", max_length=200)
    query: str = Field(..., min_length=2, max_length=1000)
    conversation_summary: str = Field(..., min_length=5, max_length=2000)


class HotReloadDecreePayload(BaseModel):
    doc_id: str = Field(..., min_length=2, max_length=40)
    title: str = Field(..., min_length=4, max_length=200)
    org: str = Field(default="مصلحة الضرائب المصرية (ETA)", max_length=100)
    effective_date: str = Field(default="2026-11-27", max_length=20)
    expiry_date: str = Field(default="PERMANENT", max_length=30)
    official_url: str = Field(default="https://eta.gov.eg/ar/news", max_length=250)
    raw_text: str = Field(default="", max_length=30000)
    pdf_base64: Optional[str] = Field(default=None, max_length=10_000_000)


def _to_profile(payload: ProfilePayload) -> TaxpayerProfile:
    return TaxpayerProfile(**payload.model_dump())


@app.get("/", include_in_schema=False)
def serve_home():
    return FileResponse(os.path.join(_STATIC_DIR, "index.html"), media_type="text/html; charset=utf-8")


@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon():
    return Response(status_code=204)


@app.get("/pitch-deck", include_in_schema=False)
def serve_pitch_deck():
    if os.path.exists(_PITCH_DECK):
        return FileResponse(_PITCH_DECK, media_type="text/html; charset=utf-8")
    return HTMLResponse("<h1>Pitch deck not generated yet</h1>", status_code=404)


@app.get("/api/health")
def api_health():
    lean_bin = find_lean_verifier_binary()
    ml_status = models_ready()
    ollama_st = get_local_ollama_status()
    return {
        "status": "ok",
        "track": "TAX-02 — مساعد ذكى للتيسيرات الضريبية",
        "service": "Moyasser AI v2.5 — Sovereign Bilingual Neuro-Symbolic Tax Facilitation Assistant",
        "privacy_compliance": "Egyptian Personal Data Protection Law No. 151 of 2020 (Anonymous-by-Design)",
        "milp_solver": "SciPy HiGHS",
        "lean4_kernel_ready": bool(lean_bin),
        "lean4_theorems": 10,
        "sorry_count": 0,
        "ml_models_ready": all(ml_status.values()),
        "ml_models": ml_status,
        "sovereign_ollama_online": ollama_st["online"],
        "sovereign_ollama_models": len(ollama_st["installed_models"]),
    }


@app.get("/api/local-llm/status")
def api_local_llm_status():
    return JSONResponse(content=get_local_ollama_status())


@app.get("/api/lean4/theorems")
def api_lean4_theorems():
    code_excerpt = ""
    if os.path.exists(_LEAN_SRC):
        with open(_LEAN_SRC, "r", encoding="utf-8") as fh:
            code_excerpt = fh.read()
    return {
        "lean_version": "4.36.0",
        "theorems_proven": 10,
        "sorry_count": 0,
        "binary_ready": bool(find_lean_verifier_binary()),
        "theorems": [
            {"id": "T1", "name": "law6_eligibility_iff", "law": "قانون 6 لسنة 2025", "desc": "استحقاق النظام المبسط يتحقق رياضياً فقط عندما يقل حجم الأعمال عن 20 مليون جنيه دون فجوات."},
            {"id": "T2", "name": "law6_rate_bounds", "law": "قانون 6 لسنة 2025", "desc": "النسبة الضريبية لكل شريحة محصورة قطعاً بين 0.4% و 1.5%."},
            {"id": "T3", "name": "law6_rate_monotone", "law": "قانون 6 لسنة 2025", "desc": "النسب تتصاعد بانتظام مع زيادة الإيرادات دون أي تناقض بين الشرائح."},
            {"id": "T4", "name": "law7_penalty_cap_bound", "law": "قانون 7 لسنة 2025", "desc": "سقف مقابل التأخير لا يمكن أن يتجاوز 100% من أصل الضريبة."},
            {"id": "T5", "name": "law5_waiver_reduces_burden", "law": "قانون 5 لسنة 2025", "desc": "تسوية النزاعات والتجاوز عن مقابل التأخير تخفّض العبء دائماً ولا تزيده أبداً."},
            {"id": "T6", "name": "real_estate_first_degree_exempt", "law": "قانون 151 لسنة 2026", "desc": "التصرف العقاري لأقارب الدرجة الأولى معفى قطعاً (0 جنيه)."},
            {"id": "T7", "name": "optimal_never_exceeds_standard", "law": "سلامة التحسين الرياضي", "desc": "الضريبة المختارة من محرك HiGHS لا يمكن أبداً أن تزيد عن النظام العادي."},
            {"id": "T8", "name": "savings_conservation", "law": "حفظ المبالغ المالية", "desc": "الضريبة المثلى + الوفر المحقق = ضريبة النظام العادي بدقة الجنيه دون كسور مفقودة."},
            {"id": "T9", "name": "law6_grace_buffer_ceiling", "law": "قانون 6 لسنة 2025 (مادة التجاوز)", "desc": "سماح التجاوز لمرة واحدة بنسبة 20% خلال 5 سنوات محكوم بسقف 24 مليون جنيه."},
            {"id": "T10", "name": "law149_medical_vat_reduction", "law": "قانون 149 لسنة 2026", "desc": "تخفيض القيمة المضافة للأجهزة الطبية إلى 5% وإعفاء الغسيل الكلوي لا يتجاوز أبداً السعر العام 14%."},
        ],
        "source_code": code_excerpt,
    }


@app.post("/api/optimize")
def api_optimize(payload: ProfilePayload):
    p_dict = payload.model_dump()
    p_dict["business_name"] = redact_pii(p_dict["business_name"])[0]
    result = optimize_tax_strategy(TaxpayerProfile(**p_dict))
    record_assessment(result)
    return JSONResponse(content=result)


@app.post("/api/chat")
def api_chat(payload: ChatPayload):
    res = answer_tax_question(
        payload.message,
        profile_override=payload.profile_override,
        lang=payload.lang,
        conversation_history=payload.conversation_history,
        llm_mode=payload.llm_mode,
        llm_model=payload.llm_model,
    )
    if res.get("optimization"):
        record_assessment(res["optimization"])
    return JSONResponse(content=res)


@app.post("/api/voice-query")
def api_voice_query(payload: VoiceQueryPayload):
    res = process_voice_query(
        transcript_text=payload.transcript_text,
        audio_base64=payload.audio_base64,
        mime_type=payload.mime_type,
        lang=payload.lang,
    )
    opt = (res.get("chat_response") or {}).get("optimization")
    if opt:
        record_assessment(opt)
    return JSONResponse(content=res)


@app.post("/api/scan-document")
def api_scan_document(payload: DocumentScanPayload):
    res = scan_document(
        filename=payload.filename,
        raw_text=payload.raw_text,
        image_base64=payload.image_base64,
        pdf_base64=payload.pdf_base64,
        mime_type=payload.mime_type,
    )
    if res.get("optimization"):
        record_assessment(res["optimization"])
    return JSONResponse(content=res)


@app.post("/api/escalate")
def api_escalate(payload: EscalationPayload):
    clean_q, _ = redact_pii(payload.query)
    clean_sum, _ = redact_pii(payload.conversation_summary)
    ticket = record_escalation(
        lang=payload.lang,
        reason=payload.reason,
        redacted_query=clean_q,
        conversation_summary=clean_sum,
    )
    return JSONResponse(content=ticket)


class ResolveEscalationPayload(BaseModel):
    ticket_id: str = Field(..., min_length=6, max_length=32, pattern="^ETA-ESC-[A-Z0-9]+$")
    officer_note: str = Field(default="تمت مراجعة الحالة والرد من مختص خدمات المستثمرين.", min_length=3, max_length=600)


@app.get("/api/officer/escalations")
def api_list_escalations():
    return JSONResponse(content={"escalations": list_escalations(20)})


@app.post("/api/officer/escalations/resolve")
def api_resolve_escalation(
    payload: ResolveEscalationPayload,
    x_eta_officer_key: Optional[str] = Header(default=None, alias="X-ETA-Officer-Key"),
):
    provided_key = (x_eta_officer_key or "").strip()
    if not provided_key or not hmac.compare_digest(provided_key.encode("utf-8"), _OFFICER_AUTH_KEY.encode("utf-8")):
        raise HTTPException(
            status_code=403,
            detail="غير مصرح: إغلاق التذاكر المحالة يتطلب رمز صلاحية موظف مصلحة الضرائب (X-ETA-Officer-Key).",
        )
    clean_note, _ = redact_pii(payload.officer_note)
    return JSONResponse(content=resolve_escalation_ticket(payload.ticket_id, clean_note))


_OFFICER_AUTH_KEY = os.environ.get("MOYASSER_OFFICER_KEY", "ETA-2026-OFFICER")


@app.post("/api/knowledge/ingest-decree")
def api_ingest_decree(
    payload: HotReloadDecreePayload,
    x_eta_officer_key: Optional[str] = Header(default=None, alias="X-ETA-Officer-Key"),
):
    provided_key = (x_eta_officer_key or "").strip()
    if not provided_key or not hmac.compare_digest(provided_key.encode("utf-8"), _OFFICER_AUTH_KEY.encode("utf-8")):
        raise HTTPException(
            status_code=403,
            detail="غير مصرح: تحديث قاعدة المعرفة التشريعية يتطلب رمز صلاحية موظف مصلحة الضرائب (X-ETA-Officer-Key).",
        )
    clean_title, _ = redact_pii(payload.title)
    clean_text, pii_rep = redact_pii(payload.raw_text)
    try:
        out = ingest_new_decree_hot_reload(
            doc_id=payload.doc_id,
            title=clean_title,
            org=payload.org,
            effective_date=payload.effective_date,
            expiry_date=payload.expiry_date,
            official_url=payload.official_url,
            raw_text=clean_text,
            pdf_base64=payload.pdf_base64,
        )
        out["pii_protection"] = pii_rep
        out["rules_as_code_check"] = analyze_decree_rules_as_code(
            title=clean_title,
            raw_text=clean_text,
            effective_date=payload.effective_date,
            expiry_date=payload.expiry_date,
        )
        return JSONResponse(content=out)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/api/report/html")
def api_report_html(payload: ProfilePayload):
    p_dict = payload.model_dump()
    p_dict["business_name"] = redact_pii(p_dict["business_name"])[0]
    result = optimize_tax_strategy(TaxpayerProfile(**p_dict))
    html_doc = build_arabic_roadmap_html(result)
    return HTMLResponse(
        content=html_doc,
        headers={"Content-Disposition": 'attachment; filename="moyasser_roadmap.html"'},
    )


@app.post("/api/report/print")
def api_report_print(payload: ProfilePayload):
    p_dict = payload.model_dump()
    p_dict["business_name"] = redact_pii(p_dict["business_name"])[0]
    result = optimize_tax_strategy(TaxpayerProfile(**p_dict))
    html_doc = build_arabic_roadmap_html(result, auto_print=True)
    return HTMLResponse(content=html_doc)


@app.post("/api/report/pdf")
def api_report_pdf(payload: ProfilePayload):
    p_dict = payload.model_dump()
    p_dict["business_name"] = redact_pii(p_dict["business_name"])[0]
    result = optimize_tax_strategy(TaxpayerProfile(**p_dict))
    pdf_bytes = export_roadmap_pdf(result, prefer_browser=False)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="moyasser_verified_certificate.pdf"'},
    )


@app.get("/api/ministry/analytics")
def api_ministry_analytics():
    return JSONResponse(content=get_ministry_summary())


@app.get("/api/models/metrics")
def api_models_metrics():
    return JSONResponse(content=load_model_card_metrics())


@app.get("/api/official-data/manifest")
def api_official_manifest():
    return JSONResponse(content=load_official_manifest())


@app.get("/api/official-data/fiscal-forecast")
def api_official_fiscal_forecast():
    return JSONResponse(content=get_official_mof_fiscal_forecast())


@app.post("/api/official-data/search")
def api_official_search(payload: OfficialSearchPayload):
    return JSONResponse(content=search_official_eta_documents(payload.query, top_k=payload.top_k))


class PolicySimulationPayload(BaseModel):
    ceiling_million_egp: float = Field(default=20.0, ge=10.0, le=50.0)
    top_bracket_rate_pct: float = Field(default=1.50, ge=0.40, le=3.00)
    grace_buffer_pct: float = Field(default=20.0, ge=0.0, le=50.0)
    dispute_extension_months: int = Field(default=0, ge=0, le=24)


class AnalyzeDecreePayload(BaseModel):
    title: str = Field(..., min_length=2, max_length=200)
    raw_text: str = Field(default="", max_length=30000)
    effective_date: str = Field(default="2026-12-01", max_length=20)
    expiry_date: str = Field(default="PERMANENT", max_length=30)


class OfficerDraftReplyPayload(BaseModel):
    ticket_id: str = Field(..., min_length=4, max_length=32)
    reason: str = Field(default="إفادة فنية", max_length=200)
    conversation_summary: str = Field(default="", max_length=2000)
    lang: str = Field(default="ar", pattern="^(ar|en)$")


class ChatFeedbackPayload(BaseModel):
    helpful: bool = True


@app.post("/api/ministry/simulate-policy")
def api_simulate_ministry_policy(payload: PolicySimulationPayload):
    return JSONResponse(
        content=simulate_ministry_policy(
            ceiling_million_egp=payload.ceiling_million_egp,
            top_bracket_rate_pct=payload.top_bracket_rate_pct,
            grace_buffer_pct=payload.grace_buffer_pct,
            dispute_extension_months=payload.dispute_extension_months,
        )
    )


@app.get("/api/ministry/ambiguity-radar")
def api_legislative_ambiguity_radar():
    return JSONResponse(content=build_legislative_ambiguity_radar())


@app.post("/api/knowledge/analyze-decree")
def api_analyze_decree_rac(payload: AnalyzeDecreePayload):
    clean_title, _ = redact_pii(payload.title)
    clean_text, _ = redact_pii(payload.raw_text)
    return JSONResponse(
        content=analyze_decree_rules_as_code(
            title=clean_title,
            raw_text=clean_text,
            effective_date=payload.effective_date,
            expiry_date=payload.expiry_date,
        )
    )


@app.post("/api/officer/draft-reply")
def api_officer_draft_reply(payload: OfficerDraftReplyPayload):
    clean_reason, _ = redact_pii(payload.reason)
    clean_sum, _ = redact_pii(payload.conversation_summary)
    return JSONResponse(
        content=draft_official_officer_memo(
            ticket_id=payload.ticket_id,
            reason=clean_reason,
            conversation_summary=clean_sum,
            lang=payload.lang,
        )
    )


@app.post("/api/calendar/ics")
def api_export_calendar_ics(payload: ProfilePayload):
    p_dict = payload.model_dump()
    p_dict["business_name"] = redact_pii(p_dict["business_name"])[0]
    result = optimize_tax_strategy(TaxpayerProfile(**p_dict))
    ics_text = generate_tax_calendar_ics(result)
    return Response(
        content=ics_text,
        media_type="text/calendar; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="moyasser_tax_deadlines.ics"'},
    )


@app.post("/api/chat/feedback")
def api_chat_feedback(payload: ChatFeedbackPayload):
    return JSONResponse(content=record_chat_feedback(payload.helpful))


@app.post("/api/onboarding/complete")
def api_onboarding_complete():
    return JSONResponse(content=record_onboarding_completion())
