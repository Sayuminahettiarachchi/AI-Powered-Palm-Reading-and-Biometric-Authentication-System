"""Task 04 & Task 05: Specialized Palmistry LLM Integration (RAG + Multimodal) & Context-Aware Chatbot."""

import json
import re
import time
from google import genai
from google.genai import types as genai_types
from openai import OpenAI

# Smart 60-second circuit breaker when cloud LLM is rate-limited / overloaded / timing out
_LLM_COOLDOWN_UNTIL: float = 0.0
_LLM_COOLDOWN_SECONDS: float = 60.0


def reset_llm_cooldown() -> None:
    """Clears any active cloud-LLM cooldown (called when the user updates API key/provider)."""
    global _LLM_COOLDOWN_UNTIL
    _LLM_COOLDOWN_UNTIL = 0.0

from backend.config import (
    ACADEMIC_DISCLAIMER_EN,
    ACADEMIC_DISCLAIMER_SI,
    app_config,
)
from backend.knowledge_base import retrieve_palmistry_knowledge
from backend.palmistry_rules import answer_offline_palmistry_question

SYSTEM_INSTRUCTION_PALMISTRY_LLM = """You are an Academic Palmistry Analysis & Cultural Interpretation Specialist AI integrated into a university Digital Image Processing & Computer Vision application (NIBM Kandy Innovation Centre - ICA 01).

CRITICAL ACADEMIC & RESPONSIBLE AI RULES:
1. STRICT SEPARATION OF OBSERVATION VS. INTERPRETATION:
   - Always distinguish between [Visually Observed Computer Vision Features] (measured via OpenCV & YOLOv11-Pose `palm_yolo_best.pt`) and [Traditional Palmistry Cultural Interpretations].
2. NEVER INVENT UNSEEN FEATURES:
   - If a palm line (such as the Fate Line or any other crease) has status 'uncertain' (<50% confidence) or 'absent' (not detected), you MUST explicitly state that it is faint, uncertain, or not clearly visible in the photograph. Never fabricate details for unseen lines.
3. GROUNDING IN CURATED RAG KNOWLEDGE BASE:
   - Ground all traditional palmistry interpretations in the provided Curated Knowledge Base chunks ([KB-*]) and the quantitative metrics of BOTH the Left Palm and Right Palm.
4. NON-SCIENTIFIC ENTERTAINMENT FRAMING:
   - Explicitly label all personality, career, financial, relationship, and future-oriented narratives as traditional cultural/folklore symbolism for educational and entertainment purposes—NOT scientific, medical, or factual predictions.
5. BILINGUAL EXCELLENCE:
   - Respond in the requested language ('en' for English, 'si' for Sinhala, or 'bilingual' for English with Sinhala summary).
"""


def _strip_data_uri_prefix(data_uri: str) -> str:
    if "," in data_uri:
        return data_uri.split(",", 1)[1]
    return data_uri


def _build_comparative_cv_summary(left_feat: dict, right_feat: dict, left_val: dict, right_val: dict) -> dict:
    """Builds a structured quantitative comparison table between Left and Right palms."""
    line_comparisons = {}
    for line_key in ("heart", "head", "life", "fate"):
        l_line = left_feat["lines"][line_key]
        r_line = right_feat["lines"][line_key]
        len_diff = round(r_line["normalized_length_pct"] - l_line["normalized_length_pct"], 1)
        conf_avg = round((l_line["confidence_pct"] + r_line["confidence_pct"]) / 2.0, 1)

        if not l_line["detected"] and not r_line["detected"]:
            comp_note_en = f"Absent/Not clearly visible in both palms (Explicit Uncertainty)."
            comp_note_si = "වම් සහ දකුණු අත් දෙකෙහිම පැහැදිලිව දක්නට නොමැත (අවිනිශ්චිතයි)."
        elif l_line["is_uncertain"] or r_line["is_uncertain"]:
            comp_note_en = (
                f"Left: {l_line['status_badge_en']} ({l_line['confidence_pct']}%) vs "
                f"Right: {r_line['status_badge_en']} ({r_line['confidence_pct']}%) — flagged with explicit uncertainty."
            )
            comp_note_si = (
                f"වම් අත්ල: {l_line['confidence_pct']}% | දකුණු අත්ල: {r_line['confidence_pct']}% (අවිනිශ්චිතතාවය සලකුණු කර ඇත)."
            )
        else:
            symmetry = "Highly Symmetric" if abs(len_diff) < 4.5 else ("More Extended on Right Palm" if len_diff > 0 else "More Extended on Left Palm")
            comp_note_en = (
                f"{symmetry} (Left span: {l_line['normalized_length_pct']}%, {l_line['curvature_descriptor_en']}; "
                f"Right span: {r_line['normalized_length_pct']}%, {r_line['curvature_descriptor_en']})."
            )
            comp_note_si = (
                f"වම් අත්ලේ දිග: {l_line['normalized_length_pct']}% ({l_line['curvature_descriptor_si']}) | "
                f"දකුණු අත්ලේ දිග: {r_line['normalized_length_pct']}% ({r_line['curvature_descriptor_si']})."
            )

        line_comparisons[line_key] = {
            "name_en": l_line["name_en"],
            "name_si": l_line["name_si"],
            "left_status": l_line["status_badge_en"],
            "right_status": r_line["status_badge_en"],
            "left_conf_pct": l_line["confidence_pct"],
            "right_conf_pct": r_line["confidence_pct"],
            "left_length_pct": l_line["normalized_length_pct"],
            "right_length_pct": r_line["normalized_length_pct"],
            "left_curvature": l_line["curvature_descriptor_en"],
            "right_curvature": r_line["curvature_descriptor_en"],
            "left_depth": l_line["depth_descriptor_en"],
            "right_depth": r_line["depth_descriptor_en"],
            "is_uncertain": l_line["is_uncertain"] or r_line["is_uncertain"],
            "comparison_note_en": comp_note_en,
            "comparison_note_si": comp_note_si,
            "avg_confidence_pct": conf_avg,
        }

    return {
        "left_hand_type": left_feat["palm_shape"]["hand_type_en"],
        "right_hand_type": right_feat["palm_shape"]["hand_type_en"],
        "left_quality_score": left_val.get("metrics", {}).get("quality_score", 90),
        "right_quality_score": right_val.get("metrics", {}).get("quality_score", 90),
        "line_comparisons": line_comparisons,
        "left_uncertainty": left_feat["uncertainty_summary"],
        "right_uncertainty": right_feat["uncertainty_summary"],
    }


def _call_llm_provider(
    prompt_text: str,
    system_instruction: str,
    images_b64: list[str] | None = None,
    timeout_sec: float = 14.0,
) -> tuple[str, dict]:
    """
    Calls the configured LLM provider (Google Gemini, DeepSeek, or OpenAI) with fast timeouts
    so chat stays responsive even under cloud congestion.
    """
    provider = app_config.provider
    api_key = app_config.get_active_key()

    if not api_key:
        raise ValueError(
            "API_KEY_REQUIRED: No LLM API key is configured. Please click the 'API Key Settings' button "
            "in the top navigation bar (or set GEMINI_API_KEY / OPENAI_API_KEY in .env) and enter your key."
        )

    if provider == "deepseek":
        base_url = app_config.deepseek_base_url or "https://api.deepseek.com"
        client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_sec, max_retries=0)
        resp = client.chat.completions.create(
            model=app_config.deepseek_model or "deepseek-chat",
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt_text},
            ],
            temperature=0.35,
            timeout=timeout_sec,
        )
        text_out = resp.choices[0].message.content or ""
        return text_out, {
            "provider": "DeepSeek",
            "model": app_config.deepseek_model or "deepseek-chat",
            "specialization": "Curated Palmistry Knowledge Base RAG + High-Reasoning Line Interpretation",
        }

    if provider == "openai":
        client = OpenAI(api_key=api_key, timeout=timeout_sec, max_retries=0)
        content_blocks: list[dict] = [{"type": "text", "text": prompt_text}]
        for img_uri in (images_b64 or [])[:2]:
            if img_uri:
                uri = img_uri if img_uri.startswith("data:") else f"data:image/jpeg;base64,{img_uri}"
                content_blocks.append({"type": "image_url", "image_url": {"url": uri}})

        resp = client.chat.completions.create(
            model=app_config.openai_model,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": content_blocks},
            ],
            temperature=0.35,
            timeout=timeout_sec,
        )
        text_out = resp.choices[0].message.content or ""
        return text_out, {
            "provider": "OpenAI",
            "model": app_config.openai_model,
            "specialization": "Curated Palmistry Knowledge Base RAG + Multimodal Structured Prompting",
        }

    # Default: Google Gemini Official SDK with fast single-attempt retry_options
    client = genai.Client(
        api_key=api_key,
        http_options=genai_types.HttpOptions(
            timeout=int(timeout_sec * 1000),
            retry_options=genai_types.HttpRetryOptions(attempts=1),
        ),
    )
    input_parts: list[dict] = [{"type": "text", "text": prompt_text}]
    for img_uri in (images_b64 or [])[:2]:
        if img_uri:
            raw_b64 = _strip_data_uri_prefix(img_uri)
            input_parts.append(
                {
                    "type": "image",
                    "data": raw_b64,
                    "mime_type": "image/jpeg",
                }
            )

    candidate_models = [app_config.gemini_model]
    if app_config.gemini_model != "gemini-3.5-flash-lite":
        candidate_models.append("gemini-3.5-flash-lite")

    last_exc: Exception | None = None
    for mdl in candidate_models:
        try:
            interaction = client.interactions.create(
                model=mdl,
                input=input_parts if len(input_parts) > 1 else prompt_text,
                system_instruction=system_instruction,
                timeout=timeout_sec,
            )
            return (interaction.output_text or ""), {
                "provider": "Google Gemini (Official google-genai Interactions API)",
                "model": mdl,
                "interaction_id": getattr(interaction, "id", None),
                "specialization": "Curated Palmistry Knowledge Base RAG + Multimodal Vision-Grounded Prompting",
            }
        except Exception as exc:
            last_exc = exc
            err_l = str(exc).lower()
            # Fail over to flash-lite on rate-limit, quota, 429, or 503 high-demand errors
            if any(k in err_l for k in ("429", "503", "rate limit", "quota", "too_many_requests", "high demand", "overloaded", "unavailable")):
                continue
            raise

    assert last_exc is not None
    raise last_exc


def generate_palmistry_report(
    left_features: dict,
    right_features: dict,
    left_validation: dict,
    right_validation: dict,
    language: str = "bilingual",
    mystic_reading: dict | None = None,
) -> dict:
    """
    Task 04: Generates a comprehensive, structured dual-palm comparative report
    grounded in extracted CV features and retrieved RAG palmistry knowledge chunks.
    """
    rag_chunks = retrieve_palmistry_knowledge(left_features, right_features, top_k=8)
    comparative_summary = _build_comparative_cv_summary(
        left_features, right_features, left_validation, right_validation
    )

    # Prepare compact JSON of extracted visual features (without huge base64 strings)
    def _clean_feat(feat: dict) -> dict:
        return {
            "hand_side": feat["hand_side"],
            "palm_shape": feat["palm_shape"],
            "uncertainty_summary": feat["uncertainty_summary"],
            "lines": {
                k: {
                    "name": v["name_en"],
                    "status": v["status_badge_en"],
                    "is_uncertain": v["is_uncertain"],
                    "confidence_pct": v["confidence_pct"],
                    "normalized_length_pct": v["normalized_length_pct"],
                    "length_descriptor": v["length_descriptor_en"],
                    "curvature_descriptor": v["curvature_descriptor_en"],
                    "arch_index": v["arch_index"],
                    "depth_descriptor": v["depth_descriptor_en"],
                    "observation_summary": v["observation_summary_en"],
                }
                for k, v in feat["lines"].items()
            },
        }

    structured_cv_input = {
        "left_palm": _clean_feat(left_features),
        "right_palm": _clean_feat(right_features),
        "comparative_metrics": comparative_summary,
    }
    if mystic_reading:
        structured_cv_input["samudrika_cheiro_rule_findings"] = {
            "archetype": mystic_reading.get("archetype", {}).get("title_en"),
            "life_scores": mystic_reading.get("life_scores"),
            "special_signs": [s.get("title_en") for s in mystic_reading.get("special_signs", [])],
            "dual_palm_evolution": mystic_reading.get("dual_palm_evolution"),
            "triggered_rules": mystic_reading.get("triggered_rules"),
        }

    rag_context_str = "\n\n".join(
        f"[{c['id']}] {c['title']}:\nEN: {c['content_en']}\nSI: {c['content_si']}"
        for c in rag_chunks
    )

    lang_instruction = (
        "Write each section in clear, academic English followed by a rich, natural Sinhala (සිංහල) translation/explanation so both English and Sinhala readers get a complete, high-level reading."
        if language in ("bilingual", "si")
        else "Write all sections in clear, well-structured English."
    )

    prompt = f"""Generate a complete, structured Dual-Palm Reading & Computer Vision Analysis Report based strictly on:
1. The Visually Extracted Computer Vision Features from BOTH palms (YOLOv11-Pose `palm_yolo_best.pt` + OpenCV pipeline):
{json.dumps(structured_cv_input, indent=2, ensure_ascii=False)}

2. Retrieved Curated Palmistry Knowledge Base (RAG Context):
{rag_context_str}

LANGUAGE REQUIREMENT:
{lang_instruction}

Return a valid JSON object with the EXACT keys below (no markdown code fences around the JSON if possible, or standard JSON block):
{{
  "executive_summary": "Overview of the dual-palm analysis, palm shape archetype, and overall harmony between Left (innate) and Right (active) palms, citing [KB-*] sources.",
  "major_lines_interpretation": {{
    "heart_line": "Detailed visual observation (confidence %, length, curve, depth on Left vs Right) + Traditional palmistry emotional interpretation.",
    "head_line": "Detailed visual observation (confidence %, length, curve, depth on Left vs Right) + Traditional palmistry intellectual interpretation.",
    "life_line": "Detailed visual observation (confidence %, length, curve, depth on Left vs Right) + Traditional palmistry vitality interpretation (explicitly noting it does not predict lifespan).",
    "fate_line": "Detailed visual observation (explicitly stating if uncertain/faint/absent and citing exact confidence %) + Traditional palmistry career/adaptability interpretation.",
    "palm_shape_and_creases": "Elemental hand classification (Earth/Air/Fire/Water), aspect ratio, and secondary crease network interpretation."
  }},
  "personality_themes": "Traditional palmistry personality themes synthesized from the observed palm shape, Head Line, and Heart Line.",
  "career_and_professional_themes": "Traditional career, problem-solving, and work-style themes grounded in the Head Line and Fate Line observations.",
  "financial_and_prosperity_themes": "Traditional financial stewardship and prosperity themes grounded in line clarity and hand archetype (labeled non-predictive).",
  "relationships_and_emotional_themes": "Interpersonal, empathy, and relationship themes grounded in the Heart Line and Left-to-Right emotional alignment.",
  "future_oriented_narratives": "General future-oriented traditional palmistry narratives, explicitly labeled as symbolic, cultural, and non-scientific.",
  "left_vs_right_comparison_and_uncertainty": "Explicit comparison of visible differences between the Left Palm (innate potential) and Right Palm (active expression) AND explicit statements of uncertainty for any low-confidence (<50%) or absent features."
}}"""

    raw_response, model_meta = _call_llm_provider(
        prompt_text=prompt,
        system_instruction=SYSTEM_INSTRUCTION_PALMISTRY_LLM,
        images_b64=[
            left_features.get("annotated_mystic_b64", ""),
            right_features.get("annotated_mystic_b64", ""),
        ],
    )

    # Parse JSON from LLM output gracefully
    parsed_sections = None
    try:
        cleaned = raw_response.strip()
        json_match = re.search(r"\{[\s\S]*\}", cleaned)
        if json_match:
            parsed_sections = json.loads(json_match.group(0))
    except Exception:
        parsed_sections = None

    if not isinstance(parsed_sections, dict):
        # Fallback structured wrapping if LLM returned free-form markdown
        parsed_sections = {
            "executive_summary": raw_response,
            "major_lines_interpretation": {
                "heart_line": comparative_summary["line_comparisons"]["heart"]["comparison_note_en"],
                "head_line": comparative_summary["line_comparisons"]["head"]["comparison_note_en"],
                "life_line": comparative_summary["line_comparisons"]["life"]["comparison_note_en"],
                "fate_line": comparative_summary["line_comparisons"]["fate"]["comparison_note_en"],
                "palm_shape_and_creases": left_features["palm_shape"]["traditional_traits_en"],
            },
            "personality_themes": "Refer to full LLM analysis in the Executive Summary above.",
            "career_and_professional_themes": "Grounded in Head Line and Fate Line geometry.",
            "financial_and_prosperity_themes": "Grounded in traditional palmistry stewardship themes.",
            "relationships_and_emotional_themes": "Grounded in Heart Line curvature and clarity.",
            "future_oriented_narratives": "Traditional symbolic narrative (Non-scientific cultural practice).",
            "left_vs_right_comparison_and_uncertainty": (
                f"Left Palm: {left_features['uncertainty_summary']['statement_en']} | "
                f"Right Palm: {right_features['uncertainty_summary']['statement_en']}"
            ),
        }

    return {
        "sections": parsed_sections,
        "comparative_summary": comparative_summary,
        "rag_citations": rag_chunks,
        "llm_metadata": {
            **model_meta,
            "input_format": "Structured Dual-Palm JSON Features (YOLOv11-Pose + OpenCV) + Top-8 RAG Knowledge Chunks + Annotated Dual-Palm Images",
            "output_format": "8-Section Structured JSON Report separating CV Observation from Cultural Interpretation",
            "safeguards": [
                "Explicit confidence threshold (<50% marked as Uncertain, 0% marked as Absent)",
                "Strict prohibition against inventing unseen palm creases",
                "Mandatory non-scientific & entertainment disclaimer attached to all outputs",
            ],
        },
        "disclaimer_en": ACADEMIC_DISCLAIMER_EN,
        "disclaimer_si": ACADEMIC_DISCLAIMER_SI,
    }


def chat_with_palmistry_assistant(
    user_message: str,
    session_context: dict,
    chat_history: list[dict] | None = None,
    language: str = "bilingual",
) -> dict:
    """
    Task 05: Context-Aware AI Chatbot grounded in the uploaded palms' extracted CV features,
    the generated comparative report, and the Curated Palmistry RAG Knowledge Base.
    """
    global _LLM_COOLDOWN_UNTIL
    left_feat = session_context.get("left_features")
    right_feat = session_context.get("right_features")
    mystic_reading = session_context.get("mystic_reading")

    q_clean = (user_message or "").strip().lower()
    is_simple_greeting = q_clean in (
        "hi", "hello", "hey", "hii", "ayubowan", "kohomada", "halo", "හෙලෝ", "ආයුබෝවන්", "කොහොමද"
    )

    def _instant_local_response() -> dict:
        offline_reply = answer_offline_palmistry_question(
            user_message=user_message,
            mystic_reading=mystic_reading,
            language=language,
        )
        rule_codes = [r.get("code", "RULE") for r in mystic_reading.get("triggered_rules", [])[:4]]
        return {
            "reply": offline_reply,
            "rag_sources_used": rule_codes,
            "model_metadata": {
                "provider": "Palm Reader Assistant",
                "model": "Instant Palmistry Guide",
            },
            "disclaimer_en": ACADEMIC_DISCLAIMER_EN,
            "disclaimer_si": ACADEMIC_DISCLAIMER_SI,
        }

    # Fast-path (< 0.05s): simple greetings, no API key, or active 60s cloud-congestion cooldown
    if mystic_reading and (
        is_simple_greeting
        or not app_config.has_valid_key()
        or time.time() < _LLM_COOLDOWN_UNTIL
    ):
        return _instant_local_response()

    rag_chunks = retrieve_palmistry_knowledge(
        left_feat, right_feat, user_query=user_message, top_k=2
    )

    # Compact high-signal summary (~70% smaller prompt -> 3x faster LLM response!)
    def _compact_lines(feat: dict | None) -> str:
        if not feat:
            return "N/A"
        parts = []
        for k in ("heart", "head", "life", "fate"):
            v = feat.get("lines", {}).get(k, {})
            if v.get("detected"):
                parts.append(
                    f"{k}:{v.get('normalized_length_pct')}%({v.get('curvature_descriptor_en')},{v.get('depth_descriptor_en')},conf {v.get('confidence_pct')}%)"
                )
            else:
                parts.append(f"{k}:absent")
        ps = feat.get("palm_shape", {})
        return f"Element={ps.get('element')}; " + "; ".join(parts)

    def _compact_mystic(mr: dict | None) -> str:
        if not mr:
            return "N/A"
        arch = mr.get("archetype", {})
        scores = ", ".join(f"{s['label_en']}:{s['score']}%" for s in mr.get("life_scores", []))
        signs = ", ".join(s.get("title_en", "") for s in mr.get("special_signs", [])) or "None"
        love = mr.get("love_and_marriage", {})
        career = mr.get("career_guidance", {})
        fields = ", ".join(f.get("en", "") for f in career.get("suggested_fields", [])[:4])
        evo = mr.get("dual_palm_evolution", {})
        lucky = mr.get("lucky_profile", {})
        colors = ", ".join(c.get("name_en", "") for c in lucky.get("colors", []))
        timeline = " | ".join(f"{p['age_en']}: {p['title_en']}" for p in mr.get("life_timeline", []))
        return (
            f"Archetype: {arch.get('title_en')} ({arch.get('title_si')})\n"
            f"Scores: {scores}\n"
            f"Special Signs: {signs}\n"
            f"Love/Marriage: {love.get('style_en')} ({love.get('mount_en')}); Match: {love.get('compatible_elements_en')}\n"
            f"Career: {fields}; Wealth: {career.get('wealth_en')}\n"
            f"Left vs Right: {evo.get('title_en')} ({evo.get('harmony_pct')}% harmony)\n"
            f"Timeline: {timeline}\n"
            f"Lucky: Numbers {lucky.get('numbers')}, Colors [{colors}], Days {lucky.get('day_en')}"
        )

    history_str = "\n".join(
        f"{'User' if t.get('role') == 'user' else 'Assistant'}: {str(t.get('content', ''))[:260]}"
        for t in (chat_history or [])[-4:]
    )
    rag_str = "\n".join(f"- {c['title']}: {c['content_en'][:260]}" for c in rag_chunks)

    prompt = f"""You are a warm, polished Palm Reading Assistant answering a follow-up question concisely.

SCANNED PALMS:
- Left Palm: {_compact_lines(left_feat)}
- Right Palm: {_compact_lines(right_feat)}

USER'S READING DASHBOARD PREDICTIONS:
{_compact_mystic(mystic_reading)}

TRADITIONAL CONTEXT:
{rag_str}

RECENT CHAT:
{history_str or 'None'}

USER QUESTION: "{user_message}"

RULES:
1. Answer concisely (under 180 words) grounded strictly in the user's scanned palms & Reading Dashboard predictions above.
2. Stay 100% consistent with the percentages, archetype, signs, career fields, marriage style, timeline, and lucky profile shown above.
3. NEVER mention internal technical terms like "YOLO", "YOLOv11", "OpenCV", "RAG", or "[KB-*]".
4. Match the user's language (English, Sinhala, or bilingual if language='{language}' is 'bilingual'/'si').
5. If a line is absent/faint, state that honestly. Keep cultural/entertainment framing subtle."""

    try:
        reply_text, model_meta = _call_llm_provider(
            prompt_text=prompt,
            system_instruction=SYSTEM_INSTRUCTION_PALMISTRY_LLM,
            timeout_sec=8.0,
        )
    except Exception as exc:
        _LLM_COOLDOWN_UNTIL = time.time() + _LLM_COOLDOWN_SECONDS
        print(f"[INFO] External LLM fallback in chatbot (cooldown 60s, {type(exc).__name__}): {str(exc)[:140]}")
        if mystic_reading:
            return _instant_local_response()
        raise

    return {
        "reply": reply_text,
        "rag_sources_used": [c["id"] for c in rag_chunks],
        "model_metadata": model_meta,
        "disclaimer_en": ACADEMIC_DISCLAIMER_EN,
        "disclaimer_si": ACADEMIC_DISCLAIMER_SI,
    }
