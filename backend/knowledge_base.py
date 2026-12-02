"""Task 04: Curated Palmistry Knowledge Base & Hybrid RAG (Retrieval-Augmented Generation) Engine."""

import math
import re
from collections import Counter

PALMISTRY_KNOWLEDGE_CHUNKS: list[dict] = [
    {
        "id": "KB-HEART-01",
        "category": "Heart Line (Emotional & Relationship Tradition)",
        "tags": ["heart", "emotion", "relationship", "love", "affection", "curved", "straight", "deep", "हृद", "හෘද"],
        "title": "Traditional Chiromancy: Heart Line (Mensal Line) Geometry & Emotional Expression",
        "content_en": (
            "In classical and modern palmistry traditions (Cheiro, Benham), the Heart Line (distal transverse crease) "
            "represents emotional temperament, empathy, romantic expression, and interpersonal harmony. "
            "A gracefully curved Heart Line ascending toward the index or middle finger traditionally signifies warm, "
            "expressive, and empathetic emotional engagement. A relatively straight Heart Line indicates a composed, "
            "rational, and thoughtful approach to relationships. A deep, continuous crease reflects emotional steadiness "
            "and loyalty, whereas a delicate or faint crease suggests sensitivity and private emotional processing."
        ),
        "content_si": (
            "සාම්ප්‍රදායික හස්ත රේඛා ශාස්ත්‍රයට අනුව හෘද රේඛාව (Heart Line) මගින් පුද්ගලයෙකුගේ හැඟීම් ප්‍රකාශනය, ආදරය, කරුණාව සහ "
            "සමාජ සබඳතා පිළිබඳ ස්වභාවය විස්තර කෙරේ. දබරැඟිල්ල හෝ මැදැඟිල්ල දෙසට වක්‍රාකාරව (Curved) විහිදෙන හෘද රේඛාවක් මගින් "
            "සංවේදී, කරුණාවන්ත සහ විවෘත හදවතක් ඇති අයෙකු සංකේතවත් කරයි. සෘජුව (Straight) පිහිටි හෘද රේඛාවක් මගින් සබඳතාවලදී "
            "බුද්ධිමත්ව සහ තැන්පත්ව කටයුතු කරන ස්වභාවයක් පෙන්නුම් කරයි."
        ),
    },
    {
        "id": "KB-HEAD-01",
        "category": "Head Line (Intellectual & Analytical Tradition)",
        "tags": ["head", "mind", "intellect", "career", "thinking", "straight", "curved", "creative", "logic", "ශීර්ෂ"],
        "title": "Traditional Chiromancy: Head Line (Proximal Transverse Crease) & Cognitive Style",
        "content_en": (
            "The Head Line traverses the central palm and traditionally symbolizes intellectual style, learning "
            "preferences, problem-solving, and mental concentration. A long, clear Head Line is associated in palmistry "
            "folklore with thorough analytical reflection and broad curiosity. A straighter horizontal trajectory is "
            "linked to pragmatic, structured, and logical decision-making (science, engineering, management), while a "
            "gently sloping or curved trajectory toward the Mount of Luna is linked to imaginative synthesis, creative "
            "storytelling, and intuitive insight."
        ),
        "content_si": (
            "ශීර්ෂ රේඛාව (Head Line) මගින් පුද්ගලයෙකුගේ බුද්ධිමය හැකියාව, සිතීමේ රටාව, අධ්‍යාපනය සහ තීරණ ගැනීමේ ශෛලිය නිරූපණය කරයි. "
            "දිගු සහ පැහැදිලි ශීර්ෂ රේඛාවක් ගැඹුරු කල්පනා ශක්තිය සහ විශ්ලේෂණාත්මක හැකියාව පෙන්නුම් කරයි. සෘජු ශීර්ෂ රේඛාවක් ප්‍රායෝගික සහ "
            "තාර්කික චින්තනයද, වක්‍රාකාරව පහළට නැඹුරු වූ රේඛාවක් නිර්මාණශීලීත්වය සහ කලාත්මක පරිකල්පනයද සංකේතවත් කරයි."
        ),
    },
    {
        "id": "KB-LIFE-01",
        "category": "Life Line (Vitality & Grounded Stability Tradition)",
        "tags": ["life", "vitality", "energy", "resilience", "health", "arc", "venus", "strength", "ජීවන"],
        "title": "Traditional Chiromancy: Life Line (Thenar Crease) & Vitality Narratives",
        "content_en": (
            "Curving around the base of the thumb (Mount of Venus), the Life Line (thenar crease) is traditionally "
            "interpreted as an emblem of enthusiasm, physical vitality, groundedness, and adaptability to life changes. "
            "CRITICAL ACADEMIC RULE: Contrary to popular myth, the length of the Life Line does NOT predict lifespan or "
            "longevity. Instead, a wide, sweeping arc traditionally denotes warmth, outgoing energy, and zest for life, "
            "while a compact arc closer to the thumb denotes cautious conservation of energy and self-reliance."
        ),
        "content_si": (
            "මහපටැඟිල්ල වටා වක්‍රාකාරව විහිදෙන ජීවන රේඛාව (Life Line) මගින් ජීව ශක්තිය, උද්‍යෝගය, ශාරීරික යෝග්‍යතාවය සහ ජීවිතයේ "
            "අභියෝගවලට මුහුණ දීමේ ශක්තිය පෙන්නුම් කරයි. විශේෂ ශාස්ත්‍රීය කරුණක්: ජීවන රේඛාවේ දිග මගින් පුද්ගලයෙකුගේ ආයු කාලය තීරණය "
            "නොවේ. පුළුල් වක්‍රයක් සහිත ගැඹුරු ජීවන රේඛාවක් මගින් ක්‍රියාශීලී සහ උද්‍යෝගිමත් ජීවන රටාවක් සංකේතවත් කෙරේ."
        ),
    },
    {
        "id": "KB-FATE-01",
        "category": "Fate Line (Career, Purpose & Uncertainty Handling)",
        "tags": ["fate", "destiny", "career", "work", "saturn", "absent", "faint", "uncertain", "profession", "දෛව"],
        "title": "Traditional Chiromancy: Fate Line (Vertical Median Crease) & Absence Interpretation",
        "content_en": (
            "The Fate Line (Line of Saturn) ascends vertically up the center of the palm toward the middle finger. "
            "In palmistry tradition, a clearly visible Fate Line symbolizes structured career focus, dedication to "
            "long-term milestones, and strong external responsibilities. Importantly, the Fate Line is anatomically "
            "faint or absent in many palms: traditional palmistry interprets a faint or absent Fate Line NOT as a lack "
            "of success, but as a self-directed, flexible, multi-path life journey where the individual shapes their own "
            "course freely rather than following a rigid single track."
        ),
        "content_si": (
            "අත්ල මැදින් ඉහළට මැදැඟිල්ල දෙසට විහිදෙන දෛව රේඛාව (Fate Line / භාග්‍ය රේඛාව) මගින් වෘත්තීය ගමන්මග, අරමුණු සහ වගකීම් "
            "පිළිබඳව කියැවේ. පැහැදිලි දෛව රේඛාවක් මගින් ස්ථාවර වෘත්තීය ඉලක්ක පෙන්නුම් කරයි. බොහෝ පුද්ගලයන්ගේ අත්ලේ දෛව රේඛාව ඉතා සියුම්ව "
            "හෝ නොපෙනී පැවතිය හැකි අතර, ඉන් අදහස් වන්නේ එක් රාමුවකට කොටු නොවී නිදහස්ව හා නම්‍යශීලීව තමන්ගේම උත්සාහයෙන් ජීවන මග ගොඩනගා ගන්නා බවයි."
        ),
    },
    {
        "id": "KB-DUAL-01",
        "category": "Left vs Right Palm Comparison Tradition",
        "tags": ["left", "right", "comparison", "difference", "both", "innate", "active", "dominant", "වම්", "දකුණු"],
        "title": "Comparative Palmistry: Left Palm (Innate Potential) vs. Right Palm (Active Expression)",
        "content_en": (
            "Classical palmistry attaches central importance to comparing the Left and Right palms together. "
            "Traditionally, the non-dominant/Left palm reflects innate temperament, inherited disposition, inner "
            "emotional world, and baseline potential, whereas the Right palm reflects cultivated character, conscious "
            "choices, professional adaptation, and lived experience. Where lines are deeper or longer on the Right palm "
            "than the Left, tradition suggests deliberate personal growth and disciplined effort; where they closely "
            "mirror each other, it signifies strong alignment between inner nature and outward lifestyle."
        ),
        "content_si": (
            "සාම්ප්‍රදායික හස්ත රේඛා විද්‍යාවේදී වම් අත්ල (Left Palm) සහ දකුණු අත්ල (Right Palm) සංසන්දනය කිරීම ඉතා වැදගත් වේ. "
            "සාම්ප්‍රදායිකව වම් අත්ල මගින් සහජ හැකියාවන්, අභ්‍යන්තර සිතුවිලි සහ ස්වභාවික නැඹුරුව පෙන්නුම් කරන අතර, දකුණු අත්ල මගින් "
            "තම උත්සාහයෙන් ගොඩනගා ගත් ජීවිතය, වර්තමාන ක්‍රියාකාරකම් සහ වෘත්තීය දියුණුව නිරූපණය වේ. අත් දෙකෙහි රේඛා සමාන නම් සහජ "
            "ස්වභාවය සහ වර්තමාන ජීවිතය අතර මනා සමබරතාවයක් පවතින බව කියැවේ."
        ),
    },
    {
        "id": "KB-HAND-ELEMENTS",
        "category": "Elemental Hand Shapes (Earth, Air, Fire, Water)",
        "tags": ["shape", "palm", "earth", "air", "fire", "water", "finger", "mount", "aspect", "හැඩය"],
        "title": "Chirognomy: Elemental Palm Shapes (Earth, Air, Fire, Water) & Crease Networks",
        "content_en": (
            "Chirognomy classifies palms into four symbolic elemental archetypes based on palm aspect ratio and crease "
            "density: (1) Earth Hands (broad square palm, strong clear lines) represent grounded reliability, tangible "
            "craftsmanship, and endurance; (2) Air Hands (rectangular palm, crisp lines) represent analytical rigor, "
            "communication, and intellectual agility; (3) Fire Hands (dynamic palm, radiant energetic creases) represent "
            "initiative, leadership warmth, and bold creativity; (4) Water Hands (oval/graceful palm, fine intricate "
            "creases) represent empathy, aesthetic refinement, and intuitive depth."
        ),
        "content_si": (
            "අත්ලේ හැඩය අනුව ප්‍රධාන වර්ග 4ක් හඳුනා ගැනේ: (1) පෘථිවි අත්ල (Earth Hand) - ප්‍රායෝගික බව, ඉවසීම සහ ස්ථාවරත්වය; "
            "(2) වායු අත්ල (Air Hand) - තර්කානුකූල බුද්ධිය සහ සන්නිවේදන දක්ෂතාවය; (3) අග්නි අත්ල (Fire Hand) - නායකත්වය, උද්‍යෝගය "
            "සහ නිර්මාණශීලීත්වය; (4) ජල අත්ල (Water Hand) - සංවේදී බව, කලාත්මක හැකියාව සහ ගැඹුරු ඉව."
        ),
    },
    {
        "id": "KB-CAREER-FINANCE",
        "category": "Career, Prosperity & Financial Themes in Palmistry",
        "tags": ["career", "finance", "money", "wealth", "prosperity", "job", "success", "business", "ධනය", "වෘත්තීය"],
        "title": "Traditional Interpretations of Career Synergy & Financial Stewardship",
        "content_en": (
            "In traditional palmistry, career and financial themes are synthesized from the interplay between the Head "
            "Line (strategic planning and skill mastery), the Fate Line (organizational structure vs. entrepreneurial "
            "flexibility), and the Life Line (sustained work stamina). A clear, well-defined Head Line paired with steady "
            "primary creases traditionally points toward prosperity built through intellectual competence, steady "
            "planning, and skill specialization. These narratives are symbolic reflections of work style rather than "
            "predictive financial guarantees."
        ),
        "content_si": (
            "හස්ත රේඛා සම්ප්‍රදායට අනුව වෘත්තීය සහ ආර්ථික තේමාවන් තීරණය වන්නේ ශීර්ෂ රේඛාව (බුද්ධිමය සැලසුම්කරණය), දෛව රේඛාව (වෘත්තීය "
            "කැපවීම) සහ ජීවන රේඛාව (උත්සාහය සහ ශක්තිය) යන රේඛාවල සංයෝගයෙනි. පැහැදිලි ශීර්ෂ රේඛාවක් පිහිටීම තම දැනුම, කුසලතා සහ "
            "මනා කළමනාකරණය තුළින් ආර්ථික ස්ථාවරත්වය ගොඩනගා ගැනීමේ සංකේතයක් ලෙස සැලකේ."
        ),
    },
    {
        "id": "KB-ETHICS-DISCLAIMER",
        "category": "Academic Guardrails, Uncertainty & Non-Scientific Framing",
        "tags": ["scientific", "disclaimer", "uncertainty", "future", "predict", "medical", "accuracy"],
        "title": "Academic Guardrails: Separating Computer Vision Observation from Cultural Interpretation",
        "content_en": (
            "Palmar flexion creases form during fetal hand development and are anatomical skin folds. While computer "
            "vision (OpenCV + YOLOv11-Pose) objectively measures crease geometry, contrast, and coordinates, palmistry "
            "interpretations belong strictly to cultural folklore and entertainment. Any line with low detection "
            "confidence (<50%) or absence must be explicitly reported as uncertain or unseen—never fabricated—and all "
            "future-oriented narratives must carry an explicit non-scientific disclaimer."
        ),
        "content_si": (
            "අත්ලේ රේඛා පරිගණක දෘෂ්ටි තාක්ෂණය (OpenCV සහ YOLOv11-Pose) මගින් විද්‍යාත්මකව මැනිය හැකි වුවද, හස්ත රේඛා විග්‍රහයන් යනු "
            "සංස්කෘතික සහ විනෝදාස්වාද ක්‍රමවේදයක් පමණි. අඩු විශ්වාසනීයත්වයක් (<50%) සහිත හෝ නොපෙනෙන රේඛා අවිනිශ්චිත ලෙස පැහැදිලිව "
            "සඳහන් කළ යුතු අතර, කිසිදු නොපෙනෙන ලක්ෂණයක් අනුමානයෙන් නිර්මාණය නොකළ යුතුය."
        ),
    },
]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9\u0D80-\u0DFF]+", text.lower())


def retrieve_palmistry_knowledge(
    left_features: dict | None = None,
    right_features: dict | None = None,
    user_query: str = "",
    top_k: int = 6,
) -> list[dict]:
    """
    Retrieves the most relevant curated palmistry knowledge chunks using a hybrid
    feature-aware + keyword/BM25 similarity scoring mechanism.
    """
    query_terms: list[str] = []
    if user_query:
        query_terms.extend(_tokenize(user_query))

    # Automatically enrich query terms from detected visual features of both palms
    for side_feat in (left_features, right_features):
        if not side_feat:
            continue
        ps = side_feat.get("palm_shape", {})
        if ps.get("element"):
            query_terms.append(ps["element"].lower())
        for line_key, ldata in side_feat.get("lines", {}).items():
            query_terms.append(line_key)
            if ldata.get("is_uncertain") or not ldata.get("detected"):
                query_terms.extend(["uncertain", "absent", "faint"])
            if "curved" in ldata.get("curvature_descriptor_en", "").lower():
                query_terms.append("curved")
            else:
                query_terms.append("straight")

    if not user_query:
        # For full report generation, ensure comprehensive coverage across all 8 chunks
        query_terms.extend(["heart", "head", "life", "fate", "left", "right", "career", "scientific"])

    q_counts = Counter(query_terms)
    scored_chunks = []

    for chunk in PALMISTRY_KNOWLEDGE_CHUNKS:
        doc_tokens = _tokenize(
            f"{chunk['title']} {' '.join(chunk['tags'])} {chunk['content_en']} {chunk['content_si']}"
        )
        doc_counts = Counter(doc_tokens)
        score = 0.0
        for term, q_freq in q_counts.items():
            if term in chunk["tags"]:
                score += 3.5 * q_freq
            if term in doc_counts:
                score += (1.0 + math.log1p(doc_counts[term])) * q_freq

        scored_chunks.append(
            {
                "id": chunk["id"],
                "category": chunk["category"],
                "title": chunk["title"],
                "relevance_score": round(score, 2),
                "content_en": chunk["content_en"],
                "content_si": chunk["content_si"],
            }
        )

    scored_chunks.sort(key=lambda x: x["relevance_score"], reverse=True)
    return scored_chunks[:top_k]
