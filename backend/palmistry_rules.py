"""
Structured Samudrika Shastra + Classical Cheiro Palmistry Rule Engine.
Converts YOLOv11-Pose 10-point line coordinates and OpenCV geometric metrics
from BOTH Left & Right palms into a rich, transparent, bilingual (EN + සිංහල)
Mystic Palmistry Dashboard & Reading — works 100% offline with zero API keys,
and enriches LLM prompts when an API key is configured.
"""

from __future__ import annotations

import math
from typing import Any


# ---------------------------------------------------------------------------
# Helpers: Real Keypoint Geometry Extraction
# ---------------------------------------------------------------------------
def _dist(p1: list[float], p2: list[float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _get_pts(line_dict: dict | None) -> list[list[float]]:
    if not line_dict or not line_dict.get("detected"):
        return []
    pts = line_dict.get("keypoints_norm") or []
    return [p for p in pts if isinstance(p, (list, tuple)) and len(p) >= 2]


def _order_line_from_thumb_side(
    pts: list[list[float]], life_pts: list[list[float]], hand_side: str
) -> list[list[float]]:
    """
    Orders a transverse line (Heart or Head) so index 0 is on the thumb/index side
    and index -1 is on the outer percussion (pinky) edge of the palm.
    Uses the Life line centroid x-coordinate when available; falls back to hand_side.
    """
    if len(pts) < 2:
        return pts
    if life_pts:
        life_mean_x = sum(p[0] for p in life_pts) / len(life_pts)
        d_first = abs(pts[0][0] - life_mean_x)
        d_last = abs(pts[-1][0] - life_mean_x)
        return pts if d_first <= d_last else list(reversed(pts))
    # Fallback: Left palm shown open has thumb on right (x larger) or left depending on mirror;
    # default to left-to-right ordering for right palm, right-to-left for left palm.
    if hand_side == "left":
        return pts if pts[0][0] >= pts[-1][0] else list(reversed(pts))
    return pts if pts[0][0] <= pts[-1][0] else list(reversed(pts))


def _analyze_single_hand_rules(feat: dict) -> dict[str, Any]:
    """Extracts mounts, trajectories, intersections, and special signs from a single palm's YOLO keypoints."""
    lines = feat.get("lines", {})
    hand_side = feat.get("hand_side", "left")

    heart = lines.get("heart", {})
    head = lines.get("head", {})
    life = lines.get("life", {})
    fate = lines.get("fate", {})

    heart_pts = _get_pts(heart)
    head_pts = _get_pts(head)
    life_pts = _get_pts(life)
    fate_pts = _get_pts(fate)

    # 1. Heart Line Mount Target (Jupiter vs Saturn vs Compact)
    heart_mount = "UNKNOWN"
    heart_mount_en = "Not Clearly Visible"
    heart_mount_si = "පැහැදිලිව හඳුනාගත නොහැක"
    if heart_pts:
        h_ord = _order_line_from_thumb_side(heart_pts, life_pts, hand_side)
        # h_ord[0] is the inner end (under index/middle fingers); h_ord[-1] is percussion edge
        inner_y = h_ord[0][1]
        outer_y = h_ord[-1][1]
        upward_lift = outer_y - inner_y  # positive means rising toward index/Jupiter finger
        h_len = float(heart.get("normalized_length_pct", 0.0))
        h_arch = float(heart.get("arch_index", 0.0))

        if h_len >= 26.0 and (upward_lift >= 0.035 or h_arch >= 11.0):
            heart_mount = "JUPITER_MOUNT"
            heart_mount_en = "Rises Toward Mount of Jupiter (Index Finger)"
            heart_mount_si = "ගුරු මණ්ඩලය (දබරැඟිල්ල) දෙසට ඉහළට වක්‍ර වේ"
        elif h_len >= 19.0:
            heart_mount = "SATURN_MOUNT"
            heart_mount_en = "Balanced Toward Mount of Saturn (Middle Finger)"
            heart_mount_si = "ශනි මණ්ඩලය (මැදැඟිල්ල) යටින් සමබරව පිහිටයි"
        else:
            heart_mount = "COMPACT_INNER"
            heart_mount_en = "Compact & Private Emotional Span"
            heart_mount_si = "කෙටි හා අභ්‍යන්තර සංවේදී පිහිටීමකි"

    # 2. Head Line Trajectory (Creative Luna Slope vs Analytical Straight vs Pragmatic)
    head_traj = "UNKNOWN"
    head_traj_en = "Not Clearly Visible"
    head_traj_si = "පැහැදිලිව හඳුනාගත නොහැක"
    if head_pts:
        hd_ord = _order_line_from_thumb_side(head_pts, life_pts, hand_side)
        start_y = hd_ord[0][1]
        end_y = hd_ord[-1][1]
        downward_slope = end_y - start_y  # positive means sloping downward toward Mount of Luna
        hd_len = float(head.get("normalized_length_pct", 0.0))
        hd_arch = float(head.get("arch_index", 0.0))

        if downward_slope >= 0.065 or hd_arch >= 11.5:
            head_traj = "LUNA_CREATIVE"
            head_traj_en = "Curving Toward Mount of Luna (Creative & Intuitive)"
            head_traj_si = "චන්ද්‍ර මණ්ඩලය දෙසට නැඹුරු වේ (නිර්මාණශීලී සහ ගැඹුරු ඉව)"
        elif hd_len >= 24.0:
            head_traj = "MARS_LOGICAL"
            head_traj_en = "Long & Direct Horizontal Span (Analytical & Strategic)"
            head_traj_si = "දිගු හා සෘජු පිහිටීමකි (තාර්කික සහ විශ්ලේෂණාත්මක බුද්ධිය)"
        else:
            head_traj = "PRAGMATIC_FOCUSED"
            head_traj_en = "Focused Pragmatic Span (Decisive & Action-Oriented)"
            head_traj_si = "ප්‍රායෝගික හා කෙලින් තීරණ ගන්නා චින්තන රටාවකි"

    # 3. Head + Life Line Origin Connection (Joined vs Separated)
    origin_type = "UNKNOWN"
    origin_dist = None
    if head_pts and life_pts:
        hd_ord = _order_line_from_thumb_side(head_pts, life_pts, hand_side)
        # Life line starts at top (smallest y) and curves down toward wrist (largest y)
        lf_ord = life_pts if life_pts[0][1] <= life_pts[-1][1] else list(reversed(life_pts))
        # Compare start region (first 3 keypoints) of Head & Life
        min_d = min(_dist(p_h, p_l) for p_h in hd_ord[:3] for p_l in lf_ord[:3])
        origin_dist = round(min_d, 4)
        if min_d <= 0.065:
            origin_type = "JOINED"
        else:
            origin_type = "SEPARATED"

    # 4. Special Sign: Letter "M" Formation (Heart + Head + Life + Fate convergence)
    has_letter_m = False
    if heart_pts and head_pts and life_pts and fate_pts:
        major_strong = sum(
            1 for k in ("heart", "head", "life") if float(lines.get(k, {}).get("confidence_pct", 0.0)) >= 45.0
        )
        fate_conf = float(fate.get("confidence_pct", 0.0))
        if major_strong >= 3 and fate_conf >= 18.0:
            # Check that Fate line vertically bridges near the Head/Heart region
            min_f_hd = min(_dist(pf, ph) for pf in fate_pts for ph in head_pts)
            if min_f_hd <= 0.14:
                has_letter_m = True

    # 5. Special Sign: Money Triangle / Prosperity Convergence (Head + Life + Fate triangle)
    has_money_triangle = False
    if head_pts and life_pts and fate_pts:
        fate_conf = float(fate.get("confidence_pct", 0.0))
        if fate_conf >= 20.0:
            min_f_hd = min(_dist(pf, ph) for pf in fate_pts for ph in head_pts)
            min_f_lf = min(_dist(pf, pl) for pf in fate_pts for pl in life_pts)
            if min_f_hd <= 0.14 and min_f_lf <= 0.22:
                has_money_triangle = True

    # 6. Life Line Arc Sweep (Venus Mount Width)
    life_sweep = "MODERATE"
    if life_pts:
        lf_len = float(life.get("normalized_length_pct", 0.0))
        lf_arch = float(life.get("arch_index", 0.0))
        if lf_len >= 27.0 or lf_arch >= 13.0:
            life_sweep = "WIDE_VENUS"
        elif lf_len < 19.0:
            life_sweep = "COMPACT"

    return {
        "heart_mount": heart_mount,
        "heart_mount_en": heart_mount_en,
        "heart_mount_si": heart_mount_si,
        "head_trajectory": head_traj,
        "head_trajectory_en": head_traj_en,
        "head_trajectory_si": head_traj_si,
        "origin_type": origin_type,
        "origin_dist": origin_dist,
        "has_letter_m": has_letter_m,
        "has_money_triangle": has_money_triangle,
        "life_sweep": life_sweep,
    }


# ---------------------------------------------------------------------------
# Archetype, Career, Marriage, Lucky & Timeline Knowledge Tables
# ---------------------------------------------------------------------------
ARCHETYPE_TABLE = {
    ("Earth", "MARS_LOGICAL"): {
        "icon": "🏛️",
        "title_en": "The Master Architect",
        "title_si": "ස්ථිරසාර නිර්මාතෘ (Master Architect)",
        "tagline_en": "Grounded precision meets long-term strategic mastery.",
        "tagline_si": "ප්‍රායෝගික විනය සහ දිගුකාලීන තාර්කික සැලසුම්කරණය.",
        "summary_en": (
            "Your palm geometry blends an Earth Hand's practical resilience with a clear, structured Head Line. "
            "You build lasting results step by step, value loyalty and tangible achievement, and are trusted by others as a pillar of stability."
        ),
        "summary_si": (
            "පෘථිවි අත්ලක ඇති ශක්තිමත් ප්‍රායෝගික බවත්, තාර්කික ශීර්ෂ රේඛාවක පැහැදිලි බවත් ඔබ තුළ මනාව සංයෝජනය වී ඇත. "
            "ඕනෑම වැඩක් පියවරෙන් පියවර ස්ථිරසාරව ගොඩනඟන, අන් අයගේ විශ්වාසය දිනාගන්නා චරිතයකි."
        ),
        "strengths_en": ["Strategic discipline", "High reliability", "Financial steadiness", "Calm problem-solving"],
        "strengths_si": ["ක්‍රමානුකූල සැලසුම්", "ඉහළ විශ්වාසනීයත්වය", "ආර්ථික ස්ථාවරත්වය", "සන්සුන් ගැටලු විසඳීම"],
        "watchout_en": "Remember to embrace flexibility when unexpected creative opportunities appear.",
        "watchout_si": "අලුත් නිර්මාණශීලී අවස්ථා පැමිණෙන විට ටිකක් නම්‍යශීලී වීම ඔබේ දියුණුව තවත් වේගවත් කරයි.",
    },
    ("Air", "MARS_LOGICAL"): {
        "icon": "🧭",
        "title_en": "The Visionary Strategist",
        "title_si": "දූරදර්ශී බුද්ධිමතා (Visionary Strategist)",
        "tagline_en": "Sharp intellect, clear communication, and forward-thinking insight.",
        "tagline_si": "තියුණු විශ්ලේෂණ බුද්ධිය සහ පැහැදිලි සන්නිවේදන හැකියාව.",
        "summary_en": (
            "An Air Hand combined with a clear analytical Head Line marks a swift, curious, and articulate thinker. "
            "You excel at connecting complex ideas, solving intellectual puzzles, and guiding teams with clarity."
        ),
        "summary_si": (
            "වායු අත්ලක වේගවත් චින්තනය සහ දිගු ශීර්ෂ රේඛාවේ තර්කානුකූල බව ඔබව ඉතා තියුණු බුද්ධිමතෙකු බවට පත් කරයි. "
            "සංකීර්ණ ගැටලු පහසුවෙන් අවබෝධ කර ගැනීමටත්, අලුත් අදහස් ඉදිරිපත් කිරීමටත් ඔබ සමත්ය."
        ),
        "strengths_en": ["Analytical brilliance", "Persuasive communication", "Fast learner", "Objective clarity"],
        "strengths_si": ["තියුණු විශ්ලේෂණ ශක්තිය", "පැහැදිලි සන්නිවේදනය", "වේගවත් ඉගෙනීම", "නිවැරදි තීරණ"],
        "watchout_en": "Avoid over-analyzing emotional moments; balance logic with heartfelt intuition.",
        "watchout_si": "හැඟීම්බර අවස්ථාවලදී ඕනෑවට වඩා සිතීමට වඩා හදවතේ හඬටත් ඉඩ දීම සතුට වැඩි කරයි.",
    },
    ("Fire", "LUNA_CREATIVE"): {
        "icon": "🔥",
        "title_en": "The Charismatic Trailblazer",
        "title_si": "නිර්භීත නිර්මාණකරු (Charismatic Trailblazer)",
        "tagline_en": "Bold creative spark powered by magnetic leadership energy.",
        "tagline_si": "ප්‍රබල නායකත්ව ශක්තිය සහ නිර්මාණශීලී උද්‍යෝගය.",
        "summary_en": (
            "Your Fire Hand energy paired with a Luna-curved Head Line signals a vibrant innovator who inspires people. "
            "You thrive when pioneering fresh ventures, leading creative missions, and turning bold dreams into action."
        ),
        "summary_si": (
            "අග්නි අත්ලක ඇති ජවය සහ චන්ද්‍ර මණ්ඩලය දෙසට නැඹුරු වූ ශීර්ෂ රේඛාව මගින් අන් අයව උද්‍යෝගිමත් කරන නිර්මාණශීලී නායකයෙකු පෙන්නුම් කරයි. "
            "අලුත් ව්‍යාපෘති ආරම්භ කිරීමට සහ අභියෝග ජය ගැනීමට ඔබට විශේෂ හැකියාවක් ඇත."
        ),
        "strengths_en": ["Natural charisma", "Bold creativity", "High initiative", "Inspiring leadership"],
        "strengths_si": ["සහජ ආකර්ෂණය", "නිර්භීත නිර්මාණශීලීත්වය", "මුලපිරීමේ ශක්තිය", "නායකත්ව ගුණාංග"],
        "watchout_en": "Pace your boundless energy so long-term projects finish as strongly as they start.",
        "watchout_si": "ඔබේ ඉහළ උද්‍යෝගය කළමනාකරණය කරගෙන ආරම්භ කළ වැඩ අවසානය දක්වාම රැගෙන යෑම ඉතා වැදගත්.",
    },
    ("Water", "LUNA_CREATIVE"): {
        "icon": "🌊",
        "title_en": "The Empathetic Visionary",
        "title_si": "සංවේදී කලාකරුවා (Empathetic Visionary)",
        "tagline_en": "Deep intuition, artistic soul, and heartfelt human understanding.",
        "tagline_si": "ගැඹුරු ඉව, කලාත්මක පරිකල්පනය සහ කරුණාවන්ත හදවත.",
        "summary_en": (
            "Your Water Hand combined with a gently curving Head Line reflects rich emotional intelligence and creative depth. "
            "People naturally confide in you, and your intuitive sense often guides you toward meaningful paths."
        ),
        "summary_si": (
            "ජල අත්ලක සංවේදී බව සහ චන්ද්‍ර මණ්ඩලය දෙසට වක්‍ර වූ ශීර්ෂ රේඛාව මගින් ගැඹුරු ඉව සහ කලාත්මක රසවින්දනයක් ඇති චරිතයක් පෙන්නුම් කරයි. "
            "අන් අයගේ හැඟීම් තේරුම් ගැනීමටත්, නිර්මාණශීලී කටයුතුවලින් බැබළීමටත් ඔබට සහජ දක්ෂතාවයක් ඇත."
        ),
        "strengths_en": ["Deep empathy", "Strong intuition", "Artistic imagination", "Heartfelt loyalty"],
        "strengths_si": ["ගැඹුරු කරුණාව", "ප්‍රබල ඉව (Intuition)", "කලාත්මක පරිකල්පනය", "විශ්වාසවන්ත බැඳීම්"],
        "watchout_en": "Protect your personal boundaries so absorbing others' stress never drains your energy.",
        "watchout_si": "අන් අයගේ ප්‍රශ්න ඕනෑවට වඩා හිතට ගැනීමෙන් වැළකී ඔබේ මානසික නිදහසත් රැකගන්න.",
    },
}

DEFAULT_ARCHETYPE_BY_ELEMENT = {
    "Earth": {
        "icon": "🌿",
        "title_en": "The Grounded Achiever",
        "title_si": "ස්ථාවර ජයග්‍රාහකයා (Grounded Achiever)",
        "tagline_en": "Steady endurance, practical wisdom, and dependable strength.",
        "tagline_si": "ඉවසීම, ප්‍රායෝගික ඥානය සහ නොසැලෙන ධෛර්යය.",
        "summary_en": (
            "Your Earth Hand geometry highlights dependable craftsmanship, patience, and authentic warmth. "
            "You prefer real progress over empty promises and steadily create security for yourself and loved ones."
        ),
        "summary_si": (
            "පෘථිවි අත්ලක ස්ථාවරත්වය සහ ප්‍රායෝගික ශක්තිය ඔබේ ජීවිතයේ පදනමයි. "
            "ඉවසීමෙන් හා කැපවීමෙන් වැඩ කරමින් තමාටත් පවුලටත් සුරක්ෂිත අනාගතයක් ගොඩනඟන චරිතයකි."
        ),
        "strengths_en": ["Patience & grit", "Practical judgment", "Loyal heart", "Steady growth"],
        "strengths_si": ["ඉවසීම හා ධෛර්යය", "ප්‍රායෝගික නුවණ", "විශ්වාසවන්ත බව", "ස්ථාවර දියුණුව"],
        "watchout_en": "Give yourself permission to explore bold new horizons outside familiar routines.",
        "watchout_si": "සුපුරුදු රටාවෙන් පිටත අලුත් අවස්ථා අත්හදා බැලීමට බිය නොවන්න.",
    },
    "Air": {
        "icon": "🌬️",
        "title_en": "The Creative Communicator",
        "title_si": "නිර්මාණශීලී සන්නිවේදකයා (Creative Communicator)",
        "tagline_en": "Agile mind bridging logic, ideas, and human connection.",
        "tagline_si": "බුද්ධිය, අලුත් අදහස් සහ මිනිස් සබඳතා යා කරන චරිතය.",
        "summary_en": (
            "Your Air Hand reflects mental agility, curiosity, and natural social intelligence. "
            "You shine in environments that reward fresh thinking, learning, and clear expression."
        ),
        "summary_si": (
            "වායු අත්ලක නම්‍යශීලී බුද්ධිය සහ සමාජ සබඳතා හැකියාව ඔබේ ප්‍රධාන ශක්තියයි. "
            "අලුත් දේ ඉගෙනීම, අදහස් හුවමාරුව සහ බුද්ධිමය කටයුතුවලින් ඉහළ දියුණුවක් ලැබේ."
        ),
        "strengths_en": ["Quick intellect", "Adaptability", "Clear expression", "Inventive ideas"],
        "strengths_si": ["වේගවත් බුද්ධිය", "නම්‍යශීලී බව", "පැහැදිලි ප්‍රකාශනය", "නව අදහස්"],
        "watchout_en": "Focus on completing one high-impact goal at a time to multiply your results.",
        "watchout_si": "එකවර වැඩ ගොඩකට වඩා ප්‍රධාන ඉලක්කයකට අවධානය යොමු කිරීමෙන් විශිෂ්ට ප්‍රතිඵල ලැබේ.",
    },
    "Fire": {
        "icon": "⚡",
        "title_en": "The Dynamic Leader",
        "title_si": "ක්‍රියාශීලී නායකයා (Dynamic Leader)",
        "tagline_en": "Courageous ambition, decisive action, and radiant vitality.",
        "tagline_si": "නිර්භීත අභිලාෂය, වේගවත් ක්‍රියාකාරීත්වය සහ ප්‍රබල ජවය.",
        "summary_en": (
            "Your Fire Hand radiates enthusiasm, courage, and executive drive. "
            "You naturally step forward when leadership is needed and bring warmth and momentum to every room."
        ),
        "summary_si": (
            "අග්නි අත්ලක ජවය සහ නිර්භීත නායකත්ව ගුණාංග ඔබ තුළ පැහැදිලිව දිස්වේ. "
            "අභියෝග ඉදිරියේ පසුබට නොවී පෙරමුණ ගැනීමටත්, ඉක්මන් ප්‍රගතියක් ලබා ගැනීමටත් ඔබ දක්ෂය."
        ),
        "strengths_en": ["Decisive leadership", "High vitality", "Courage under pressure", "Optimistic drive"],
        "strengths_si": ["නිර්භීත නායකත්වය", "ඉහළ ජීව ශක්තිය", "පීඩනය යටතේ ධෛර්යය", "ධනාත්මක ජවය"],
        "watchout_en": "Pause briefly before major decisions so patience complements your natural speed.",
        "watchout_si": "විශාල තීරණ ගැනීමට පෙර මඳක් ඉවසීමෙන් සිතා බැලීම ඔබේ ජයග්‍රහණය තහවුරු කරයි.",
    },
    "Water": {
        "icon": "🌙",
        "title_en": "The Intuitive Harmonizer",
        "title_si": "ගැඹුරු ඉව ඇති සමබර චරිතය (Intuitive Harmonizer)",
        "tagline_en": "Quiet depth, emotional grace, and insightful perception.",
        "tagline_si": "නිහඬ ගැඹුර, සංවේදී කරුණාව සහ තියුණු අවබෝධය.",
        "summary_en": (
            "Your Water Hand reflects gentle wisdom, refined taste, and emotional depth. "
            "You sense subtle truths others miss and create harmony in both personal and creative spaces."
        ),
        "summary_si": (
            "ජල අත්ලක ඇති නිහඬ ගැඹුර, කලාත්මක රුචිය සහ අන් අයව තේරුම් ගැනීමේ ශක්තිය ඔබේ සුවිශේෂීත්වයයි. "
            "සබඳතා සහ පවුල් ජීවිතය තුළ සාමය සහ සමබරතාවය ගොඩනඟන චරිතයකි."
        ),
        "strengths_en": ["Intuitive insight", "Emotional intelligence", "Graceful diplomacy", "Deep devotion"],
        "strengths_si": ["තියුණු ඉව", "හැඟීම් අවබෝධය", "මෘදු සංවාද හැකියාව", "ගැඹුරු කැපවීම"],
        "watchout_en": "Trust your voice and express your own needs openly in work and love.",
        "watchout_si": "ඔබේ අදහස් සහ අවශ්‍යතා විවෘතව ප්‍රකාශ කිරීමෙන් තවත් විශාල සාර්ථකත්වයක් ලැබේ.",
    },
}

LUCKY_PROFILE_BY_ELEMENT = {
    "Earth": {
        "element_en": "Earth (පෘථිවි ධාතුව)",
        "planet_en": "Saturn & Venus Resonance (ශනි / සිකුරු සංකේතය)",
        "numbers": [4, 6, 8],
        "colors": [
            {"name_en": "Emerald Green", "name_si": "මරකත කොළ", "hex": "#10b981"},
            {"name_en": "Warm Gold", "name_si": "රන්වන් කහ", "hex": "#f59e0b"},
            {"name_en": "Deep Amber", "name_si": "තද දුඹුරු/ඇම්බර්", "hex": "#d97706"},
        ],
        "day_en": "Friday & Saturday (සිකුරාදා / සෙනසුරාදා)",
        "compatible_elements_en": "Water & Earth Hands (ජල සහ පෘථිවි අත්ල)",
    },
    "Air": {
        "element_en": "Air (වායු ධාතුව)",
        "planet_en": "Mercury & Jupiter Resonance (බුධ / ගුරු සංකේතය)",
        "numbers": [3, 5, 9],
        "colors": [
            {"name_en": "Electric Cyan", "name_si": "නිල්වන් සයන්", "hex": "#22d3ee"},
            {"name_en": "Royal Violet", "name_si": "දම් පැහැය", "hex": "#a855f7"},
            {"name_en": "Silver Mist", "name_si": "රිදී පැහැය", "hex": "#cbd5e1"},
        ],
        "day_en": "Wednesday & Thursday (බදාදා / බ්‍රහස්පතින්දා)",
        "compatible_elements_en": "Fire & Air Hands (අග්නි සහ වායු අත්ල)",
    },
    "Fire": {
        "element_en": "Fire (අග්නි ධාතුව)",
        "planet_en": "Sun & Mars Resonance (රවි / කුජ සංකේතය)",
        "numbers": [1, 3, 9],
        "colors": [
            {"name_en": "Solar Gold", "name_si": "සූර්ය රන්වන්", "hex": "#f59e0b"},
            {"name_en": "Coral Crimson", "name_si": "රතු/කොරල්", "hex": "#fb7185"},
            {"name_en": "Imperial Purple", "name_si": "රාජකීය දම්", "hex": "#8b5cf6"},
        ],
        "day_en": "Sunday & Tuesday (ඉරිදා / අඟහරුවාදා)",
        "compatible_elements_en": "Air & Fire Hands (වායු සහ අග්නි අත්ල)",
    },
    "Water": {
        "element_en": "Water (ජල ධාතුව)",
        "planet_en": "Moon & Venus Resonance (චන්ද්‍ර / සිකුරු සංකේතය)",
        "numbers": [2, 6, 7],
        "colors": [
            {"name_en": "Ocean Teal", "name_si": "මුහුදු නිල්", "hex": "#06b6d4"},
            {"name_en": "Pearl White", "name_si": "මුතු සුදු", "hex": "#e2e8f0"},
            {"name_en": "Mystic Indigo", "name_si": "ඉන්ඩිගෝ නිල්", "hex": "#6366f1"},
        ],
        "day_en": "Monday & Friday (සඳුදා / සිකුරාදා)",
        "compatible_elements_en": "Earth & Water Hands (පෘථිවි සහ ජල අත්ල)",
    },
}

CAREER_SUGGESTIONS = {
    "MARS_LOGICAL": [
        {"en": "Software Engineering & AI / Data Science", "si": "මෘදුකාංග ඉංජිනේරු / AI සහ දත්ත විද්‍යාව"},
        {"en": "Finance, Analytics & Strategic Management", "si": "මූල්‍ය විශ්ලේෂණය සහ උපායමාර්ගික කළමනාකරණය"},
        {"en": "Engineering, Architecture & Systems Design", "si": "ඉංජිනේරු, ගෘහ නිර්මාණ සහ පද්ධති සැලසුම්"},
        {"en": "Law, Consulting & Research Leadership", "si": "නීතිය, උපදේශන සේවා සහ පර්යේෂණ"},
    ],
    "LUNA_CREATIVE": [
        {"en": "UI/UX Design, Digital Media & Creative Direction", "si": "නිර්මාණකරණය (UI/UX), මාධ්‍ය සහ කලාව"},
        {"en": "Entrepreneurship, Branding & Storytelling", "si": "ව්‍යවසායකත්වය, සන්නාමකරණය සහ අලෙවිකරණය"},
        {"en": "Psychology, Counseling & Human Relations", "si": "මනෝවිද්‍යාව, උපදේශනය සහ මානව සම්පත්"},
        {"en": "Architecture, Film, Music & Content Innovation", "si": "කලා නිර්මාණ, සංගීතය සහ නව්‍ය අන්තර්ගත"},
    ],
    "PRAGMATIC_FOCUSED": [
        {"en": "Business Operations & Entrepreneurship", "si": "ව්‍යාපාර මෙහෙයුම් සහ ව්‍යවසායකත්වය"},
        {"en": "Project Leadership & Product Management", "si": "ව්‍යාපෘති කළමනාකරණය සහ නායකත්වය"},
        {"en": "Healthcare, Applied Sciences & Technical Trades", "si": "සෞඛ්‍ය සේවා සහ ප්‍රායෝගික තාක්ෂණික ක්ෂේත්‍ර"},
        {"en": "Sales, Real Estate & Negotiation", "si": "විකුණුම්, දේපළ වෙළඳාම සහ සාකච්ඡා කළමනාකරණය"},
    ],
}


# ---------------------------------------------------------------------------
# Main Public Builder: Dual-Palm Mystic Reading Engine
# ---------------------------------------------------------------------------
def build_mystic_reading(
    left_features: dict,
    right_features: dict,
    left_validation: dict | None = None,
    right_validation: dict | None = None,
    language: str = "bilingual",
) -> dict[str, Any]:
    """
    Produces a complete, deterministic, explainable Mystic Palmistry Dashboard & Reading
    directly from YOLOv11-Pose 10-point keypoints and OpenCV geometry of BOTH palms.
    """
    l_rules = _analyze_single_hand_rules(left_features)
    r_rules = _analyze_single_hand_rules(right_features)

    # Prefer Right (active) palm for current expression, falling back to Left if unavailable
    primary_rules = r_rules if r_rules["head_trajectory"] != "UNKNOWN" else l_rules
    primary_feat = right_features if right_features.get("lines") else left_features
    element = primary_feat.get("palm_shape", {}).get("element", "Air")

    l_lines = left_features.get("lines", {})
    r_lines = right_features.get("lines", {})

    def _avg_metric(line_key: str, field: str, default: float = 0.0) -> float:
        vals = []
        for d in (l_lines.get(line_key, {}), r_lines.get(line_key, {})):
            if d.get("detected"):
                vals.append(float(d.get(field, default)))
        return sum(vals) / len(vals) if vals else default

    def _clamp(val: float, lo: int = 58, hi: int = 97) -> int:
        return int(max(lo, min(hi, round(val))))

    # --- 1. Compute 5 Life-Domain Scores (0–100%) grounded strictly in YOLO + OpenCV measurements ---
    heart_len = _avg_metric("heart", "normalized_length_pct", 22.0)
    heart_arch = _avg_metric("heart", "arch_index", 10.0)
    heart_depth = _avg_metric("heart", "crease_depth_score", 95.0)
    heart_conf = _avg_metric("heart", "confidence_pct", 60.0)

    head_len = _avg_metric("head", "normalized_length_pct", 24.0)
    head_arch = _avg_metric("head", "arch_index", 9.0)
    head_depth = _avg_metric("head", "crease_depth_score", 95.0)
    head_conf = _avg_metric("head", "confidence_pct", 60.0)

    life_len = _avg_metric("life", "normalized_length_pct", 24.0)
    life_arch = _avg_metric("life", "arch_index", 12.0)
    life_depth = _avg_metric("life", "crease_depth_score", 100.0)
    life_conf = _avg_metric("life", "confidence_pct", 60.0)

    fate_len = _avg_metric("fate", "normalized_length_pct", 0.0)
    fate_conf = _avg_metric("fate", "confidence_pct", 0.0)
    fate_present = fate_conf >= 18.0

    # Left vs Right delta (Right - Left mean span of Heart/Head/Life)
    l_spans = [float(l_lines.get(k, {}).get("normalized_length_pct", 0.0)) for k in ("heart", "head", "life") if l_lines.get(k, {}).get("detected")]
    r_spans = [float(r_lines.get(k, {}).get("normalized_length_pct", 0.0)) for k in ("heart", "head", "life") if r_lines.get(k, {}).get("detected")]
    l_mean_span = sum(l_spans) / len(l_spans) if l_spans else 24.0
    r_mean_span = sum(r_spans) / len(r_spans) if r_spans else 24.0
    lr_delta = round(r_mean_span - l_mean_span, 1)
    harmony_pct = _clamp(96.0 - abs(lr_delta) * 2.8, 65, 98)

    has_m = l_rules["has_letter_m"] or r_rules["has_letter_m"]
    has_tri = l_rules["has_money_triangle"] or r_rules["has_money_triangle"]
    origin_type = primary_rules["origin_type"] if primary_rules["origin_type"] != "UNKNOWN" else l_rules["origin_type"]
    heart_mount = primary_rules["heart_mount"] if primary_rules["heart_mount"] != "UNKNOWN" else l_rules["heart_mount"]
    head_traj = primary_rules["head_trajectory"] if primary_rules["head_trajectory"] != "UNKNOWN" else l_rules["head_trajectory"]

    love_score = _clamp(
        60.0 + min(heart_len, 36.0) * 0.65 + min(heart_arch, 18.0) * 0.45 + min(heart_depth, 160.0) * 0.04 + (4 if heart_mount == "JUPITER_MOUNT" else 0)
    )
    intellect_score = _clamp(
        61.0 + min(head_len, 38.0) * 0.68 + min(head_depth, 160.0) * 0.05 + (3 if head_conf >= 65 else 0)
    )
    career_score = _clamp(
        60.0 + min(head_len, 35.0) * 0.45 + (11.0 if fate_present else 4.0) + min(fate_len, 28.0) * 0.35 + (4.0 if lr_delta > 2.0 else 0.0)
    )
    wealth_score = _clamp(
        59.0 + min(head_len, 35.0) * 0.40 + (9.0 if has_tri else 2.0) + (6.0 if has_m else 0.0) + min(life_depth, 160.0) * 0.05 + (3.0 if fate_present else 0.0)
    )
    vitality_score = _clamp(
        62.0 + min(life_len, 38.0) * 0.60 + min(life_arch, 20.0) * 0.40 + min(life_depth, 160.0) * 0.04
    )

    life_scores = [
        {"key": "love", "icon": "❤️", "label_en": "Love & Marriage", "label_si": "ආදරය සහ විවාහය", "score": love_score, "color": "#ff827d"},
        {"key": "career", "icon": "💼", "label_en": "Career & Destiny", "label_si": "වෘත්තීය දියුණුව", "score": career_score, "color": "#c382ff"},
        {"key": "wealth", "icon": "💰", "label_en": "Wealth & Fortune", "label_si": "ධන සම්පත්තිය", "score": wealth_score, "color": "#f59e0b"},
        {"key": "intellect", "icon": "🧠", "label_en": "Intellect & Focus", "label_si": "බුද්ධිය හා නිර්මාණශීලීත්වය", "score": intellect_score, "color": "#2dd2fa"},
        {"key": "vitality", "icon": "🌿", "label_en": "Vitality & Energy", "label_si": "ජීව ශක්තිය", "score": vitality_score, "color": "#28f582"},
    ]

    # --- 2. Special Palm Markings & Triggered Rules Trace ---
    special_signs: list[dict[str, str]] = []
    triggered_rules: list[dict[str, str]] = []

    if has_m:
        special_signs.append({
            "id": "SIGN_LETTER_M",
            "badge": "✨ Rare 'M' Palm Formation",
            "title_en": "Letter 'M' Convergence Detected",
            "title_si": "විශේෂ 'M' රේඛා සංයෝගය",
            "desc_en": "Heart, Head, Life, and Fate lines converge cleanly — traditionally linked to strong intuition, self-discipline, and earned leadership.",
            "desc_si": "හෘද, ශීර්ෂ, ජීවන සහ දෛව රේඛා 4ම සම්බන්ධ වී ඇත — සාම්ප්‍රදායිකව ප්‍රබල ඉව, ආත්ම විශ්වාසය සහ උත්සාහයෙන් ඉහළ ජයග්‍රහණ සංකේතවත් කරයි.",
        })
        triggered_rules.append({"code": "SIGN_LETTER_M", "basis": f"4-line convergence (Fate conf {fate_conf:.1f}%)"})

    if has_tri:
        special_signs.append({
            "id": "SIGN_MONEY_TRIANGLE",
            "badge": "💰 Prosperity Triangle",
            "title_en": "Money Triangle Convergence",
            "title_si": "ධන ත්‍රිකෝණ සංයෝගය (Money Triangle)",
            "desc_en": "Head, Life, and Fate lines form a central triangular convergence — a classic Samudrika symbol of disciplined financial growth and wealth retention.",
            "desc_si": "ශීර්ෂ, ජීවන සහ දෛව රේඛා අත්ල මැද ත්‍රිකෝණාකාරව යා වීම සාමුද්‍රිකා ශාස්ත්‍රයේ මනා ධන කළමනාකරණය සහ ආර්ථික ස්ථාවරත්වය සංකේතවත් කරයි.",
        })
        triggered_rules.append({"code": "SIGN_MONEY_TRIANGLE", "basis": "Head-Life-Fate central intersection"})

    if origin_type == "JOINED":
        special_signs.append({
            "id": "ORIGIN_JOINED",
            "badge": "🤝 Thoughtful Planner",
            "title_en": "Joined Head & Life Origin",
            "title_si": "ශීර්ෂ හා ජීවන රේඛා එක්ව ආරම්භ වීම",
            "desc_en": "Your Head and Life lines begin together — traditionally symbolizing strong family bonds, careful judgment, and respect for wisdom.",
            "desc_si": "ශීර්ෂ සහ ජීවන රේඛා එකට බැඳී ආරම්භ වීම පවුලට ඇති දැඩි ලැදියාව, සිතා බලා තීරණ ගැනීම සහ විනයගරුක බව පෙන්නුම් කරයි.",
        })
        triggered_rules.append({"code": "ORIGIN_HEAD_LIFE_JOINED", "basis": f"Origin gap {primary_rules['origin_dist']}"})
    elif origin_type == "SEPARATED":
        special_signs.append({
            "id": "ORIGIN_SEPARATED",
            "badge": "🦅 Independent Spirit",
            "title_en": "Independent Head & Life Start",
            "title_si": "ශීර්ෂ හා ජීවන රේඛා වෙන්ව ආරම්භ වීම",
            "desc_en": "A visible gap between your Head and Life start points traditionally signifies bold independence, self-reliance, and entrepreneurial courage.",
            "desc_si": "ශීර්ෂ සහ ජීවන රේඛා වෙන්වී ආරම්භ වීම නිදහස් චින්තනය, නිර්භීතකම සහ තමන්ගේම මගක් ගොඩනගා ගැනීමේ ශක්තිය සංකේතවත් කරයි.",
        })
        triggered_rules.append({"code": "ORIGIN_HEAD_LIFE_SEPARATED", "basis": f"Origin gap {primary_rules['origin_dist']}"})

    if head_traj == "LUNA_CREATIVE":
        special_signs.append({
            "id": "HEAD_LUNA_SLOPE",
            "badge": "🌙 Mount of Luna Slope",
            "title_en": "Creative Luna Head Line",
            "title_si": "චන්ද්‍ර මණ්ඩල නැඹුරුව (නිර්මාණශීලී මනස)",
            "desc_en": "Your Head Line slopes toward the Mount of Luna, symbolizing vivid imagination, artistic instinct, and innovative storytelling.",
            "desc_si": "ශීර්ෂ රේඛාව චන්ද්‍ර මණ්ඩලය දෙසට නැඹුරු වීම කලාත්මක පරිකල්පනය, නව්‍ය අදහස් සහ ගැඹුරු ඉව පෙන්නුම් කරයි.",
        })
        triggered_rules.append({"code": "HEAD_LUNA_CREATIVE", "basis": f"Head arch {head_arch:.1f}, span {head_len:.1f}%"})
    elif head_traj == "MARS_LOGICAL":
        triggered_rules.append({"code": "HEAD_MARS_LOGICAL", "basis": f"Straight Head span {head_len:.1f}%"})

    if heart_mount == "JUPITER_MOUNT":
        special_signs.append({
            "id": "HEART_JUPITER",
            "badge": "💖 Jupiter Heart Arch",
            "title_en": "Ascending Jupiter Heart Line",
            "title_si": "ගුරු මණ්ඩල හෘද රේඛාව",
            "desc_en": "Your Heart Line curves warmly toward the Mount of Jupiter — the classical emblem of devoted, generous, and heartfelt affection.",
            "desc_si": "හෘද රේඛාව ගුරු මණ්ඩලය දෙසට වක්‍ර වීම අවංක ආදරය, පරමාදර්ශී සබඳතා සහ කරුණාවන්ත හදවතක් සංකේතවත් කරයි.",
        })
        triggered_rules.append({"code": "HEART_JUPITER_CURVED", "basis": f"Heart span {heart_len:.1f}%, arch {heart_arch:.1f}"})
    elif heart_mount == "SATURN_MOUNT":
        triggered_rules.append({"code": "HEART_SATURN_BALANCED", "basis": f"Heart span {heart_len:.1f}%"})

    if lr_delta >= 3.0:
        evolution_key = "SELF_MADE_GROWTH"
        evolution_title_en = "Self-Made Evolution (Right > Left)"
        evolution_title_si = "ස්වයං උත්සාහයෙන් ගොඩනැඟුණු දියුණුව (දකුණු > වම්)"
        evolution_desc_en = (
            f"Your active Right Palm shows stronger line extension (+{lr_delta}% average span vs. Left Palm). "
            "In Samudrika tradition, this reflects deliberate personal growth — you actively elevate your life beyond your starting baseline."
        )
        evolution_desc_si = (
            f"ඔබේ වම් අත්ලට වඩා දකුණු අත්ලේ ප්‍රධාන රේඛා (+{lr_delta}%) වඩාත් පැහැදිලිව විහිදී ඇත. "
            "සාමුද්‍රිකා ශාස්ත්‍රයට අනුව මෙයින් පෙන්නුම් කරන්නේ උපතින් ලැබුණු මට්ටමටත් වඩා තමන්ගේම උත්සාහයෙන් හා විනයෙන් ජීවිතය ඉහළට ඔසවා ගත් ගමනකි."
        )
        special_signs.append({
            "id": "DUAL_SELF_MADE",
            "badge": "🚀 Self-Made Growth",
            "title_en": evolution_title_en,
            "title_si": evolution_title_si,
            "desc_en": evolution_desc_en,
            "desc_si": evolution_desc_si,
        })
    elif lr_delta <= -3.0:
        evolution_key = "UNTAPPED_POTENTIAL"
        evolution_title_en = "Deep Innate Potential (Left > Right)"
        evolution_title_si = "සැඟවුණු සහජ හැකියා සම්භාරය (වම් > දකුණු)"
        evolution_desc_en = (
            f"Your Left Palm carries broader innate line geometry ({abs(lr_delta)}% more extended than Right). "
            "Traditional palmistry views this as rich untapped talent waiting to be expressed through confident action."
        )
        evolution_desc_si = (
            f"ඔබේ වම් අත්ලේ රේඛා දකුණු අත්ලට වඩා ({abs(lr_delta)}%) විහිදී පවතී. "
            "මෙයින් සංකේතවත් වන්නේ ඔබ තුළ තවමත් සම්පූර්ණයෙන් එළියට නොගත් විශාල සහජ හැකියාවන් සහ නිර්මාණ ශක්තියක් පවතින බවයි."
        )
    else:
        evolution_key = "INNER_OUTER_HARMONY"
        evolution_title_en = "High Dual-Palm Harmony (Balanced)"
        evolution_title_si = "ඉහළ ද්වි-අත්ල සමබරතාවය (වම් ≈ දකුණු)"
        evolution_desc_en = (
            f"Your Left and Right palms mirror each other closely ({harmony_pct}% alignment). "
            "In classical palmistry, this indicates authenticity: your outward lifestyle stays true to your inner nature."
        )
        evolution_desc_si = (
            f"ඔබේ වම් සහ දකුණු අත්ලේ රේඛා ({harmony_pct}% සමබරතාවයකින්) ඉතා සමීපව ගැලපේ. "
            "මෙයින් පෙන්නුම් කරන්නේ ඔබේ අභ්‍යන්තර ස්වභාවය සහ බාහිර ජීවන රටාව අතර මනා අවංක සමබරතාවයක් පවතින බවයි."
        )
    triggered_rules.append({"code": f"DUAL_{evolution_key}", "basis": f"Right-Left span delta {lr_delta:+.1f}%"})

    # --- 3. Personality Archetype ---
    archetype = ARCHETYPE_TABLE.get((element, head_traj)) or DEFAULT_ARCHETYPE_BY_ELEMENT.get(
        element, DEFAULT_ARCHETYPE_BY_ELEMENT["Air"]
    )
    triggered_rules.append({"code": f"ELEMENT_{element.upper()}", "basis": primary_feat.get("palm_shape", {}).get("hand_type_en", element)})

    # --- 4. Career Field Suggestions ---
    career_list = list(CAREER_SUGGESTIONS.get(head_traj, CAREER_SUGGESTIONS["PRAGMATIC_FOCUSED"]))
    if fate_present:
        career_headline_en = (
            f"Clear Fate Line ({fate_conf:.0f}% confidence) + {primary_rules['head_trajectory_en']} points toward structured career advancement and respected authority."
        )
        career_headline_si = (
            f"පැහැදිලි දෛව රේඛාව ({fate_conf:.0f}%) සහ ඔබේ ශීර්ෂ රේඛාවේ පිහිටීම අනුව ක්‍රමානුකූල වෘත්තීය ඉහළ යෑමක් සහ වගකිවයුතු නායකත්ව තනතුරු සඳහා සුදුසුකම් පෙනේ."
        )
    else:
        career_headline_en = (
            "Your Fate Line is faint or absent in this scan — in traditional palmistry, this symbolizes a self-directed, adaptable career where you create your own opportunities rather than staying boxed into one rigid path."
        )
        career_headline_si = (
            "මෙම ස්කෑන් එකේ දෛව රේඛාව සියුම් හෝ නොපෙනී පවතී — සාම්ප්‍රදායික හස්ත රේඛා ශාස්ත්‍රයට අනුව මෙය අවාසනාවක් නොව, එක් රාමුවකට කොටු නොවී නිදහස්ව, නම්‍යශීලීව හෝ ස්වයං ව්‍යාපාරිකව තමන්ගේම වෘත්තීය මග ගොඩනඟා ගැනීමේ ලකුණකි."
        )

    # --- 5. Love & Marriage Harmony ---
    if heart_mount == "JUPITER_MOUNT":
        marriage_style_en = "Warm, Devoted & Romantic Partnership"
        marriage_style_si = "උණුසුම්, අවංක සහ ප්‍රේමණීය විවාහ/ආදර බැඳීමක්"
        marriage_desc_en = (
            f"With your Heart Line sweeping toward the Mount of Jupiter (span {heart_len:.1f}%, arch {heart_arch:.1f}), "
            "classical palmistry associates you with deep emotional generosity, loyalty, and seeking a partner who values mutual respect and heartfelt warmth."
        )
        marriage_desc_si = (
            f"ඔබේ හෘද රේඛාව ගුරු මණ්ඩලය දෙසට වක්‍රව විහිදෙන නිසා (දිග {heart_len:.1f}%), ආදරයේදී හා විවාහ ජීවිතයේදී ඉතා අවංක, කරුණාවන්ත සහ පවුලට කැපවූ සබඳතාවයක් පෙන්නුම් කරයි. "
            "අන්‍යොන්‍ය ගෞරවය සහ අවබෝධය ඇති සහකරුවෙකු සමඟ දීර්ඝකාලීන සතුටක් හිමිවේ."
        )
    elif heart_mount == "SATURN_MOUNT":
        marriage_style_en = "Steady, Loyal & Mindful Commitment"
        marriage_style_si = "තැන්පත්, බුද්ධිමත් සහ ස්ථාවර විවාහ ජීවිතයක්"
        marriage_desc_en = (
            f"Your balanced Heart Line (span {heart_len:.1f}%) reflects thoughtful devotion. "
            "Rather than rushing impulsively, you express love through consistent actions, reliability, and building a secure home together."
        )
        marriage_desc_si = (
            f"සමබර හෘද රේඛාවක් (දිග {heart_len:.1f}%) පිහිටීම නිසා ඔබ ආදරයේදී කලබල නොවී බුද්ධිමත්ව තීරණ ගනී. "
            "වචනවලට වඩා ක්‍රියාවෙන් ආදරය පෙන්වන, ස්ථාවර සහ විශ්වාසවන්ත විවාහ ජීවිතයකට හිමිකම් කියයි."
        )
    else:
        marriage_style_en = "Selective, Deep & Private Affection"
        marriage_style_si = "තෝරාගත් ගැඹුරු හා විශ්වාසවන්ත බැඳීමක්"
        marriage_desc_en = (
            "Your compact Heart Line indicates selective trust — once you choose the right partner, your loyalty runs deep and steady."
        )
        marriage_desc_si = (
            "සියුම් හා කෙටි හෘද රේඛාව මගින් පෙන්නුම් කරන්නේ ඔබ හැඟීම් පහසුවෙන් පිටතට නොපෙන්වන නමුත්, නිවැරදි සහකරුවා හමු වූ පසු ඉතා ගැඹුරු විශ්වාසයකින් බැඳෙන බවයි."
        )

    # --- 6. 3-Phase Life-Stage Timeline (Derived from Early/Mid/Mature Keypoint Segments) ---
    timeline = [
        {
            "phase": "01",
            "age_en": "Early Journey (Ages 18–30)",
            "age_si": "තරුණ අවධිය (වයස 18–30)",
            "icon": "🌱",
            "title_en": "Foundation, Learning & Self-Discovery",
            "title_si": "පදනම, අධ්‍යාපනය සහ හැකියා හඳුනාගැනීම",
            "desc_en": (
                "Your joined Head–Life origin suggests building a strong educational and family foundation first, learning carefully before taking major leaps."
                if origin_type == "JOINED"
                else "Your independent Head–Life start points to an adventurous early phase marked by bold self-learning, early independence, and testing new directions."
            ),
            "desc_si": (
                "ශීර්ෂ-ජීවන රේඛා එක්ව ආරම්භ වන නිසා තරුණ අවධියේදී පවුලේ ආශිර්වාදය සහ ශක්තිමත් අධ්‍යාපන/වෘත්තීය පදනමක් ගොඩනඟා ගනිමින් ඉදිරියට යන කාලයකි."
                if origin_type == "JOINED"
                else "ශීර්ෂ-ජීවන රේඛා වෙන්ව ආරම්භ වන නිසා තරුණ වියේදීම ස්වාධීන තීරණ ගනිමින්, අලුත් අත්දැකීම් සහ නව අවස්ථා සොයා යන ක්‍රියාශීලී කාලයකි."
            ),
        },
        {
            "phase": "02",
            "age_en": "Peak Momentum (Ages 31–48)",
            "age_si": "මැදි අවධිය — උච්චතම ප්‍රගතිය (වයස 31–48)",
            "icon": "🌟",
            "title_en": "Career Expansion & Major Milestones",
            "title_si": "වෘත්තීය නැගීම සහ ප්‍රධාන ජයග්‍රහණ",
            "desc_en": (
                "The central convergence of your Head and Fate lines indicates a decisive rise in responsibility, financial clarity, and recognition for your specialized skills."
                if fate_present
                else "Mid-life brings greater creative freedom — combining your Head Line clarity with accumulated experience opens independent or multi-stream opportunities."
            ),
            "desc_si": (
                "ශීර්ෂ සහ දෛව රේඛාවල මැද කොටසේ ශක්තිය අනුව මෙම කාලය තුළ වෘත්තීය පිළිගැනීම, වගකීම් වැඩිවීම සහ ආර්ථික ස්ථාවරත්වයේ ප්‍රධාන හැරවුම් ලක්ෂ්‍යයක් පෙන්නුම් කරයි."
                if fate_present
                else "මෙම කාලය තුළ ඔබේ අත්දැකීම් හා බුද්ධිය එක්වීමෙන් නිදහස් වෘත්තීය හෝ ව්‍යාපාරික දියුණුවකට විශාල අවස්ථා උදා වේ."
            ),
        },
        {
            "phase": "03",
            "age_en": "Mature Harmony (Ages 49+)",
            "age_si": "පරිණත අවධිය (වයස 49න් පසු)",
            "icon": "👑",
            "title_en": "Wisdom, Stability & Lasting Legacy",
            "title_si": "ප්‍රඥාව, ස්ථාවරත්වය සහ ගෞරවනීය ජීවිතය",
            "desc_en": (
                f"With a {('wide, resilient' if primary_rules['life_sweep'] == 'WIDE_VENUS' else 'steady, grounded')} Life Line arc and {harmony_pct}% dual-palm harmony, "
                "your later chapter symbolizes respected mentorship, emotional peace, and enjoying the fruits of disciplined effort."
            ),
            "desc_si": (
                f"ඔබේ ජීවන රේඛාවේ ස්ථාවර වක්‍රය සහ {harmony_pct}% ද්වි-අත්ල සමබරතාවය අනුව, පරිණත අවධියේදී අන් අයට මඟ පෙන්වන ගෞරවනීය, සාමකාමී සහ ස්ථාවර ජීවිතයක් සංකේතවත් කරයි."
            ),
        },
    ]

    # --- 7. Traditional Symbolic Lucky Profile ---
    lucky = LUCKY_PROFILE_BY_ELEMENT.get(element, LUCKY_PROFILE_BY_ELEMENT["Air"])

    # --- 8. Built-in Offline 8-Section Narrative (Mirrors LLM Report Structure!) ---
    def _line_story(line_key: str) -> dict[str, Any]:
        l_d = l_lines.get(line_key, {})
        r_d = r_lines.get(line_key, {})
        l_c = l_d.get("confidence_pct", 0.0)
        r_c = r_d.get("confidence_pct", 0.0)
        l_len = l_d.get("normalized_length_pct", 0.0)
        r_len = r_d.get("normalized_length_pct", 0.0)

        if line_key == "heart":
            en = (
                f"Left Palm: {l_len}% ({l_d.get('curvature_descriptor_en', '-')}) • "
                f"Right Palm: {r_len}% ({r_d.get('curvature_descriptor_en', '-')}) — {primary_rules['heart_mount_en']}.\n"
                f"{marriage_desc_en}"
            )
            si = (
                f"වම් අත්ල: {l_len}% ({l_d.get('curvature_descriptor_si', '-')}) • "
                f"දකුණු අත්ල: {r_len}% ({r_d.get('curvature_descriptor_si', '-')}) — {primary_rules['heart_mount_si']}.\n"
                f"{marriage_desc_si}"
            )
        elif line_key == "head":
            en = (
                f"Left Palm: {l_len}% ({l_d.get('curvature_descriptor_en', '-')}) • "
                f"Right Palm: {r_len}% ({r_d.get('curvature_descriptor_en', '-')}) — {primary_rules['head_trajectory_en']}.\n"
                f"{archetype['summary_en']}"
            )
            si = (
                f"වම් අත්ල: {l_len}% ({l_d.get('curvature_descriptor_si', '-')}) • "
                f"දකුණු අත්ල: {r_len}% ({r_d.get('curvature_descriptor_si', '-')}) — {primary_rules['head_trajectory_si']}.\n"
                f"{archetype['summary_si']}"
            )
        elif line_key == "life":
            sweep_en = (
                "A sweeping arc around the Mount of Venus traditionally symbolizes warm vitality, enthusiasm, and resilience."
                if primary_rules["life_sweep"] == "WIDE_VENUS"
                else "A steady, balanced arc traditionally symbolizes measured energy, endurance, and grounded self-reliance."
            )
            sweep_si = (
                "සිකුරු මණ්ඩලය වටා පුළුල්ව විහිදෙන ජීවන රේඛාව මගින් ඉහළ ජීව ශක්තිය, උද්‍යෝගය සහ ධෛර්යය සංකේතවත් කරයි (ආයුෂ නිර්ණය නොවේ)."
                if primary_rules["life_sweep"] == "WIDE_VENUS"
                else "සමබර ජීවන රේඛාව මගින් ස්ථාවර ශක්තිය, විනය සහ අභියෝගවලට ඔරොත්තු දීමේ ගුණය සංකේතවත් කරයි (ආයුෂ නිර්ණය නොවේ)."
            )
            en = (
                f"Left Palm: {l_len}% ({l_d.get('depth_descriptor_en', '-')}) • "
                f"Right Palm: {r_len}% ({r_d.get('depth_descriptor_en', '-')}).\n"
                f"{sweep_en} (Note: Life Line length does not predict lifespan.)"
            )
            si = (
                f"වම් අත්ල: {l_len}% ({l_d.get('depth_descriptor_si', '-')}) • "
                f"දකුණු අත්ල: {r_len}% ({r_d.get('depth_descriptor_si', '-')}).\n"
                f"{sweep_si}"
            )
        else:  # fate
            if fate_present:
                en = (
                    f"Visible on your palms (Left: {l_len}% • Right: {r_len}%).\n"
                    f"{career_headline_en}"
                )
                si = (
                    f"ඔබේ අත්ලේ දෛව රේඛාව පැහැදිලිව හඳුනාගෙන ඇත.\n"
                    f"{career_headline_si}"
                )
            else:
                en = (
                    f"Your Fate Line appears very faint or absent in this scan.\n"
                    f"{career_headline_en}"
                )
                si = (
                    f"මෙම ඡායාරූපයේ ඔබේ දෛව රේඛාව ඉතා සියුම්ව හෝ නොපෙනී පවතී.\n"
                    f"{career_headline_si}"
                )

        return {
            "line_id": line_key,
            "name_en": l_d.get("name_en", line_key.title()),
            "name_si": l_d.get("name_si", line_key.title()),
            "color_hex": l_d.get("color_hex", "#a855f7"),
            "left_length_pct": l_len,
            "right_length_pct": r_len,
            "left_conf_pct": l_c,
            "right_conf_pct": r_c,
            "is_uncertain": bool(l_d.get("is_uncertain") and r_d.get("is_uncertain")),
            "story_en": en,
            "story_si": si,
        }

    line_readings = [_line_story(k) for k in ("heart", "head", "life", "fate")]

    wealth_summary_en = (
        "Your Money Triangle convergence and clear Head Line traditionally signify strong financial judgment and the capacity to build lasting prosperity through skill and planning."
        if has_tri
        else "Your palm geometry highlights steady wealth earned through specialized skills, disciplined savings, and smart long-term decisions rather than reckless speculation."
    )
    wealth_summary_si = (
        "ධන ත්‍රිකෝණ සංයෝගය සහ පැහැදිලි ශීර්ෂ රේඛාව අනුව, බුද්ධිමත් ආයෝජන සහ මනා සැලසුම් තුළින් ස්ථාවර ආර්ථික දියුණුවක් ළඟා කර ගැනීමේ සංකේත පෙනේ."
        if has_tri
        else "ඔබේ අත්ලේ රේඛා ස්වභාවය අනුව, ක්ෂණික අවදානම්වලට වඩා තම දක්ෂතා, දැනුම සහ ක්‍රමානුකූල ඉතිරිකිරීම් තුළින් ශක්තිමත් ආර්ථික ස්ථාවරත්වයක් ගොඩනැඟේ."
    )

    return {
        "engine_version": "Samudrika + Cheiro YOLOv11-Pose Rule Engine v1.0",
        "archetype": archetype,
        "hand_element": element,
        "hand_type_en": primary_feat.get("palm_shape", {}).get("hand_type_en", ""),
        "hand_type_si": primary_feat.get("palm_shape", {}).get("hand_type_si", ""),
        "life_scores": life_scores,
        "special_signs": special_signs,
        "dual_palm_evolution": {
            "key": evolution_key,
            "harmony_pct": harmony_pct,
            "lr_span_delta_pct": lr_delta,
            "title_en": evolution_title_en,
            "title_si": evolution_title_si,
            "desc_en": evolution_desc_en,
            "desc_si": evolution_desc_si,
        },
        "career_guidance": {
            "headline_en": career_headline_en,
            "headline_si": career_headline_si,
            "suggested_fields": career_list,
            "wealth_en": wealth_summary_en,
            "wealth_si": wealth_summary_si,
        },
        "love_and_marriage": {
            "style_en": marriage_style_en,
            "style_si": marriage_style_si,
            "mount_en": primary_rules["heart_mount_en"],
            "mount_si": primary_rules["heart_mount_si"],
            "desc_en": marriage_desc_en,
            "desc_si": marriage_desc_si,
            "compatible_elements_en": lucky["compatible_elements_en"],
        },
        "life_timeline": timeline,
        "lucky_profile": lucky,
        "line_readings": line_readings,
        "triggered_rules": triggered_rules,
        "geometry_analysis": {
            "left": l_rules,
            "right": r_rules,
        },
        "disclaimer_en": (
            "Cultural & Educational Notice: All palm reading insights, scores, timelines, and symbolic traits are "
            "traditional palmistry interpretations for cultural and entertainment purposes — not scientific or factual predictions."
        ),
        "disclaimer_si": (
            "සැලකිය යුතුයි: මෙහි දැක්වෙන සියලුම හස්ත රේඛා විග්‍රහ, ලකුණු, කාල වකවානු සහ සංකේත සාම්ප්‍රදායික සාමුද්‍රිකා ශාස්ත්‍රීය අර්ථකථන පමණක් වන අතර විද්‍යාත්මක අනාවැකියක් නොවේ."
        ),
    }


def answer_offline_palmistry_question(
    user_message: str,
    mystic_reading: dict,
    language: str = "bilingual",
) -> str:
    """
    Provides an intelligent, instant rule-grounded answer in the Chatbot even when no external
    LLM API key is configured or rate-limited, citing the user's real YOLO measurements & rules.
    Supports English, Sinhala, and Singlish!
    """
    q = (user_message or "").strip().lower()
    arch = mystic_reading.get("archetype", {})
    love = mystic_reading.get("love_and_marriage", {})
    career = mystic_reading.get("career_guidance", {})
    evo = mystic_reading.get("dual_palm_evolution", {})
    lucky = mystic_reading.get("lucky_profile", {})
    lines = {lr["line_id"]: lr for lr in mystic_reading.get("line_readings", [])}

    # Greetings (EN + Sinhala + Singlish)
    if q in ("hi", "hello", "hey", "hii", "ayubowan", "kohomada", "halo", "හෙලෝ", "ආයුබෝවන්", "කොහොමද") or (
        len(q) <= 14 and any(g in q for g in ("hi ", "hello", "hey ", "ayubowan", "kohomada", "good morning", "good evening"))
    ):
        scores_str = " • ".join(f"{s['icon']} {s['label_en']}: {s['score']}%" for s in mystic_reading.get("life_scores", []))
        return (
            f"👋 **Ayubowan! Welcome to your personal Palm Reading Guide.**\n\n"
            f"From your dual-palm reading, your personality archetype is {arch.get('icon', '✨')} **{arch.get('title_en')}** ({arch.get('title_si')}).\n"
            f"{scores_str}\n\n"
            f"ආයුබෝවන්! ඔබේ වම් සහ දකුණු අත්ලේ රේඛා විග්‍රහය සූදානම්. ඔබට මගෙන් පහත ඕනෑම දෙයක් අහන්න පුළුවන්:\n"
            f"• ❤️ ආදරය සහ විවාහය (Love & Marriage)\n"
            f"• 💼 සුදුසු රැකියා ක්ෂේත්‍ර (Career Suggestions)\n"
            f"• 💰 ධනය සහ ආර්ථිකය (Wealth & Fortune)\n"
            f"• 🌟 අත්ලේ විශේෂ සලකුණු (Special Palm Markings)\n"
            f"• 🔮 අනාගත කාල වකවානු (Life Timeline)\n"
            f"• 🍀 වාසනාවන්ත අංක හා වර්ණ (Lucky Numbers & Colors)"
        )

    if any(w in q for w in ("heart", "love", "marri", "relation", "partner", "adare", "vivaha", "banda", "ආදර", "විවාහ", "හෘද")):
        return (
            f"❤️ **{love.get('style_en')}** ({love.get('style_si')})\n\n"
            f"**Emotional Pattern:** {love.get('mount_en')}\n"
            f"{love.get('desc_en', '')}\n\n"
            f"**සිංහල විග්‍රහය:** {love.get('desc_si', '')}\n\n"
            f"💞 **Harmonious Match:** {love.get('compatible_elements_en', '')}"
        )

    if any(w in q for w in ("career", "job", "work", "fate", "business", "rakiya", "job", "wada", "daiva", "රැකියා", "වෘත්තී", "දෛව")):
        fields = "\n".join(f"• {f['en']} ({f['si']})" for f in career.get("suggested_fields", []))
        return (
            f"💼 **Career & Professional Guidance (වෘත්තීය මඟපෙන්වීම)**\n\n"
            f"{career.get('headline_en', '')}\n\n"
            f"🇱🇰 {career.get('headline_si', '')}\n\n"
            f"🎯 **Suggested Career Fields:**\n{fields}"
        )

    if any(w in q for w in ("money", "wealth", "financ", "rich", "prosper", "salli", "dhana", "arthika", "ධන", "මුදල්", "ආර්ථික")):
        return (
            f"💰 **Wealth & Prosperity Insights (ආර්ථික හා ධන සම්පත්තිය)**\n\n"
            f"{career.get('wealth_en', '')}\n\n"
            f"🇱🇰 {career.get('wealth_si', '')}"
        )

    if any(w in q for w in ("life", "health", "vital", "energy", "jeewana", "jiwana", "saukhya", "ජීවන", "ශක්ති")):
        lr = lines.get("life", {})
        return f"🌿 **Life Line & Vitality (ජීවන රේඛාව)**\n\n{lr.get('story_en', '')}\n\n🇱🇰 {lr.get('story_si', '')}"

    if any(w in q for w in ("head", "mind", "intellect", "think", "study", "shirsha", "buddi", "igenima", "ශීර්ෂ", "බුද්ධි")):
        lr = lines.get("head", {})
        return f"🧠 **Head Line & Intellect (ශීර්ෂ රේඛාව)**\n\n{lr.get('story_en', '')}\n\n🇱🇰 {lr.get('story_si', '')}"

    if any(w in q for w in ("left", "right", "differ", "compar", "wama", "dakuna", "wenas", "වම්", "දකුණු", "වෙනස්")):
        return (
            f"⚖️ **{evo.get('title_en')}** ({evo.get('title_si')})\n\n"
            f"{evo.get('desc_en', '')}\n\n"
            f"🇱🇰 {evo.get('desc_si', '')}"
        )

    if any(w in q for w in ("luck", "color", "colour", "number", "day", "wasana", "pata", "anka", "dina", "වාසනා", "වර්ණ", "අංක")):
        cols = ", ".join(f"{c['name_en']} ({c['name_si']})" for c in lucky.get("colors", []))
        nums = ", ".join(str(n) for n in lucky.get("numbers", []))
        return (
            f"🍀 **Traditional Symbolic Lucky Profile (සාම්ප්‍රදායික සංකේත)**\n\n"
            f"• Element: {lucky.get('element_en')}\n"
            f"• Planetary Resonance: {lucky.get('planet_en')}\n"
            f"• Lucky Numbers: {nums}\n"
            f"• Lucky Colors: {cols}\n"
            f"• Favorable Days: {lucky.get('day_en')}"
        )

    if any(w in q for w in ("sign", "mark", "triangle", "letter m", "m sign", "special", "salakunu", "trikona", "විශේෂ", "සලකුණු", "ත්‍රිකෝණ")):
        signs = mystic_reading.get("special_signs", [])
        if signs:
            s_text = "\n\n".join(
                f"{sg['badge']} — **{sg['title_en']} ({sg['title_si']})**\n{sg['desc_en']}\n🇱🇰 {sg['desc_si']}"
                for sg in signs
            )
            return f"🌟 **Special Palm Markings Detected in Your Scan (ඔබේ අත්ලේ විශේෂ සලකුණු)**\n\n{s_text}"
        return "🌟 No rare convergence signs were strongly flagged in this scan, and your primary lines provide a clean, balanced reading."

    if any(w in q for w in ("future", "age", "time", "phase", "anagatha", "kala", "wayasa", "අනාගත", "කාල", "වයස")):
        phases = "\n\n".join(
            f"{p['icon']} **{p['age_en']} ({p['age_si']}) — {p['title_en']}**\n{p['desc_en']}\n🇱🇰 {p['desc_si']}"
            for p in mystic_reading.get("life_timeline", [])
        )
        return f"🔮 **3-Phase Symbolic Life Timeline (කාල වකවානු)**\n\n{phases}"

    # General overview fallback
    scores_str = " | ".join(f"{s['icon']} {s['label_en']}: {s['score']}%" for s in mystic_reading.get("life_scores", []))
    return (
        f"{arch.get('icon', '✨')} **{arch.get('title_en')} — {arch.get('title_si')}**\n\n"
        f"{arch.get('summary_en', '')}\n\n"
        f"🇱🇰 {arch.get('summary_si', '')}\n\n"
        f"📊 **Palm Scores:** {scores_str}\n\n"
        f"💡 *(Ask about Love/Marriage, Career, Wealth, Life Line, Left vs Right, Lucky Numbers/Colors, or Future Timeline!)*"
    )
