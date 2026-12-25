def normalize_thai_transcript(transcript: str) -> str:
    normalized = " ".join(transcript.strip().split())
    if not normalized:
        return normalized

    for mistaken, corrected in (
        ("สิล ห้า", "ศีล 5"),
        ("สิล 5", "ศีล 5"),
        ("ศีล ห้า", "ศีล 5"),
        ("สิลห้า", "ศีล 5"),
        ("ศีลห้า", "ศีล 5"),
    ):
        normalized = normalized.replace(mistaken, corrected)

    compact = normalized.replace(" ", "")
    dhamma_intents = (
        "สอนธรรมะหน่อย",
        "สอนธรรมหน่อย",
        "สอนคำธรรมะหน่อย",
        "สอนคำมากหน่อย",
        "สอนธรรมะให้หน่อย",
        "เล่านิทานธรรมะหน่อย",
        "เล่าเรื่องธรรมะหน่อย",
    )
    if compact in tuple(text.replace(" ", "") for text in dhamma_intents):
        return "สอนธรรมะหน่อย"

    normalized = normalized.replace("สอนคำมากหน่อย", "สอนธรรมะหน่อย")
    normalized = normalized.replace("สอนคำธรรมะหน่อย", "สอนธรรมะหน่อย")
    normalized = normalized.replace("สอนธรรมหน่อย", "สอนธรรมะหน่อย")

    common_terms = (
        ("สังขาร", ("สังขา", "สังการ", "สังการ์")),
        ("เมตตา", ("เมตา",)),
        ("กตัญญู", ("กะตันยู",)),
        ("ตะเกียง", ("ตะเกี๋ยง",)),
        ("นกขมิ้น", ("นกขะมิ้น",)),
        ("ความเหงา", ("ความเงา",)),
    )
    for correct, variants in common_terms:
        for variant in variants:
            if variant != correct:
                normalized = normalized.replace(variant, correct)
    return normalized
