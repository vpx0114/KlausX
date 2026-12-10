import asyncio
import re
from typing import List, Optional, Tuple

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
import edge_tts

app = FastAPI(title="Herr Klaus Edge-TTS")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Klaus-Voice", "X-Klaus-Voice-Tier"],
)

PROSODY_MAP = {
    "jahldor_1": ("de-DE-KillianNeural", "+16%", "-4Hz", "+8%",  "uz-UZ-SardorNeural", "+15%", "-3Hz", "+8%"),
    "jahldor_2": ("de-DE-KillianNeural", "+21%", "-6Hz", "+16%", "uz-UZ-SardorNeural", "+20%", "-5Hz", "+16%"),
    "jahldor_3": ("de-DE-KillianNeural", "+26%", "-8Hz", "+25%", "uz-UZ-SardorNeural", "+24%", "-7Hz", "+25%"),
    "jahldor":   ("de-DE-KillianNeural", "+20%", "-6Hz", "+14%", "uz-UZ-SardorNeural", "+18%", "-5Hz", "+14%"),
    "mehribon":  ("de-DE-ConradNeural",  "+8%",  "-2Hz", "+0%",  "uz-UZ-SardorNeural", "+10%", "-2Hz", "+0%"),
    "odatiy":    ("de-DE-ConradNeural",  "+10%", "-3Hz", "+0%",  "uz-UZ-SardorNeural", "+12%", "-3Hz", "+0%"),
}

_GERMAN_HINT_RE = re.compile(
    r"[äöüßÄÖÜ]|\b(ich|du|er|sie|es|wir|ihr|Sie|bin|bist|ist|sind|seid|habe|hast|hat|haben|"
    r"heiße|heisse|heißt|heißen|komme|kommst|kommt|kommen|wohne|wohnst|wohnt|wohnen|"
    r"spreche|sprichst|spricht|lerne|lernst|lernt|mache|machst|macht|arbeiten|arbeite|"
    r"aus|in|mit|und|oder|nicht|kein|keine|einen|eine|ein|der|die|das|den|dem|des|"
    r"wie|was|wo|woher|warum|wann|wer|welche|bitte|danke|guten|tag|morgen|abend|"
    r"hallo|tschüss|entschuldigung|deutsch|usbekistan|taschkent|beruflich|jahre|alt|"
    r"noch|einmal|richtig|schön|gut|sehr|sag|stell|sprich|versuch|kannst|probier|"
    r"mein|meine|dein|deine|hobbys|schüler|student|endlich|sofort|vorn|fehler|ruhig)\b",
    re.IGNORECASE,
)

_UZBEK_HINT_RE = re.compile(
    r"[oʻgʻ‘’]|\b(men|sen|siz|biz|ular|va|bilan|uchun|nima|qayer|qayerdansiz|qancha|"
    r"edi|kerak|degan|deb|eshak|ahmoq|tupoy|kallang|laqma|salom|assalomu|alaykum|"
    r"xayriyat|gap|gapir|javob|ayt|ayting|tushun|tushundim|yaxshi|xato|to'g'ri|"
    r"endi|qani|boshla|boshidan|ism|ismingiz|nemis|o'zbek|tilida|tilini|o'ylab|"
    r"barakalla|hechqisi|yo'q|urinish|grammatikasida|bo'lib|qil|qilasiz|"
    r"tezroq|eplading|sabrim|tugadi|ko'zingni|ochib|birga|muloyimlik|qo'shib|"
    r"miya|jinni|tentak|ovsar|kaltafahm)\b",
    re.IGNORECASE,
)

_QUOTED_RE = re.compile(r"((?<!\w)['\"„“«]([^'\"„“»]{2,180}?)['\"”»](?!\w))")


def _classify_segment(seg: str) -> str:
    s = seg.strip()
    if not s:
        return "uz"
    has_uz = bool(_UZBEK_HINT_RE.search(s)) or bool(re.search(r"[oOgG]['‘’ʻ]", s))
    has_de = bool(_GERMAN_HINT_RE.search(s))
    if has_de and not has_uz:
        return "de"
    if has_uz and not has_de:
        return "uz"
    return "de" if len(_GERMAN_HINT_RE.findall(s)) > len(_UZBEK_HINT_RE.findall(s)) else "uz"


def split_bilingual_segments(text: str) -> List[Tuple[str, str]]:
    raw_chunks: List[Tuple[str, str]] = []
    pos = 0
    for m in _QUOTED_RE.finditer(text):
        before = text[pos : m.start()].strip()
        if before:
            raw_chunks.append((_classify_segment(before), before))
        inner = m.group(2).strip()
        if inner:
            lang = "de" if _GERMAN_HINT_RE.search(inner) else _classify_segment(inner)
            raw_chunks.append((lang, inner))
        pos = m.end()

    tail = text[pos:].strip()
    if tail:
        for sent in re.split(r"(?<=[.!?])\s+", tail):
            sent = sent.strip()
            if sent:
                raw_chunks.append((_classify_segment(sent), sent))

    if not raw_chunks:
        return [(_classify_segment(text), text.strip())]

    merged: List[Tuple[str, str]] = []
    for lang, chunk in raw_chunks:
        if merged and merged[-1][0] == lang:
            merged[-1] = (lang, f"{merged[-1][1]} {chunk}")
        else:
            merged.append((lang, chunk))
    return merged


async def _synth_one(text: str, voice: str, rate: str, pitch: str, volume: str) -> bytes:
    comm = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch, volume=volume)
    audio = bytearray()
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            audio.extend(chunk["data"])
    return bytes(audio)


@app.get("/")
@app.get("/health")
def health():
    return {"ok": True, "engine": "Herr Klaus Edge-TTS Vercel"}


@app.get("/tts")
async def tts(
    text: str = Query(..., min_length=1, max_length=2000),
    mood: str = Query("odatiy"),
    tier: Optional[str] = Query(None),
    bilingual: bool = Query(True),
):
    clean = text.strip()
    if not clean:
        raise HTTPException(status_code=400, detail="Empty text")

    t_key = (tier or mood or "odatiy").strip()
    de_v, de_r, de_p, de_vol, uz_v, uz_r, uz_p, uz_vol = PROSODY_MAP.get(t_key, PROSODY_MAP["odatiy"])
    segments = split_bilingual_segments(clean) if bilingual else [("de", clean)]
    parts = await asyncio.gather(*[
        _synth_one(chunk, de_v, de_r, de_p, de_vol)
        if lang == "de"
        else _synth_one(chunk, uz_v, uz_r, uz_p, uz_vol)
        for lang, chunk in segments
    ])
    mp3 = b"".join(parts)
    if not mp3:
        raise HTTPException(status_code=502, detail="No audio generated")

    return Response(
        content=mp3,
        media_type="audio/mpeg",
        headers={
            "Cache-Control": "public, max-age=86400",
            "X-Klaus-Voice": f"{uz_v}+{de_v}",
            "X-Klaus-Voice-Tier": t_key,
        },
    )
