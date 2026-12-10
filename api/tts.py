import asyncio
from http.server import BaseHTTPRequestHandler
import json
import re
from urllib.parse import parse_qs, urlparse

import edge_tts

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


def split_bilingual_segments(text: str) -> list[tuple[str, str]]:
    raw_chunks: list[tuple[str, str]] = []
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

    merged: list[tuple[str, str]] = []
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


async def _synth_bilingual(text: str, tier: str, bilingual: bool) -> bytes:
    de_v, de_r, de_p, de_vol, uz_v, uz_r, uz_p, uz_vol = PROSODY_MAP.get(tier, PROSODY_MAP["odatiy"])
    segments = split_bilingual_segments(text) if bilingual else [("de", text)]
    tasks = [
        _synth_one(chunk, de_v, de_r, de_p, de_vol)
        if lang == "de"
        else _synth_one(chunk, uz_v, uz_r, uz_p, uz_vol)
        for lang, chunk in segments
    ]
    parts = await asyncio.gather(*tasks)
    return b"".join(parts)


class handler(BaseHTTPRequestHandler):
    def _send_cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Gemini-Api-Key")
        self.send_header("Access-Control-Expose-Headers", "X-Klaus-Voice, X-Klaus-Voice-Tier")

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors()
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path.endswith("/health"):
            body = json.dumps({"ok": True, "engine": "Herr Klaus Edge-TTS Vercel"}).encode("utf-8")
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            return

        qs = parse_qs(parsed.query)
        text = (qs.get("text", [""])[0] or "").strip()
        if not text:
            self.send_response(400)
            self._send_cors()
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":"Empty text"}')
            return

        tier = (qs.get("tier", [""])[0] or qs.get("mood", ["odatiy"])[0] or "odatiy").strip()
        bilingual = qs.get("bilingual", ["true"])[0].lower() != "false"

        try:
            mp3 = asyncio.run(_synth_bilingual(text, tier, bilingual))
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "audio/mpeg")
            self.send_header("Cache-Control", "public, max-age=86400")
            self.send_header("X-Klaus-Voice-Tier", tier)
            self.end_headers()
            self.wfile.write(mp3)
        except Exception as exc:
            err = json.dumps({"error": str(exc)}).encode("utf-8")
            self.send_response(502)
            self._send_cors()
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(err)
