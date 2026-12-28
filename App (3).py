import asyncio, base64, io, json, os, re, urllib.request, wave
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import edge_tts

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class GenReq(BaseModel):
    mode: str = "single"
    text: str
    voice: str = "bn-BD-NabanitaNeural"
    speakers: dict = {}
    rate: int = 0
    pitch: int = 0
    emotion: str = "Normal"

class FishTtsReq(BaseModel):
    api_key: str = ""
    model_id: str = ""
    text: str
    speed: float = 1.0

EMO = {
    "Normal": "warm natural everyday Bangladeshi human tone",
    "Happy": "cheerful joyful warm human voice",
    "Excited": "energetic lively storyteller voice",
    "Sad": "soft emotional slow human voice",
    "Angry": "firm intense passionate human voice",
    "Fearful": "tense hushed suspenseful horror voice",
    "Surprised": "amazed expressive human voice",
    "Serious": "deep calm documentary narrator voice",
    "Curious": "engaging friendly inquisitive voice",
    "Sarcastic": "witty playful conversational tone",
    "Whisper": "very soft intimate whispered voice",
    "Calm": "soothing peaceful calm human voice"
}

VMAP = {
    "bn-BD-NabanitaNeural": "Aoede", "bn-BD-PradeepNeural": "Puck",
    "bn-IN-TanishaaNeural": "Kore", "bn-IN-BashkarNeural": "Charon",
    "en-US-JennyNeural": "Zephyr", "en-US-GuyNeural": "Fenrir",
    "en-US-AriaNeural": "Leda", "hi-IN-SwaraNeural": "Kore",
    "hi-IN-MadhurNeural": "Puck", "ar-SA-ZariyahNeural": "Aoede",
    "ar-SA-HamedNeural": "Charon"
}

def fmt_srt(s):
    h, r = divmod(int(s), 3600)
    m, sec = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{sec:02d},{int((s-int(s))*1000):03d}"

def pcm_wav(pcm, sr=24000):
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return b.getvalue()

def gem_tts(key, txt, vid, emo, rate):
    gv = VMAP.get(vid, "Aoede" if "Female" in vid or "Jenny" in vid or "Aria" in vid else "Puck")
    pace = "slightly faster" if rate >= 15 else ("slightly slower" if rate <= -15 else "natural human speed")
    p = f"Read aloud in 100% natural realistic human Bangladeshi Bengali voice, never robotic. Style: {EMO.get(emo,'warm natural')}. Pace: {pace}. Speak ONLY:\n\n{txt}"
    body = json.dumps({"contents":[{"parts":[{"text":p}]}],"generationConfig":{"responseModalities":["AUDIO"],"temperature":1.0,"speechConfig":{"voiceConfig":{"prebuiltVoiceConfig":{"voiceName":gv}}}}}).encode()
    for m in ("gemini-3.1-flash-tts-preview", "gemini-2.5-flash-preview-tts"):
        try:
            req = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={key}", data=body, headers={"Content-Type":"application/json"})
            obj = json.loads(urllib.request.urlopen(req, timeout=90).read().decode())
            for pt in obj["candidates"][0]["content"]["parts"]:
                inl = pt.get("inlineData") or pt.get("inline_data")
                if inl and inl.get("data"):
                    return base64.b64decode(inl["data"])
        except Exception:
            continue
    raise RuntimeError("Gemini TTS failed")

@app.get("/")
def health():
    ok = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    return {"status": "ok", "app": "Barakah Voice Studio v1.3.0", "human_voice": "GEMINI_ACTIVE" if ok else "EDGE_FALLBACK"}

@app.post("/api/generate")
async def gen(req: GenReq):
    lines = []
    if req.mode == "dialogue":
        for r in req.text.splitlines():
            r = r.strip()
            if not r: continue
            m = re.match(r"^(S[1-3])\s*:\s*(.+)$", r, re.I)
            lines.append((req.speakers.get(m.group(1).upper(), req.voice), m.group(2).strip()) if m else (req.voice, r))
    else:
        lines.append((req.voice, re.sub(r"\[pause:[^\]]+\]", " ... ", req.text, flags=re.I).strip()))
    gk = os.environ.get("GEMINI_API_KEY", "").strip()
    if gk:
        try:
            pcm, srt, off = bytearray(), [], 0.0
            for i, (v, t) in enumerate(lines, 1):
                if not t: continue
                c = await asyncio.to_thread(gem_tts, gk, t, v, req.emotion, req.rate)
                pcm.extend(c)
                d = max(0.8, len(c) / 48000.0)
                srt.append(f"{i}\n{fmt_srt(off)} --> {fmt_srt(off+d)}\n{t}\n")
                off += d
                if len(lines) > 1:
                    pcm.extend(b"\x00" * 16800)
                    off += 0.35
            return {"audio_base64": base64.b64encode(pcm_wav(bytes(pcm))).decode(), "mime_type": "audio/wav", "engine": "gemini-human", "srt": "\n".join(srt), "duration": round(off, 2)}
        except Exception:
            pass
    au, srt, off = bytearray(), [], 0.0
    for i, (v, t) in enumerate(lines, 1):
        if not t: continue
        cb = bytearray()
        async for ch in edge_tts.Communicate(t, v, rate=f"{max(-40,min(40,req.rate)):+d}%", pitch=f"{max(-15,min(15,req.pitch)):+d}Hz").stream():
            if ch["type"] == "audio": cb.extend(ch["data"])
        au.extend(cb)
        d = max(1.2, len(cb) / 6000.0)
        srt.append(f"{i}\n{fmt_srt(off)} --> {fmt_srt(off+d)}\n{t}\n")
        off += d
    return {"audio_base64": base64.b64encode(bytes(au)).decode(), "mime_type": "audio/mpeg", "engine": "edge", "srt": "\n".join(srt), "duration": round(off, 2)}

@app.post("/api/fish/tts")
def fish_tts(req: FishTtsReq):
    p = {"text": req.text, "format": "mp3", "mp3_bitrate": 128, "normalize": True, "prosody": {"speed": max(0.5, min(2.0, req.speed))}}
    if req.model_id: p["reference_id"] = req.model_id
    r = urllib.request.Request("https://api.fish.audio/v1/tts", data=json.dumps(p).encode(), headers={"Authorization": f"Bearer {req.api_key or os.environ.get('FISH_API_KEY','')}", "Content-Type": "application/json", "model": "s1"})
    try:
        au = urllib.request.urlopen(r, timeout=120).read()
        return {"audio_base64": base64.b64encode(au).decode(), "duration": round(max(1.5, len(au)/16000.0), 2)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))