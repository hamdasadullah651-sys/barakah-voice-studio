import asyncio, base64, io, json, os, re, struct, urllib.request, urllib.error, uuid, wave
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import edge_tts

app = FastAPI(title="Barakah Voice Studio Backend v1.3.0 Human-Realistic")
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

EMOTION_DIRECTIONS = {
    "Normal": "warm, relaxed, natural everyday Bangladeshi human conversational tone with soft breathing and realistic pacing",
    "Happy": "cheerful, smiling, genuinely joyful Bangladeshi human voice full of warmth and positive energy",
    "Excited": "energetic, enthusiastic, lively human storyteller voice with expressive emphasis",
    "Sad": "soft, gentle, deeply emotional and slightly slower human voice with heartfelt pauses",
    "Angry": "firm, intense, sharp and passionate human voice with strong emphasis",
    "Fearful": "tense, hushed, suspenseful horror-storyteller voice with eerie pauses and nervous breath",
    "Surprised": "amazed, expressive, wide-eyed human voice reacting naturally",
    "Serious": "deep, calm, authoritative documentary narrator voice with clear gravitas",
    "Curious": "engaging, inquisitive, friendly human voice that draws the listener in",
    "Sarcastic": "witty, playful, slightly teasing conversational human tone",
    "Whisper": "very soft, intimate, close-mic whispered human voice",
    "Calm": "soothing, peaceful, unhurried meditative human voice"
}

EMOTION_EDGE_TUNE = {
    "Normal": (-3, 0), "Happy": (4, 3), "Excited": (8, 5), "Sad": (-10, -4),
    "Angry": (5, -2), "Fearful": (-8, -5), "Surprised": (6, 5), "Serious": (-5, -3),
    "Curious": (2, 2), "Sarcastic": (-2, 1), "Whisper": (-12, -3), "Calm": (-10, -2)
}

VOICE_TO_GEMINI = {
    "bn-BD-NabanitaNeural": "Aoede",
    "bn-BD-PradeepNeural": "Puck",
    "bn-IN-TanishaaNeural": "Kore",
    "bn-IN-BashkarNeural": "Charon",
    "en-US-JennyNeural": "Zephyr",
    "en-US-GuyNeural": "Fenrir",
    "en-US-AriaNeural": "Leda",
    "en-GB-SoniaNeural": "Aoede",
    "en-GB-RyanNeural": "Orus",
    "hi-IN-SwaraNeural": "Kore",
    "hi-IN-MadhurNeural": "Puck",
    "ar-SA-ZariyahNeural": "Aoede",
    "ar-SA-HamedNeural": "Charon",
}

def fmt_srt(sec: float) -> str:
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    ms = int((sec - int(sec)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()

def call_gemini_tts(api_key: str, text: str, voice_id: str, emotion: str, rate: int) -> bytes:
    g_voice = VOICE_TO_GEMINI.get(voice_id, "Aoede" if any(k in voice_id for k in ("Female","Jenny","Aria","Sonia","Nabanita","Tanishaa","Swara","Zariyah")) else "Puck")
    emo_dir = EMOTION_DIRECTIONS.get(emotion, EMOTION_DIRECTIONS["Normal"])
    pace = "slightly faster" if rate >= 15 else ("slightly slower" if rate <= -15 else "natural human speed")
    prompt = (
        f"Read the following script aloud in 100% natural, realistic human voice—never robotic. "
        f"If the script is in Bengali, use authentic, natural Bangladeshi Bengali pronunciation and rhythm. "
        f"Style: {emo_dir}. Pace: {pace}. Speak ONLY the script text below:\n\n{text}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "temperature": 1.0,
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": g_voice}
                }
            }
        }
    }
    data_bytes = json.dumps(payload).encode("utf-8")
    last_err = None
    for model in ("gemini-3.1-flash-tts-preview", "gemini-2.5-flash-preview-tts"):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        req = urllib.request.Request(url, data=data_bytes, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            parts = obj.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            for p in parts:
                inline = p.get("inlineData") or p.get("inline_data")
                if inline and inline.get("data"):
                    return base64.b64decode(inline["data"])
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"Gemini TTS error: {last_err}")

@app.get("/")
def health():
    has_gem = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    return {
        "status": "ok",
        "app": "Barakah Voice Studio Backend v1.3.0",
        "human_ai_voice": "ACTIVE (Gemini Studio Human TTS)" if has_gem else "FALLBACK (Edge Neural)"
    }

@app.post("/api/generate")
async def generate_voice(req: GenReq):
    lines = []
    if req.mode == "dialogue":
        for raw in req.text.splitlines():
            raw = raw.strip()
            if not raw: continue
            m = re.match(r"^(S[1-3])\s*:\s*(.+)$", raw, flags=re.I)
            if m:
                sp = m.group(1).upper()
                lines.append((req.speakers.get(sp, req.voice), m.group(2).strip()))
            else:
                lines.append((req.voice, raw))
    else:
        clean = re.sub(r"\[pause:[^\]]+\]", " ... ", req.text, flags=re.I).strip()
        lines.append((req.voice, clean))

    gem_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if gem_key:
        try:
            all_pcm = bytearray()
            srt_rows = []
            idx = 1
            offset = 0.0
            silence_gap = b"\x00" * (24000 * 2 * 35 // 100)
            for v_id, txt in lines:
                if not txt: continue
                pcm = await asyncio.to_thread(call_gemini_tts, gem_key, txt, v_id, req.emotion, req.rate)
                all_pcm.extend(pcm)
                dur = max(0.8, len(pcm) / (24000.0 * 2.0))
                srt_rows.append(f"{idx}\n{fmt_srt(offset)} --> {fmt_srt(offset + dur)}\n{txt}\n")
                offset += dur
                if len(lines) > 1:
                    all_pcm.extend(silence_gap)
                    offset += 0.35
                idx += 1
            wav_bytes = pcm_to_wav(bytes(all_pcm), 24000)
            return {
                "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                "mime_type": "audio/wav",
                "engine": "gemini-human",
                "srt": "\n".join(srt_rows),
                "duration": round(offset, 2)
            }
        except Exception:
            pass

    er, ep = EMOTION_EDGE_TUNE.get(req.emotion, (-3, 0))
    final_rate = max(-40, min(40, req.rate + er))
    final_pitch = max(-15, min(15, req.pitch + ep))
    rate_str = f"{final_rate:+d}%"
    pitch_str = f"{final_pitch:+d}Hz"

    audio_chunks = bytearray()
    srt_rows = []
    idx = 1
    offset = 0.0
    for v_id, txt in lines:
        if not txt: continue
        comm = edge_tts.Communicate(txt, v_id, rate=rate_str, pitch=pitch_str)
        chunk_bytes = bytearray()
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                chunk_bytes.extend(chunk["data"])
        audio_chunks.extend(chunk_bytes)
        est_dur = max(1.2, len(chunk_bytes) / 6000.0)
        srt_rows.append(f"{idx}\n{fmt_srt(offset)} --> {fmt_srt(offset + est_dur)}\n{txt}\n")
        offset += est_dur
        idx += 1

    return {
        "audio_base64": base64.b64encode(bytes(audio_chunks)).decode("ascii"),
        "mime_type": "audio/mpeg",
        "engine": "edge-humanized",
        "srt": "\n".join(srt_rows),
        "duration": round(offset, 2)
    }

@app.post("/api/fish/tts")
def fish_tts_proxy(req: FishTtsReq):
    payload = {
        "text": req.text, "format": "mp3", "mp3_bitrate": 128,
        "normalize": True, "latency": "normal",
        "prosody": {"speed": max(0.5, min(2.0, req.speed))}
    }
    if req.model_id:
        payload["reference_id"] = req.model_id
    r = urllib.request.Request(
        "https://api.fish.audio/v1/tts",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {req.api_key or os.environ.get('FISH_API_KEY', '')}", "Content-Type": "application/json", "model": "s1"}
    )
    try:
        with urllib.request.urlopen(r, timeout=120) as resp:
            audio = resp.read()
        return {"audio_base64": base64.b64encode(audio).decode("ascii"), "duration": round(max(1.5, len(audio)/16000.0), 2)}
    except urllib.error.HTTPError as e:
        raise HTTPException(status_code=e.code, detail=e.read().decode("utf-8", "ignore")[:220])

@app.post("/api/fish/clone")
async def fish_clone_proxy(api_key: str = Form(""), title: str = Form("My Voice"), transcript: str = Form(""), file: UploadFile = File(...)):
    audio_bytes = await file.read()
    boundary = "----BVS" + uuid.uuid4().hex
    parts = []
    def add_f(name, val):
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{val}\r\n'.encode("utf-8"))
    add_f("type", "tts")
    add_f("title", title)
    add_f("visibility", "private")
    add_f("train_mode", "fast")
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="voices"; filename="{file.filename or "sample.mp3"}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode("utf-8") + audio_bytes + b"\r\n")
    add_f("texts", transcript)
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    r = urllib.request.Request(
        "https://api.fish.audio/model",
        data=b"".join(parts),
        headers={"Authorization": f"Bearer {api_key or os.environ.get('FISH_API_KEY', '')}", "Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    try:
        with urllib.request.urlopen(r, timeout=120) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        return {"model_id": info.get("_id") or info.get("id") or ""}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "ignore")[:240]
        if "model creation limit" in body:
            raise HTTPException(status_code=403, detail="Fish ফ্রি অ্যাকাউন্টে API ক্লোন লিমিট ০ — অপশন ১ ব্যবহার করে fish.audio ওয়েবসাইটে ফ্রি ক্লোন বানিয়ে Model ID বসান।")
        raise HTTPException(status_code=e.code, detail=body)