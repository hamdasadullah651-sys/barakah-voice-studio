import asyncio, base64, json, os, re, urllib.request, urllib.error, uuid
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import edge_tts

app = FastAPI(title="Barakah Voice Studio Backend v1.1.0")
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

def fmt_srt(sec: float) -> str:
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    ms = int((sec - int(sec)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

@app.get("/")
def health():
    return {"status": "ok", "app": "Barakah Voice Studio Backend v1.1.0"}

@app.post("/api/generate")
async def generate_voice(req: GenReq):
    rate_str = f"{req.rate:+d}%"
    pitch_str = f"{req.pitch:+d}Hz"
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
        clean = re.sub(r"\[pause:[^\]]+\]", " ", req.text, flags=re.I).strip()
        lines.append((req.voice, clean))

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
