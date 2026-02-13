import os
import re
import json
import time
import hashlib
import shutil
import tempfile
import zipfile
from typing import Generator, Optional, Dict, Any

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.background import BackgroundTasks

import edge_tts
from pypdf import PdfReader

app = FastAPI(title="TXT/PDF → Audio ZIP (Edge-TTS) with Hash Cache + Performance Report")

# =========================================================
# Stable paths (not cwd-dependent)
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, "cache_store")
REPORT_FILE = os.path.join(BASE_DIR, "performance.json")
os.makedirs(CACHE_DIR, exist_ok=True)

# =========================================================
# Performance report
# =========================================================

def _load_report() -> Dict[str, Any]:
    if not os.path.exists(REPORT_FILE):
        return {
            "total_requests": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "hit_times": [],
            "miss_times": [],
            "last_requests": []
        }
    with open(REPORT_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def _save_report(report: Dict[str, Any]) -> None:
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

def _avg(nums):
    return round(sum(nums) / len(nums), 3) if nums else None

def _update_report(cache_hit: bool, seconds: float, cache_key: str, filename: str) -> None:
    report = _load_report()

    report["total_requests"] += 1
    if cache_hit:
        report["cache_hits"] += 1
        report["hit_times"].append(seconds)
        report["hit_times"] = report["hit_times"][-200:]
    else:
        report["cache_misses"] += 1
        report["miss_times"].append(seconds)
        report["miss_times"] = report["miss_times"][-200:]

    report["last_requests"].append({
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cache_hit": cache_hit,
        "seconds": round(seconds, 3),
        "cache_key_prefix": cache_key[:16],
        "file": filename
    })
    report["last_requests"] = report["last_requests"][-20:]
    _save_report(report)

@app.get("/performance-report")
def performance_report():
    r = _load_report()
    hit_rate = (r["cache_hits"] / r["total_requests"]) if r["total_requests"] else 0
    return {
        "total_requests": r["total_requests"],
        "cache_hits": r["cache_hits"],
        "cache_misses": r["cache_misses"],
        "cache_hit_rate": round(hit_rate, 3),
        "avg_cache_hit_time_sec": _avg(r["hit_times"]),
        "avg_cache_miss_time_sec": _avg(r["miss_times"]),
        "last_requests": r["last_requests"],
    }

# =========================================================
# Helpers
# =========================================================

async def save_upload_to_disk(upload: UploadFile, dst_path: str, chunk_size: int = 1024 * 1024) -> None:
    with open(dst_path, "wb") as f:
        while True:
            chunk = await upload.read(chunk_size)
            if not chunk:
                break
            f.write(chunk)

def cleanup_path(path: str) -> None:
    if os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)
    else:
        try:
            os.remove(path)
        except OSError:
            pass

def normalize_for_hash(text: str) -> str:
    """
    Stabilize hashing so same content => same SHA.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text

def sentence_chunks(text: str, max_chars: int) -> Generator[str, None, None]:
    """
    Simple sentence splitter using punctuation.
    Groups sentences into chunks up to max_chars (better than raw char chunking).
    """
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return

    sentences = re.split(r"(?<=[.!?])\s+", text)

    chunk = []
    size = 0
    for s in sentences:
        s = s.strip()
        if not s:
            continue

        # If one sentence is huge, yield it in pieces
        if len(s) > max_chars:
            if chunk:
                yield " ".join(chunk).strip()
                chunk, size = [], 0
            for i in range(0, len(s), max_chars):
                piece = s[i:i+max_chars].strip()
                if piece:
                    yield piece
            continue

        if size + len(s) + 1 <= max_chars:
            chunk.append(s)
            size += len(s) + 1
        else:
            yield " ".join(chunk).strip()
            chunk = [s]
            size = len(s) + 1

    if chunk:
        yield " ".join(chunk).strip()

def smart_paragraphs(text: str, min_chars: int, max_chars: int = 900) -> Generator[str, None, None]:
    """
    Improved splitter:
    1) blank-line paragraphs
    2) if not enough, each non-empty line
    3) if still not enough, sentence-based chunks
    4) final fallback: hard chunking
    """
    if not text:
        return

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return

    # 1) blank-line paragraphs
    blocks = [re.sub(r"\s+", " ", b).strip() for b in re.split(r"\n\s*\n+", text) if b.strip()]
    good = [b for b in blocks if len(b) >= min_chars]
    if len(good) >= 2:
        for b in good:
            yield b
        return

    # 2) line-based
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.split("\n") if ln.strip()]
    good_lines = [ln for ln in lines if len(ln) >= min_chars]
    if len(good_lines) >= 2:
        for ln in good_lines:
            yield ln
        return

    # 3) sentence-based chunking
    made_any = False
    for chunk in sentence_chunks(text, max_chars=max_chars):
        if len(chunk) >= min_chars:
            made_any = True
            yield chunk
    if made_any:
        return

    # 4) hard chunk fallback
    t = re.sub(r"\s+", " ", text).strip()
    for i in range(0, len(t), max_chars):
        chunk = t[i:i+max_chars].strip()
        if len(chunk) >= min_chars:
            yield chunk

def extract_text_from_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def extract_text_from_pdf(path: str) -> str:
    reader = PdfReader(path)
    parts = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    return "\n\n".join(parts)

def make_cache_key(text: str, voice: str, min_chars: int, max_chars: int) -> str:
    payload = f"{voice}||{min_chars}||{max_chars}||{text}"
    return hashlib.sha256(payload.encode("utf-8", errors="ignore")).hexdigest()

async def generate_mp3(text: str, voice: str, out_path: str) -> None:
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(out_path)

# =========================================================
# Main endpoint
# =========================================================

@app.post("/audiobook")
async def audiobook_zip(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    voice: str = Form("en-US-JennyNeural"),
    min_paragraph_chars: int = Form(10),
    max_paragraph_chars: int = Form(900),
    max_paragraphs: Optional[int] = Form(None),  # 0/None => no limit
):
    start = time.perf_counter()

    if not file.filename:
        raise HTTPException(status_code=400, detail="No file selected.")

    ext = os.path.splitext(file.filename.lower())[1]
    if ext not in (".txt", ".pdf"):
        raise HTTPException(status_code=400, detail="Only .txt and .pdf are supported.")

    workdir = tempfile.mkdtemp(prefix="audiobook_")
    input_path = os.path.join(workdir, "input" + ext)

    try:
        # 1) save upload
        await save_upload_to_disk(file, input_path)

        # 2) extract text
        if ext == ".txt":
            text = extract_text_from_txt(input_path)
        else:
            text = extract_text_from_pdf(input_path)

        text = normalize_for_hash(text)
        if not text:
            raise HTTPException(status_code=400, detail="No extractable text found (PDF may be scanned).")

        # 3) cache key
        cache_key = make_cache_key(text, voice, min_paragraph_chars, max_paragraph_chars)
        cached_zip_path = os.path.join(CACHE_DIR, f"{cache_key}.zip")

        # 4) cache hit
        if os.path.exists(cached_zip_path):
            elapsed = time.perf_counter() - start
            _update_report(True, elapsed, cache_key, file.filename)
            background_tasks.add_task(cleanup_path, workdir)

            base = os.path.splitext(os.path.basename(file.filename))[0]
            return FileResponse(
                cached_zip_path,
                media_type="application/zip",
                filename=f"{base}_audio.zip",
            )

        # 5) cache miss
        limit = None
        if max_paragraphs is not None:
            try:
                mp = int(max_paragraphs)
                if mp > 0:
                    limit = mp
            except ValueError:
                limit = None

        meta = {
            "source_filename": file.filename,
            "voice": voice,
            "min_paragraph_chars": min_paragraph_chars,
            "max_paragraph_chars": max_paragraph_chars,
            "max_paragraphs_effective": limit,
            "cache_key": cache_key,
            "items": []
        }

        tmp_zip_path = os.path.join(workdir, "audio.zip")
        count = 0

        with zipfile.ZipFile(tmp_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for para in smart_paragraphs(text, min_chars=min_paragraph_chars, max_chars=max_paragraph_chars):
                count += 1
                if limit is not None and count > limit:
                    break

                mp3_name = f"{count:04d}.mp3"
                mp3_path = os.path.join(workdir, mp3_name)

                await generate_mp3(para, voice=voice, out_path=mp3_path)

                size = os.path.getsize(mp3_path) if os.path.exists(mp3_path) else 0
                if size < 1000:
                    raise HTTPException(
                        status_code=500,
                        detail="Edge-TTS failed to generate audio (check VPN/network)."
                    )

                z.write(mp3_path, arcname=mp3_name)
                cleanup_path(mp3_path)

                meta["items"].append({
                    "index": count,
                    "filename": mp3_name,
                    "chars": len(para),
                    "preview": para[:120]
                })

            if count == 0:
                raise HTTPException(status_code=400, detail="No segments found. Try min_paragraph_chars=1.")

            # index.json
            index_path = os.path.join(workdir, "index.json")
            with open(index_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
            z.write(index_path, arcname="index.json")
            cleanup_path(index_path)

        # store in cache
        shutil.copy(tmp_zip_path, cached_zip_path)

        elapsed = time.perf_counter() - start
        _update_report(False, elapsed, cache_key, file.filename)

        background_tasks.add_task(cleanup_path, workdir)

        base = os.path.splitext(os.path.basename(file.filename))[0]
        return FileResponse(
            cached_zip_path,
            media_type="application/zip",
            filename=f"{base}_audio.zip",
        )

    except HTTPException:
        background_tasks.add_task(cleanup_path, workdir)
        raise
    except Exception as e:
        background_tasks.add_task(cleanup_path, workdir)
        raise HTTPException(status_code=500, detail=f"Failed: {str(e)}")
