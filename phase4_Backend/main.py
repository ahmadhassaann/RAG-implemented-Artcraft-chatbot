import asyncio
import json
import os
import sys
import tempfile
import uuid
from contextlib import asynccontextmanager
from typing import Dict

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

try:
    import ollama
except ImportError:  
    ollama = None


BASE_DIR = os.path.dirname(__file__)
PHASE3_DIR = os.path.join(BASE_DIR, "..", "phase3_Conversation_Manager")
PHASE5_DIR = os.path.join(BASE_DIR, "..", "phase5_Frontend")
PHASE6_DIR = os.path.join(BASE_DIR, "..", "phase6_Voice_Implementation")

if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)
if PHASE3_DIR not in sys.path:
    sys.path.append(PHASE3_DIR)
if PHASE6_DIR not in sys.path:
    sys.path.append(PHASE6_DIR)

from conversation_manager import ConversationManager
from asr import DEVICE as ASR_DEVICE, get_asr_status, preload_asr, transcribe_file
from tts import text_to_speech_stream
from context_tools import get_datetime_weather_snapshot
from integrations.calc_client import evaluate as calc_evaluate
from integrations.calendar_client import get_today_events as get_calendar_today
from integrations.email_client import send_email as send_email_via_integration
from integrations.db_helper import save_events as db_save_events


asr_warmup_task = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global asr_warmup_task
    if asr_warmup_task is None:
        asr_warmup_task = asyncio.create_task(asyncio.to_thread(preload_asr))
    try:
        yield
    finally:
        if asr_warmup_task and not asr_warmup_task.done():
            asr_warmup_task.cancel()


app = FastAPI(title="ArtCraft Chatbot API", lifespan=lifespan)
sessions: Dict[str, ConversationManager] = {}

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

async def stream_text_reply(websocket: WebSocket, reply: str, chunk_size: int = 20):
    await websocket.send_text(json.dumps({"type": "start", "message": ""}))
    for index in range(0, len(reply), chunk_size):
        chunk = reply[index:index + chunk_size]
        await websocket.send_text(json.dumps({"type": "token", "message": chunk}))
        await asyncio.sleep(0.05)
    await websocket.send_text(json.dumps({"type": "end", "message": ""}))


async def send_voice_status(websocket: WebSocket, message: str):
    await websocket.send_text(json.dumps({"type": "status", "message": message}))


async def stream_voice_reply_text(websocket: WebSocket, reply: str, chunk_size: int = 20):
    await websocket.send_text(json.dumps({"type": "voice_start", "message": ""}))
    for index in range(0, len(reply), chunk_size):
        chunk = reply[index:index + chunk_size]
        await websocket.send_text(json.dumps({"type": "voice_token", "message": chunk}))
        await asyncio.sleep(0.05)


def should_stream_llm(manager: ConversationManager, user_input: str) -> bool:
    return manager.should_use_llm(user_input)


def get_session_manager(session_id: str) -> ConversationManager:
    if session_id not in sessions:
        sessions[session_id] = ConversationManager(session_id=session_id)
    return sessions[session_id]


@app.get("/")
def home():
    return {
        "status": "ArtCraft Chatbot is running!",
        "asr_device": ASR_DEVICE,
        "asr_status": get_asr_status(),
        "ollama_available": ollama is not None,
        "default_model": os.getenv("ARTCRAFT_OLLAMA_MODEL", "llama3.2:3b"),
        "moonshine_model": os.getenv("ARTCRAFT_MOONSHINE_MODEL", "small-streaming"),
    }


@app.get("/app")
def app_ui():
    return FileResponse(os.path.join(PHASE5_DIR, "index.html"))


@app.get("/tools/context")
def tools_context(city: str | None = None):
    return get_datetime_weather_snapshot(city=city)


@app.get("/api/calc")
def api_calc(expr: str | None = None):
    if not expr:
        return {"ok": False, "error": "missing expr parameter"}
    result = calc_evaluate(expr)
    return result


@app.get("/api/calendar/today")
def api_calendar_today():
    payload = get_calendar_today()
    # Attempt to persist into DB if events present
    try:
        if payload.get("events"):
            db_save_events(payload.get("date"), payload.get("events"))
    except Exception:
        pass
    return payload


@app.post("/api/email/send")
def api_email_send(payload: dict):
    subject = payload.get("subject", "No subject")
    body = payload.get("body", "")
    recipient = payload.get("recipient")
    from_addr = payload.get("from")
    if not recipient:
        return {"ok": False, "error": "recipient required"}
    result = send_email_via_integration(subject, body, recipient, from_addr)
    return result


@app.post("/session/new")
def new_session(session_id: str):
    sessions[session_id] = ConversationManager()
    return {"message": f"Session {session_id} created"}


@app.post("/session/reset")
def reset_session(session_id: str):
    manager = get_session_manager(session_id)
    manager.reset()
    return {"message": f"Session {session_id} reset"}


@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    await websocket.accept()
    session_id = None

    async def process_user_input(manager: ConversationManager, user_input: str) -> None:
        if not user_input:
            await websocket.send_text(json.dumps({"type": "error", "message": "Empty message received."}))
            return

        if user_input.lower() == "/reset":
            manager.reset()
            await websocket.send_text(json.dumps({"type": "reset", "message": "Conversation reset!"}))
            return

        if not should_stream_llm(manager, user_input):
            reply = manager.chat(user_input)
            await stream_text_reply(websocket, reply)
            return

        await websocket.send_text(json.dumps({"type": "start", "message": ""}))
        full_reply = ""

        try:
            stream = ollama.chat(
                model=manager.model_name,
                messages=manager.build_messages(user_input),
                stream=True,
            )

            for chunk in stream:
                token = chunk["message"]["content"]
                full_reply += token
                await websocket.send_text(json.dumps({"type": "token", "message": token}))
                await asyncio.sleep(0.03)
        except Exception as exc:
            print(f"Ollama streaming failed, using fallback: {exc}")
            full_reply = manager.fallback_reply(user_input)
            for index in range(0, len(full_reply), 20):
                token = full_reply[index:index + 20]
                await websocket.send_text(json.dumps({"type": "token", "message": token}))
                await asyncio.sleep(0.05)

        manager.add_message("user", user_input)
        manager.add_message("assistant", full_reply)
        await websocket.send_text(json.dumps({"type": "end", "message": ""}))
    
    try:
        # First frame may already include a real user message. Process it too.
        init_data = await websocket.receive_text()
        try:
            init_payload = json.loads(init_data)
        except json.JSONDecodeError:
            init_payload = {"message": init_data}

        session_id = init_payload.get("session_id") or f"ws-{uuid.uuid4().hex[:10]}"
        manager = get_session_manager(session_id)

        await websocket.send_text(json.dumps({
            "type": "session_init",
            "session_id": session_id,
            "message": "Session initialized"
        }))

        first_message = str(init_payload.get("message", "")).strip()
        if first_message:
            await process_user_input(manager, first_message)

        while True:
            data = await websocket.receive_text()
            try:
                payload = json.loads(data)
                user_input = str(payload.get("message", "")).strip()
            except json.JSONDecodeError:
                user_input = data.strip()
            await process_user_input(manager, user_input)

    except WebSocketDisconnect:
        print(f"Text user disconnected from session {session_id}")
    except Exception as exc:
        print(f"WebSocket error: {exc}")
        try:
            await websocket.send_text(json.dumps({"type": "error", "message": f"Server error: {str(exc)}"}))
        except Exception:
            pass


@app.websocket("/ws/voice")
async def websocket_voice(websocket: WebSocket):
    await websocket.accept()
    session_id = None

    try:
        # First frame can be either init payload or first audio packet.
        first_frame = await websocket.receive()
        pending_audio_bytes = None

        if first_frame.get("bytes") is not None:
            init_data = first_frame["bytes"]
        elif first_frame.get("text") is not None:
            init_data = first_frame["text"].encode("utf-8")
        else:
            init_data = b""

        try:
            # Try to parse as JSON for session_id
            init_json = json.loads(init_data.decode('utf-8'))
            session_id = init_json.get("session_id") or f"voice-{uuid.uuid4().hex[:10]}"
            manager = get_session_manager(session_id)
            await websocket.send_text(json.dumps({
                "type": "session_init",
                "session_id": session_id,
                "message": "Voice session initialized"
            }))
        except (json.JSONDecodeError, UnicodeDecodeError):
            # If not JSON, use it as the first audio chunk.
            session_id = f"voice-{uuid.uuid4().hex[:10]}"
            manager = get_session_manager(session_id)
            pending_audio_bytes = init_data

        while True:
            if pending_audio_bytes is not None:
                audio_bytes = pending_audio_bytes
                pending_audio_bytes = None
            else:
                audio_bytes = await websocket.receive_bytes()

            await send_voice_status(websocket, "Preparing voice engine...")

            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
                temp_file.write(audio_bytes)
                temp_path = temp_file.name

            try:
                await send_voice_status(websocket, "Transcribing...")
                user_text = await asyncio.to_thread(transcribe_file, temp_path)
            finally:
                if os.path.exists(temp_path):
                    os.unlink(temp_path)

            if not user_text:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": "I could not hear anything clearly. Please try again."
                }))
                continue

            await websocket.send_text(json.dumps({"type": "transcription", "text": user_text}))
            await send_voice_status(websocket, "Generating response...")

            try:
                reply = await asyncio.to_thread(manager.chat, user_text)
                await stream_voice_reply_text(websocket, reply)
                segments = await asyncio.to_thread(lambda: list(text_to_speech_stream(reply)))
                for reply_audio, sentence in segments:
                    await websocket.send_text(json.dumps({
                        "type": "sentence",
                        "text": sentence,
                        "audio": reply_audio is not None,
                    }))
                    if reply_audio is not None:
                        await websocket.send_bytes(reply_audio)
                await websocket.send_text(json.dumps({"type": "voice_end", "text": ""}))
            except Exception:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": "Voice reply generation failed. Please try again."
                }))

    except asyncio.CancelledError:
        print(f"Voice task cancelled for session {session_id}")
    except WebSocketDisconnect:
        print(f"Voice user disconnected from session {session_id}")
    except Exception as exc:
        print(f"Voice WebSocket error: {exc}")
        try:
            await websocket.send_text(json.dumps({"type": "error", "message": f"Voice error: {str(exc)}"}))
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "phase4_Backend.main:app",
        host=os.getenv("ARTCRAFT_API_HOST", "127.0.0.1"),
        port=int(os.getenv("ARTCRAFT_API_PORT", "8000")),
        reload=os.getenv("ARTCRAFT_API_RELOAD", "0") == "1",
    )
