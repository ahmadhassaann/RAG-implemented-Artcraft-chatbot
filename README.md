# ArtCraft Chatbot - Full Project Report

This README now includes a detailed architecture diagram, setup instructions, model choices, performance benchmarks, and known limitations.

## 1. Project Overview

ArtCraft Chatbot is a multi-phase NLP project that evolved into a practical assistant for Craft Stationery World. The system supports text and voice interaction, business-grounded responses, wholesale ordering workflows, persistent conversation state, and retrieval-augmented answering from local documents.

The project is designed to:
- Assist customers with stationery product and wholesale order workflows.
- Answer craft and art questions that are related to paper or stationery materials.
- Enforce business-safe behavior (no made-up pricing/policy claims).
- Support cancellation, status checks, and post-order updates.
- Provide web chat and voice chat interfaces with streaming responses.

## 2. Business Scope

The assistant primarily handles:
- Stationery product queries
- Wholesale pricing and order placement
- Order summary, confirmation, and cancellation
- Status and support guidance
- Paper/stationery-based craft and art guidance

Out-of-scope topics are declined with redirection to relevant products and supported use cases.

## 3. Phase-by-Phase Implementation

### Phase 1: Use Case Definition
Folder: `phase1_Use_Case`
- Defined target users: students, hobby artists, and crafters.
- Defined constraints: business-focused assistance, no payment processing in chat.
- Drafted conversation and example dialogues.

### Phase 2: Language Model Selection
Folder: `phase2_Language_Model_Selection`
- Selected local model family through Ollama.
- Documented benchmark latency and test prompts.
- Established instruction-following baseline.

### Phase 3: Conversation Manager (Core Logic)
Folder: `phase3_Conversation_Manager`
- Implemented state-driven order flow with explicit steps.
- Added robust input validation for name, phone, email, address.
- Added cart management: add/remove/change/confirm items.
- Added cancellation flow with confirmation and order lookup.
- Added session persistence and CRM/email integrations.
- Added safeguards for English-only customer-facing responses.
- Preserved customer data across repeated order attempts in same session.

### Phase 4: Backend API
Folder: `phase4_Backend`
- Implemented FastAPI server.
- Added REST endpoints for health, session, and context tools.
- Added WebSocket endpoints for text chat and voice chat.
- Added streaming token delivery for visible incremental response rendering.

### Phase 5: Frontend
Folder: `phase5_Frontend`
- Implemented single-page chat interface.
- Added text mode and voice mode switching.
- Added WebSocket-based streaming token rendering.
- Added context tool panel support and reconnect handling.

### Phase 6: Voice Implementation
Folder: `phase6_Voice_Implementation`
- Implemented ASR + TTS integration.
- Added voice pipeline for listen -> transcribe -> respond -> synthesize.
- Added server-assisted voice response events and audio playback flow.

### Phase 7: RAG Tools
Folder: `phase7_RAG_Tools`
- Implemented local document ingestion and chunking.
- Implemented Chroma-based retrieval with persistent vector DB.
- Added relevance gating before context injection.
- Added grounded response behavior through prompt construction.
- Refined context format to avoid source/markup leakage in user-visible output.

## 4. Current System Architecture

### 4.1 Detailed Architecture Diagram (Mermaid)

```mermaid
flowchart TD
  U[User<br/>Text or Voice] --> F[Frontend<br/>phase5_Frontend/index.html]
  F -->|WebSocket /ws/chat| B[FastAPI Backend<br/>phase4_Backend/main.py]
  F -->|WebSocket /ws/voice| B

  B --> CM[Conversation Manager<br/>phase3_Conversation_Manager/conversation_manager.py]
  CM --> OF[Order Flow + Validation]
  CM --> CRM[CRM State + SQLite]
  CM --> EMAIL[Email Outbox Artifacts]
  CM --> LLM[Ollama LLM Path]
  CM --> RAGCTX[Optional RAG Context Injection]

  B --> RAG[RAG Engine<br/>phase7_RAG_Tools/vector_rag.py]
  RAG --> VDB[Chroma Vector DB<br/>persistent local store]
  RAG --> DOCS[Local Docs<br/>phase7_RAG_Tools/Docs]

  B --> VOICE[Voice Pipeline<br/>phase6_Voice_Implementation]
  VOICE --> ASR[ASR Transcription]
  VOICE --> TTS[TTS Synthesis]
```

### 4.2 Runtime Flow (Text Diagram)

```text
User (Web Text/Voice)
   |
   v
Frontend (phase5_Frontend/index.html)
   |
   | WebSocket /ws/chat and /ws/voice
   v
FastAPI Backend (phase4_Backend/main.py)
   |
   +--> ConversationManager (phase3_Conversation_Manager/conversation_manager.py)
   |       |
   |       +--> Order Flow + Validation + CRM + Email + Session State
   |       +--> Optional LLM reply path (Ollama)
   |       +--> Optional RAG context attachment
   |
   +--> RAG Engine (phase7_RAG_Tools/vector_rag.py)
   |       +--> Chroma vector DB
   |       +--> Local docs in phase7_RAG_Tools/Docs
   |
   +--> Voice ASR/TTS (phase6_Voice_Implementation)
```

## 5. Key Functional Features

### 5.1 Conversational Order Workflow
- Guided multi-step checkout:
  1. Name
  2. Phone
  3. Email (or no-email)
  4. Address
  5. Item collection and edits
  6. Final confirmation and order placement
- Handles corrections and yes/no conflicts.
- Supports cart summary and edit commands.

### 5.2 Customer Data Persistence
- Customer profile fields (name/phone/email/address) persist across repeated order attempts in the same session.
- Restarting an order can reuse previously collected details.

### 5.3 Cancellation and Status
- Supports cancellation before and after order placement.
- Supports order status retrieval and confirmation state handling.

### 5.4 LLM + RAG Behavior
- LLM path is enabled based on conversation state and intent.
- RAG context is attached only when relevance checks pass.
- Grounding policy discourages hallucinations for business-critical facts.

### 5.5 Craft Guidance
- Supports craft/art queries when related to paper or stationery materials.
- Keeps craft guidance practical and concise.

### 5.6 Streaming UX
- Text responses stream in token chunks over WebSocket.
- Voice responses stream text events and sentence/audio progression.

## 5.7 Model Choices and Performance Benchmarks

### Selected Model (Phase 2 Baseline)
- Model: `llama3.2:3b` (LLaMA 3.2 3B, quantized)
- Runtime: Ollama (local)
- Hardware mode: CPU-only baseline

### Why this model was selected
- Small footprint suitable for local execution.
- Good instruction-following for business chat behavior.
- Acceptable latency for interactive chat during coursework constraints.
- Open and locally runnable without paid API dependence.

### Baseline latency benchmark (Phase 2)

| Test Prompt | Response Time |
|------|--------------|
| What brushes do I need for watercolor painting? | 3.09 seconds |
| What brushes do I need for acrylic painting? | 3.98 seconds |
| What paper do I need for making hand made paper houses? | 4.85 seconds |

These baseline results informed later architecture choices such as streaming responses and optional RAG context gating.

## 6. Backend Interfaces

## 6.1 REST Endpoints
- `GET /` : service status, ASR status, model info
- `GET /app` : serves frontend page
- `GET /tools/context` : datetime/weather helper context
- `POST /session/new` : create session
- `POST /session/reset` : reset session

### 6.2 WebSocket Endpoints
- `/ws/chat` (text chat)
  - Incoming: user messages, optional session init payload
  - Outgoing event types: `session_init`, `start`, `token`, `end`, `reset`, `error`

- `/ws/voice` (voice chat)
  - Incoming: audio bytes (and init payload)
  - Outgoing event types: `session_init`, `status`, `transcription`, `voice_start`, `voice_token`, `sentence`, `voice_end`, `error`

## 7. Data and Persistence

- Session state and order state are stored through CRM layer.
- Local DB in phase3 CRM folder (SQLite).
- Outbox stores generated email artifacts.
- RAG vector store is persisted under Phase 7 data directory.

## 8. Configuration and Environment Variables

Core toggles and runtime values include:
- `ARTCRAFT_OLLAMA_MODEL`
- `ARTCRAFT_USE_LLM`
- `ARTCRAFT_USE_RAG`
- `ARTCRAFT_API_HOST`
- `ARTCRAFT_API_PORT`
- `ARTCRAFT_API_RELOAD`
- `ARTCRAFT_MOONSHINE_MODEL`
- `ARTCRAFT_SERVER_TTS`
- `ARTCRAFT_WEATHER_CITY`

Email-related values:
- `ARTCRAFT_SMTP_HOST`
- `ARTCRAFT_SMTP_PORT`
- `ARTCRAFT_SMTP_USERNAME`
- `ARTCRAFT_SMTP_PASSWORD`
- `ARTCRAFT_SMTP_USE_TLS`
- `ARTCRAFT_SMTP_FROM`
- `ARTCRAFT_CEO_EMAIL`

## 9. Installation and Run Guide

## 9.1 Prerequisites
- Python 3.10+ (recommended: same version as your existing venv)
- Ollama installed locally and model pulled
- Audio drivers and microphone permissions for voice mode

### 9.2 Install Dependencies
From project root:

```powershell
pip install -r requirements.txt
```

(If needed for backend-specific setup)

```powershell
pip install -r phase4_Backend/requirements.txt
```

### 9.3 Run Backend
From project root:

```powershell
python phase4_Backend/main.py
```

Default URL:
- API: `http://127.0.0.1:8000`
- Frontend via backend: `http://127.0.0.1:8000/app`

### 9.4 Frontend Deployment Note
`phase5_Frontend/config.js` supports an optional backend URL override for deployed frontend use.

## 10. Testing and Validation

Project includes focused and regression tests across phases.

Top-level tests include:
- `test_comprehensive_persistent.py`
- `test_persistent_data.py`
- `test_final_validation.py`
- `test_debug_chat_flow.py`
- `test_debug_scenario4.py`

Phase-specific tests include:
- `phase2_Language_Model_Selection/test_model.py`
- `phase3_Conversation_Manager/test_conversation.py`
- `phase3_Conversation_Manager/test_comprehensive_scenarios.py`
- `phase3_Conversation_Manager/test_wholesale_application.py`
- `phase7_RAG_Tools/test_phase7_rag.py`
- `phase7_RAG_Tools/test_vector_db_rag.py`

Run all tests:

```powershell
pytest -q
```

Run selected suite example:

```powershell
pytest phase3_Conversation_Manager/test_comprehensive_scenarios.py -q
```

## 11. Quality and Safety Controls

- Business grounding and no-fabrication constraints in prompts.
- Technical markup/source leakage restrictions in customer-visible replies.
- English-only response constraint for consistency.
- Input validation and conflict handling in multi-step flow.
- Session-safe reset and explicit cancellation behavior.

## 12. Known Limitations

- Business facts depend on local RAG document quality and coverage.
- Voice quality/latency depends on device, ASR model, and runtime resources.
- Full production hardening (auth, rate limiting, observability) can be expanded further.

## 13. Future Enhancements

- Add stronger analytics/monitoring dashboards.
- Add multilingual internal support while preserving configured customer language policy.
- Expand product catalog sync from external ERP/CRM sources.
- Add containerized deployment profile for each environment tier.

## 14. Conclusion

This project demonstrates a complete applied NLP system that combines:
- Intent-aware conversation management
- Controlled LLM usage
- Local RAG grounding
- Real-time streaming UX
- Voice interaction
- Practical business workflows for wholesale stationery operations

It is structured phase-by-phase for academic clarity while also providing a functional end-to-end assistant architecture.
