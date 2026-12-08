# PARALLAX — Evidence-Driven Project Scope Intelligence

**See the scope. Spot the gaps. Align expectations.**

PARALLAX helps freelancers and small web agencies analyze raw client project inquiries, separate **Confirmed** requirements (backed by verbatim source quotes) from **Unclear** and **Missing** scope items, flag subjective/vague descriptors, prioritize unresolved gaps using a transparent `A × (S + E)` heuristic, generate copyable client clarification questions, re-evaluate pasted client replies without auto-confirming assumptions, and produce a **Confirmed-only** Project Brief & Deliverables Checklist.

AI Studio App Reference: https://ai.studio/apps/3351d033-8e7b-4309-acfb-c6f714e3597a

---

## Key Architecture & Invariants

- **Frontend**: React 19 + TypeScript + Vite + Tailwind CSS v4 (`src/`)
- **Backend**: Python FastAPI + Pydantic v2 (`backend/app/main.py`) with a zero-dependency stdlib HTTP parity server (`backend/app/stdlib_server.py`)
- **Unified Production Server**: Express (`server.ts`) serving built static frontend assets (`dist/`), managing the local Python backend process, and proxying `/health`, `/api/*`, `/docs`, `/openapi.json` on port `3000`
- **Two-Pass Verification & Shuffling**:
  - Pass 1 extracts candidate requirements with verbatim substring offsets.
  - Deterministic Python `EvidenceVerifier` validates exact case-insensitive substring & offset containment before Pass 2.
  - Pass 2 evaluates candidates in an independent shuffled order (`random.Random(seed)`) while preserving `slot_id` mapping; disagreements drop to `Unclear`.
- **Conservative Fallback Mode**: When `GEMINI_API_KEY` is unset or Gemini fails/times out/returns invalid JSON, `ConservativeFallbackExtractor` detects vague terms and obvious domain cues but **never marks any requirement as `Confirmed`** (`0` false confirmations).
- **1–3 Priority Heuristic (`Priority = A × (S + E)`)**:
  - `A` = Ambiguity (`1–3`), `S` = Scope Impact (`1–3`), `E` = Relative Effort (`1–3`), total range `2–18`.
  - Heuristic gap-ranking only—never estimates cost, hours, or fixed deadlines.
- **Working Assumptions Isolation**: Logged working assumptions appear under *Working Assumptions* in the Project Brief and never silently promote unresolved requirements to `Confirmed`.

---

## Local Development

### Prerequisites
- Node.js 22+
- Python 3.11+

### Setup & Run
1. Install Node dependencies:
   ```bash
   npm install
   ```
2. Install Python backend dependencies (recommended isolated venv):
   ```bash
   python3 -m venv backend/.venv
   backend/.venv/bin/pip install -r backend/requirements.txt
   ```
3. Configure environment variables (server-side only; never expose keys to `VITE_*`):
   ```bash
   cp .env.example .env.local
   # Set GEMINI_API_KEY=... in .env.local for live Gemini extraction
   ```
4. Start development mode (Vite on port `3000` + automatic Python backend proxy on `127.0.0.1:8010`):
   ```bash
   npm run dev
   ```

---

## Unified Production Build & Container Deployment

### Local Unified Production Run
```bash
npm run build
NODE_ENV=production npm start
```
This runs `node server.ts` on `http://0.0.0.0:3000`, spawning FastAPI (`uvicorn app.main:app` via `backend/.venv` or system Python, falling back to `stdlib_server.py` if needed) on `127.0.0.1:8010` and serving `dist/`.

### Docker Single-Container Deployment
```bash
docker build -t parallax-app .
docker run -p 3000:3000 -e GEMINI_API_KEY=your_server_key parallax-app
```

### API Endpoints
- `GET /health` — Backend readiness & AI configuration state (never exposes API keys)
- `POST /api/v1/analyze` — Analyze raw client request across the 15-slot website catalog
- `POST /api/v1/resolve` — Re-evaluate pasted client reply and/or log a working assumption
- `POST /api/v1/brief` — Generate/sync Confirmed-only Project Brief & Deliverables Checklist

---

## Automated Testing & Golden Dataset Evaluation

- **Backend Pytest Suite** (32 tests covering API routes, classification, evidence verifier, reply resolution, Gemini REST/SDK mock flows, Pass 2 shuffling, and Golden Dataset invariants):
  ```bash
  backend/.venv/bin/pytest backend/tests -v
  ```
- **Zero-Dependency Stdlib Regression Suite** (28 tests):
  ```bash
  python3 backend/tests/run_stdlib_tests.py -v
  ```
- **25-Sample Golden Dataset Evaluation**:
  ```bash
  python3 backend/tests/evaluate_golden_dataset.py
  ```
- **Frontend TypeScript & Build Checks**:
  ```bash
  npm run lint && npm run build
  ```

---

## Documentation & Round 3 Roadmap

- Updated Round 2 Proposal PDF: [`docs/PARALLAX_Proposal_Round2.pdf`](docs/PARALLAX_Proposal_Round2.pdf)
- **Planned Round 3 Improvements** (not yet implemented in MVP):
  1. **Live Gemini Evaluation & Calibration Suite**: Run automated accuracy, latency, and token-budget benchmarking against the 25-sample Golden Dataset using a configured live `GEMINI_API_KEY`.
  2. **Authenticated Multi-Project Persistence & Audit History**: Optional database-backed workspace (PostgreSQL / Firestore) retaining multi-turn client clarification threads, revision diffs, and team sharing.
  3. **Domain-Extensible Slot Schemas & Exportable Client Deliverables**: Support custom non-website project catalogs (mobile apps, SaaS, branding) plus formatted PDF/DOCX Project Brief exports and versioned scope-change tracking.
