# AI Venture Studio

A multi-agent startup evaluation system. Submit a pitch; 8 specialized
AI agents analyze it across market, customer, technical, and investor
dimensions in two parallel stages; a final VC agent delivers the final
investment verdict.

Built with **Python · LangGraph · ChromaDB · Groq API (`openai/gpt-oss-120b`) · Tavily Search · Streamlit**

---

## Architecture

```
START
  → pitch_refiner                                          [sequential]
  → [market_intelligence, problem_validator,
     technical_feasibility]                                [PARALLEL — Stage 1]
  → [accelerator_fit, user_personas, devils_advocate]      [PARALLEL — Stage 2]
  → vc_final_call                                          [sequential]
  → END
```

| Agent | Role |
|---|---|
| Pitch Refiner | Sharpens raw idea → core insight, target customer, one-liner |
| Market Intelligence | Live web search → TAM/SAM/SOM, competitors, CAGR |
| Problem Validator | Reddit/forum evidence → problem severity, willingness to pay |
| Technical Feasibility | CTO lens → buildability score, timeline, team size |
| Accelerator Fit | RAG-grounded → YC/Sequoia/a16z fit score |
| User Personas ×3 | Early adopter, mainstream user, enterprise buyer reactions |
| Devil's Advocate | Adversarial → regulatory risk, incumbent threats, failure modes |
| VC Final Call | Synthesizes all 7 → Pass / Watch / Invest / Lead verdict |

**Key numbers:** 8 agent nodes · 51 structured output fields · 4-verdict taxonomy · 128-document ChromaDB knowledge base · 2 parallel execution stages

---

## What makes this technically interesting

- **Pre-Retrieval Injection** — decoupled Tavily search from the Groq generation to eliminate vendor lock-in and avoid server-side grounding black boxes
- **Semantic pitch caching** — ChromaDB embedding similarity check before web search; reuses prior market analyses for semantically similar pitches
- **RAG-grounded accelerator judgment** — 128 curated YC/Sequoia/a16z documents retrieved before LLM call, not hallucinated
- **Retry-then-degrade policy with Concurrency Control** — uses Token Buckets and Semaphores to safely parallelize 8 agents while strictly adhering to API limits

---

## Project structure

```
ai-venture-studio/
├── .env                   ← GROQ_API_KEY, TAVILY_API_KEY (gitignored)
├── .env.example           ← template (safe to commit)
├── .gitignore
├── .dockerignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── config.py              ← model name, retry policy, agent metadata
├── README.md
├── src/
│   ├── __init__.py
│   ├── state.py           ← LangGraph TypedDict state schema
│   ├── agents.py          ← all 8 agent node functions using Groq API
│   ├── tools.py           ← Tavily web search decoupling
│   ├── rag.py             ← ChromaDB: 128-doc knowledge base + pitch cache
│   └── graph.py           ← StateGraph wiring (the parallel topology)
└── app.py                 ← Streamlit UI with live progress
```

---

## Local setup (without Docker)

```bash
git clone https://github.com/YOUR_USERNAME/ai-venture-studio.git
cd ai-venture-studio

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Open .env and set:
# GROQ_API_KEY=gsk_your_groq_key
# TAVILY_API_KEY=tvly-your_tavily_key
```

**Sanity-check graph topology (no API cost):**
```bash
python -m src.graph
```

**Run the app:**
```bash
streamlit run app.py
```
Open `http://localhost:8501`. On first run, ChromaDB seeds itself with the 128-document knowledge base automatically.

---

## Docker (local)

```bash
cp .env.example .env      # add your real GROQ_API_KEY and TAVILY_API_KEY

docker compose up --build  # first run; subsequent runs: docker compose up
```

Open `http://localhost:8501`

The ChromaDB data persists in a named Docker volume (`chroma_data`) — it survives container restarts and rebuilds. To wipe it: `docker compose down -v`

---

## Deploying to the cloud

### Option A — Streamlit Community Cloud (free, fastest)

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub
2. Click **Create app** → select repository `SatyamS100/AI-cofounder`, branch `main`, main file `app.py`
3. Open **Advanced settings → Secrets** and add:
   ```toml
   GROQ_API_KEY = "gsk_your_groq_key"
   TAVILY_API_KEY = "tvly-your_tavily_key"
   ```
4. Click **Deploy** — you get a live public `https://*.streamlit.app` URL

### Option B — Hugging Face Spaces (free, Docker, 16 GB RAM)

1. Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces) with **Docker** SDK
2. Push this repo to the Space (or connect via GitHub Actions)
3. In **Settings → Variables and secrets**, add:
   - `GROQ_API_KEY`
   - `TAVILY_API_KEY`
   - Variable `PORT` = `7860`
4. The Space builds the Dockerfile automatically and serves a live HTTPS URL

### Option C — Railway

1. Go to [railway.app](https://railway.app) → New Project → Deploy from GitHub repo (`SatyamS100/AI-cofounder`)
2. Railway auto-detects the Dockerfile and injects `$PORT` automatically
3. Add environment variables: `GROQ_API_KEY` and `TAVILY_API_KEY`
4. Railway gives you a public HTTPS URL

Volume persistence on Railway: add a Railway Volume mounted at `/app/chroma_db`

### Option D — Render

1. Go to [render.com](https://render.com) → New → Web Service → connect `SatyamS100/AI-cofounder`
2. Runtime: Docker (auto-detected from Dockerfile; reads `$PORT` automatically)
3. Add env vars: `GROQ_API_KEY` and `TAVILY_API_KEY`
4. For ChromaDB persistence: add a Render Disk mounted at `/app/chroma_db`

### Option E — Google Cloud Run

```bash
gcloud builds submit --tag gcr.io/YOUR_PROJECT/ai-venture-studio
gcloud run deploy ai-venture-studio \
  --image gcr.io/YOUR_PROJECT/ai-venture-studio \
  --platform managed \
  --port 8501 \
  --set-env-vars GROQ_API_KEY=gsk_your_key,TAVILY_API_KEY=tvly-your_key \
  --allow-unauthenticated
```

Note: Cloud Run is stateless — ChromaDB will reseed on every cold start. For persistent ChromaDB on GCP, mount a Cloud Filestore volume or switch the ChromaDB client to a managed vector DB.

---

## Pushing to GitHub

```bash
# From inside the project directory
git init
git add .
git commit -m "Initial commit: AI Venture Studio"

# Create a new repo on github.com (no README, no .gitignore — you already have both)
git remote add origin https://github.com/YOUR_USERNAME/ai-venture-studio.git
git branch -M main
git push -u origin main
```

Your `.gitignore` already excludes `.env` and `chroma_db/` so your API key and local DB are never committed.

---

## Demo tip

To show the semantic cache working live in an interview:

1. Submit any startup pitch → full run with web search (~25-35s)
2. Submit a slightly different version of the same pitch (different wording, same market)
3. Market Intelligence card shows "⚡ Reused market analysis from a similar pitch analyzed X minutes ago" — zero web search, ~10s total runtime

This visually demonstrates the embedding similarity cache working in real time.
