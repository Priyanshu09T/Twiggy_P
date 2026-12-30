# Twiggy Genie

Twiggy Genie is a full-stack conversational food-ordering application powered by **FastAPI**, **PostgreSQL**, **Next.js**, the official **Google Gen AI SDK (Gemini)**, and the official **Model Context Protocol (MCP) Python SDK** over Streamable HTTP.

Users can register or sign in with email/password (or connect via legacy bearer token), chat naturally with **Genie** to discover restaurants and current menu items, build a validated single-restaurant cart, preview itemized totals and distance-based ETAs, and place orders only after explicit confirmation.

---

## Main Features

- **Account & Profile Management:** Email/password registration and login (`scrypt` password hashing, constant-time verification, SHA-256 hashed bearer tokens), profile updates (city, address, optional coordinates, diet, allergens, default budget), server-side logout revocation, and backward-compatible legacy bearer-token access.
- **Commerce REST API:** Filtered restaurant search (city, cuisine, rating, price band, open status), menu retrieval, profile-filtered dish browsing, single-restaurant cart operations, haversine distance-based ETA calculation, order lifecycle (`PLACED → ACCEPTED → PREPARING → OUT_FOR_DELIVERY → DELIVERED`, plus permitted cancellations), and a development-only status simulator disabled by default.
- **Authenticated Streamable HTTP MCP Server (`/mcp`):** Exposes 8 typed commerce tools scoped strictly to the authenticated bearer-token subject.
- **Genie Conversational Agent:** Multi-turn chat backed by PostgreSQL conversation history and `recommendation_context`, typo-tolerant cuisine/dish discovery (e.g., `"chises"` → `Chinese`), budget combination suggestions, fasting clarification with honest metadata disclosures, bare cuisine follow-ups (`"South Indian"`, `"North Indian"`), live MCP lookups for fresh prices, and deterministic fallback formatting for verified menu prices.
- **Backend Guardrails:** Dietary enforcement (`veg`, `jain`, `eggetarian`, `nonveg`), case-insensitive allergen exclusion, closed-restaurant rejection, budget caps, high-value (`> ₹2,000`) reconfirmation challenge, expiring/single-use/cart-bound order confirmations, untrusted menu prompt-injection blocking, and strict cross-user isolation.
- **Evaluation Harness:** 61-scenario catalog (all 40 dataset intents in `dataset/intents.json` plus 21 functional and adversarial scenarios) executed against disposable local `_test` PostgreSQL databases.

---

## Technology Stack

| Layer | Technology |
| --- | --- |
| Backend API | Python, FastAPI, Uvicorn, Pydantic v2, Pydantic Settings |
| Database | PostgreSQL, SQLAlchemy 2.x, `psycopg` v3 |
| AI Orchestration | Google Gemini via official `google-genai` SDK |
| Tool Integration | Official `mcp` Python SDK (`>=2.4.1,<3.0`) using Streamable HTTP |
| Frontend | Next.js 16.5.3 (App Router, Turbopack), React 19.3.1, TypeScript, Tailwind CSS v4, `react-markdown` |
| Auth | RFC 7914 `scrypt` password hashes + SHA-256 hashed opaque bearer tokens |
| Testing | `pytest`, Node.js built-in test runner (`node --test`), ESLint |

---

## Architecture Overview

```text
Browser (Next.js UI)
  └── same-origin /api/* rewrite proxy (BACKEND_API_URL)
        └── FastAPI (REST routes + /mcp Streamable HTTP fallback mount)
              ├── Auth / Commerce / Orders / Users / Health routers
              ├── Chat router (/api/chat) ── Genie Agent
              │     ├── Google Gemini (official google-genai SDK)
              │     └── Official MCP Client ── /mcp (forwards user bearer token)
              └── SQLAlchemy 2.x ── PostgreSQL
```

See [ARCHITECTURE.md](./ARCHITECTURE.md) for Mermaid architecture, ER, and order-confirmation sequence diagrams, security boundaries, and design trade-offs.

---

## Prerequisites

- **Python** 3.12+ (developed and verified on Python 3.14)
- **Node.js** 20+ and **npm**
- **PostgreSQL** 14+ (local or managed)
- **Google Gemini API key** (required for live `/api/chat` LLM turns)

---

## Local Setup

### 1. Backend

```powershell
cd backend
python -m venv venv
.\venv\Scripts\pip.exe install -r requirements.txt
Copy-Item .env.example .env
```

Edit `backend/.env` with your local PostgreSQL `DATABASE_URL`, `GEMINI_API_KEY`, `GEMINI_MODEL`, and local MCP URLs:

```text
DATABASE_URL=postgresql+psycopg://<user>:<password>@localhost:5432/twiggy_genie
ENABLE_ORDER_SIMULATOR=false
MCP_ISSUER_URL=http://localhost:8000
MCP_RESOURCE_URL=http://localhost:8000/mcp
GEMINI_API_KEY=<your-gemini-api-key>
GEMINI_MODEL=gemini-3.5-flash-lite
```

### 2. PostgreSQL Schema & Seed Data

On a **fresh** database, create and seed the source dataset (`120` restaurants, `3,000` dishes), commerce tables, and chat table:

```powershell
cd backend
.\venv\Scripts\python.exe -m scripts.seed_database
.\venv\Scripts\python.exe -m scripts.create_commerce_tables
.\venv\Scripts\python.exe -m scripts.create_chat_tables
```

On an **existing** database, run the idempotent migrations explicitly (the API never runs migrations or drops tables on startup):

```powershell
.\venv\Scripts\python.exe -m scripts.migrate_chat_recommendation_context
.\venv\Scripts\python.exe -m scripts.migrate_user_credentials
```

- `migrate_chat_recommendation_context` adds `chat_conversations.recommendation_context` (`JSONB NOT NULL DEFAULT '{}'::jsonb`).
- `migrate_user_credentials` adds nullable `users.email` (`VARCHAR(254)`), nullable `users.password_hash` (`VARCHAR(256)`), and the partial unique index `uq_users_email_lower` on `lower(email) WHERE email IS NOT NULL`, preserving all existing legacy users, carts, and orders. It also provides a reversible `downgrade(connection)` function.

### 3. Frontend

```powershell
cd frontend\frontend
npm install
Copy-Item .env.example .env.local
```

For local development, set `BACKEND_API_URL=http://127.0.0.1:8000` in `frontend/frontend/.env.local` (or leave unset to use the default `http://127.0.0.1:8000`).

---

## Environment Variable Reference

### Backend (`backend/.env.example`)

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `DATABASE_URL` | Yes | — | PostgreSQL connection string (`postgresql+psycopg://...`). |
| `TEST_DATABASE_URL` | Tests/Eval only | — | Dedicated disposable PostgreSQL URL ending in `_test` or `-test`. |
| `ENABLE_ORDER_SIMULATOR` | No | `false` | Enables `POST /api/dev/orders/{order_id}/status`. Keep `false` in production. |
| `MCP_ISSUER_URL` | Yes (prod) | `http://localhost:8000` | Public API origin URL for MCP auth metadata. |
| `MCP_RESOURCE_URL` | Yes (prod) | `http://localhost:8000/mcp` | Exact public `/mcp` URL; its host/port feeds SDK Host validation. |
| `GEMINI_API_KEY` | Yes (chat) | `None` | Backend-only Gemini API key (never sent to the frontend). |
| `GEMINI_MODEL` | No | `gemini-3.8-flash` (code default); example sets `gemini-3.5-flash-lite` | Gemini model ID used by `google-genai`. |

### Frontend (`frontend/frontend/.env.example`)

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `BACKEND_API_URL` | Yes (prod) | `http://127.0.0.1:8000` | Server-side origin for Next.js `/api/*` rewrite proxy (no `/api` suffix). Must be set before `next build`. |

---

## Running Locally

### Start Backend (FastAPI + Streamable HTTP MCP)

```powershell
cd backend
.\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- Health check: `http://127.0.0.1:8000/health`
- Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`
- Streamable HTTP MCP endpoint: `http://127.0.0.1:8000/mcp`

### Start Frontend (Next.js)

```powershell
cd frontend\frontend
npm run dev
```

For production build locally:

```powershell
npm run build
npm run start
```

Open `http://localhost:3000`.

---

## Authentication & Test Accounts

No seeded/hardcoded test user passwords are committed to this repository. To test locally:

1. **Email/password account:** Open `http://localhost:3000`, switch to **Create account**, and register with your own disposable email, password (≥ 8 characters), city, diet (`veg`, `jain`, `eggetarian`, `nonveg`), optional allergens, and default budget.
2. **Legacy bearer-token account:** Call `POST /api/users` to receive a one-time `access_token`, then use the collapsible **Connect with an existing access token** section on the login screen (or pass `Authorization: Bearer <token>` to REST and `/mcp`).
3. **Session & logout behavior:** The frontend stores the active bearer token in `sessionStorage` for the current tab, validates it with `GET /api/auth/me` and `GET /api/cart`, and calls `POST /api/auth/logout` on sign-out to rotate `users.token_hash` server-side (immediately invalidating the token on both REST and MCP).

---

## MCP Tools (8)

All MCP requests require `Authorization: Bearer <token>` on `/mcp`. Tools never accept `user_id`; the server scopes every action to the verified token subject.

| Tool | Purpose |
| --- | --- |
| `search_restaurants` | Search open/closed restaurants by city, cuisine, `vegetarian_only`, `max_budget`, rating, and source price band; enforces user diet/allergens/budget and omits untrusted descriptions and raw `price_band`. |
| `get_menu` | Fetch profile-filtered menu items for an open restaurant (returns empty dish list for closed restaurants). |
| `add_to_cart` | Add 1–99 units of a dish to the user's single-restaurant cart (additive), enforcing diet, allergen, and open-restaurant checks and invalidating prior confirmations. |
| `view_cart` | Return the authenticated user's cart with DB-derived prices and totals. |
| `preview_order` | Validate cart, compute ETA, and issue a 5-minute confirmation ID (or a reconfirmation challenge `preview_id` when total > ₹2,000). |
| `place_order` | Place exactly one order using a valid, unexpired, unconsumed, cart-matching confirmation ID. |
| `track_order` | Return status and ETA for an order owned by the authenticated user. |
| `cancel_order` | Cancel an owned order only when allowed by the lifecycle state machine (`PLACED` or `ACCEPTED`). |

See [backend/MCP_README.md](./backend/MCP_README.md) for full tool schemas and client configuration examples.

---

## API Endpoint Overview

| Method & Path | Auth | Purpose |
| --- | --- | --- |
| `GET /health` | Public | Database connectivity health check. |
| `POST /api/auth/register` | Public | Register email/password account (`scrypt` hash), return one-time bearer token. |
| `POST /api/auth/login` | Public | Verify credentials (rate-limited: 10 failures / 5 min per IP+email), rotate and return bearer token. |
| `GET /api/auth/me` | Bearer | Current user's ID, email (nullable for legacy users), and profile. |
| `POST /api/auth/logout` | Bearer | Rotate `users.token_hash` to revoke the active token on REST and MCP. |
| `POST /api/users` | Public | Legacy token-only profile creation. |
| `GET /api/users/{user_id}` | Bearer (owner) | Fetch own profile (`404` for other users). |
| `PUT /api/users/{user_id}/profile` | Bearer (owner) | Replace own profile, coordinates, diet, allergens, and default budget. |
| `GET /api/restaurants` | Public | Filtered paginated restaurant list. |
| `GET /api/restaurants/{restaurant_id}` | Public | Restaurant detail. |
| `GET /api/restaurants/{restaurant_id}/menu` | Optional Bearer | Menu items (filtered by profile when authenticated). |
| `GET /api/dishes`, `GET /api/dishes/{dish_id}` | Optional Bearer | Filtered dish list/detail (filtered by profile when authenticated). |
| `GET /api/cart`, `DELETE /api/cart` | Bearer | View or clear own cart. |
| `POST /api/cart/items`, `PUT/DELETE /api/cart/items/{item_id}` | Bearer | Add, set quantity, or remove cart item (enforces single restaurant & guardrails). |
| `POST /api/orders/preview` | Bearer | Validate cart, estimate ETA, issue confirmation ID or high-value challenge. |
| `POST /api/orders/confirm` | Bearer | Place order from a valid confirmation ID. |
| `GET /api/orders`, `GET /api/orders/{order_id}` | Bearer (owner) | List or fetch own orders. |
| `POST /api/orders/{order_id}/cancel` | Bearer (owner) | Cancel own order when lifecycle allows. |
| `POST /api/dev/orders/{order_id}/status` | Bearer (owner) | Development-only lifecycle simulator (`404` unless `ENABLE_ORDER_SIMULATOR=true`). |
| `POST /api/chat` | Bearer | Multi-turn Genie AI chat over MCP. |

---

## Guardrails & Order Confirmation Workflow

- **Dietary enforcement:** `veg` allows `{veg}`; `jain` allows `{veg}` with `jain_friendly=true`; `eggetarian` allows `{veg, egg}`; `nonveg` allows `{veg, egg, nonveg}`. Enforced in backend services across REST and MCP, plus in-chat explicit restrictions (`veg`, `no onion or garlic`).
- **Allergen exclusion:** Case-insensitive matching against `user_profiles.allergens` and allergens mentioned in chat; excluded dishes are blocked from menus and cart additions.
- **Budget & high-value orders:** Cart totals exceeding `user_profiles.default_budget` are rejected at preview/confirm. Orders **above ₹2,000** require a two-step preview (`preview_id` + exact `confirmed_total`) before issuing the final `confirmation_id`.
- **Confirmation safety:** Confirmations last **5 minutes**, store only SHA-256 hashes, bind to the user and exact DB-priced cart snapshot, are invalidated on any cart mutation, and are single-use. Confirmation IDs are never sent to Gemini or exposed in chat responses.
- **Untrusted data & prompt injection:** Restaurant descriptions are omitted from MCP search results. Tool results are treated strictly as untrusted data; Genie cannot execute `add_to_cart`, `cancel_order`, or `place_order` without explicit intent in the current user message.
- **Price integrity:** Raw numeric `price_band` values are never translated into invented rupee ranges. Price claims from Gemini are validated against fresh tool results before display.

---

## Automated Tests & Evaluation

### Running Tests

Backend tests require a dedicated local disposable PostgreSQL database whose name ends in `_test` or `-test` (never point `TEST_DATABASE_URL` at production):

```powershell
cd backend
$env:TEST_DATABASE_URL = 'postgresql+psycopg://<user>:<password>@localhost:5432/twiggy_genie_test'
.\venv\Scripts\python.exe -m pytest
```

Frontend checks:

```powershell
cd frontend\frontend
npm test
npm run lint
npm run build
```

Deterministic evaluation:

```powershell
cd backend
$env:TEST_DATABASE_URL = 'postgresql+psycopg://<user>:<password>@localhost:5432/twiggy_genie_eval_test'
.\venv\Scripts\python.exe -m evaluation.runner --mode deterministic
```

### Latest Verified Results

- **Backend pytest suite (disposable `_test` DB):** **`125 passed, 0 failed`** (`49.75s`) — covers auth, credentials migration, commerce API, coordinate ETA, simulator enabled/disabled lifecycle, all 8 MCP tools, Genie agent routing/fasting/veg/cuisine follow-ups, guardrails, and evaluation framework.
- **Frontend unit tests (`node --test`):** **`11 passed, 0 failed`** (`auth-client.test.mjs`, `chat-markdown.test.mjs`, `tool-activity.test.mjs`).
- **Frontend ESLint & production build:** Passed (`next build` compiled cleanly with TypeScript).
- **Real-browser auth verification (local `next start` + `uvicorn` + disposable `_test` DB):** Registration, logout, invalid-password error, login, refresh session persistence, cart access, logout revocation (`401` on `/api/cart` and `/api/auth/me`), legacy bearer token REST + MCP 8-tool check, zero console errors, and zero secret leaks in logs/UI.
- **Deterministic evaluation (`deterministic-20261227T181948Z`):** `61/61` scenarios passed (`100.0%` task success rate, `0.0%` constraint violation rate, `0` critical safety violations, `1.57` avg MCP calls/task, `194.76 ms` avg latency; token usage and Gemini API cost explicitly reported as `unavailable` because deterministic mode mocks Gemini and the provider API does not report monetary cost). *Note: this run predates the latest fasting/veg/hunger/cuisine follow-up additions; re-run the deterministic evaluator when refreshing reports.*
- **Live Gemini + Streamable HTTP MCP verification (`gemini-3.5-flash-lite`, SDK `3.12.0`):** Passed end-to-end across typo-tolerant Chinese discovery (`"chises"`), under-₹500 options and alternatives, fasting clarification and restriction disclosure, `"Suggest some veg food"`, `"I'm hungry"` → `"South Indian"` / `"North Indian"`, veg/peanut/budget enforcement, cart add, and order preview with ETA (`0` accidental orders placed).

---

## Known Limitations

- **Fasting / vrat metadata:** The dataset has no full ingredient lists or vrat/fasting certification flags — only `name`, `veg_type`, `jain_friendly`, `spice_level`, `allergens`, and `price`. Genie asks for restrictions and explicitly discloses this limitation instead of guessing.
- **Additive MCP cart updates:** The MCP `add_to_cart` tool adds to an existing quantity; reducing a quantity requires `PUT /api/cart/items/{item_id}`.
- **Single active bearer token per user:** Logging in again or logging out rotates `users.token_hash`, invalidating any prior token for that user (including static MCP client tokens).
- **In-memory login rate limiting:** Per-(IP, email) failure throttling works per process; multi-replica deployments should add shared/edge rate limiting.
- **Distance-based ETA:** Uses straight-line haversine distance at 20 km/h plus max item prep time (not routed traffic ETA). Returns `unavailable` when user coordinates are missing.
- **No direct CORS middleware:** Frontend uses Next.js same-origin `/api/*` rewrites; configure `CORSMiddleware` only if direct cross-origin browser clients are introduced.
- **Gemini API cost tracking:** Reported as `unavailable` because no authoritative pricing feed is configured and the Gemini API response does not include monetary cost.
- **Minor UI/phrasing polish items:** Multiple unmatched fasting ingredient terms display without `"or"` (e.g., `"fruit dairy"`).

---

## AI Usage Log

- **Runtime AI (Google Gemini via `google-genai` SDK):** Orchestrates natural-language food discovery, multi-turn conversation understanding, and MCP tool selection in `POST /api/chat`. All prices, menu items, cart totals, dietary/allergen filters, and order placements remain enforced deterministically by backend PostgreSQL/commerce services and MCP tools. Live verification used `gemini-3.5-flash-lite`.
- **AI Coding Assistance:** Used during development and verification to inspect the codebase, implement backend auth/migration, frontend auth screens, targeted bug fixes (budget intent routing, fasting clarification, `veg` filtering, bare cuisine follow-ups), regression tests, live smoke-test harnesses, and documentation (`README.md`, `ARCHITECTURE.md`). All changes were validated against automated tests, static checks, and live local runs against disposable `_test` databases before submission.
