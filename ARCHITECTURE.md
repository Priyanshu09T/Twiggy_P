# Twiggy Genie – Architecture

This document reflects the actual repository implementation as the source of truth.

---

## 1. System Architecture

```mermaid
flowchart LR
    User["User Browser"] --> Next["Next.js 16 Frontend\n(React 19, App Router)"]
    Next -->|"/api/* rewrite proxy\n(BACKEND_API_URL)"| FastAPI["FastAPI Backend\n(app/main.py)"]

    FastAPI --> Health["/health"]
    FastAPI --> Auth["/api/auth/*\n(register, login, me, logout)"]
    FastAPI --> Users["/api/users/*\n(legacy create, profile)"]
    FastAPI --> Catalog["/api/restaurants, /api/dishes"]
    FastAPI --> Cart["/api/cart/*"]
    FastAPI --> Orders["/api/orders/*\n(+ /api/dev/orders/* if enabled)"]
    FastAPI --> Chat["/api/chat\n(Genie Agent)"]
    FastAPI --> MCP["/mcp\n(Official MCP SDK\nStreamable HTTP)"]

    Chat --> Gemini["Google Gemini\n(official google-genai SDK)"]
    Chat -->|"Streamable HTTP MCP Client\n(forwards user Bearer token)"| MCP
    MCP --> AuthSvc["DatabaseTokenVerifier\n(users.token_hash)"]
    MCP --> Commerce["Commerce Services & Endpoints\n(commerce_service.py)"]
    Auth --> DB[("PostgreSQL\n(SQLAlchemy 2.x + psycopg3)")]
    Users --> DB
    Catalog --> DB
    Cart --> DB
    Orders --> DB
    Commerce --> DB
    Chat --> DB
```

**Request path summary:**
1. Browser interacts with the Next.js frontend and never receives `GEMINI_API_KEY`, `DATABASE_URL`, or MCP confirmation IDs.
2. Next.js proxies all `/api/*` requests server-side to `BACKEND_API_URL` (default `http://127.0.0.1:8000` in dev; configured before `next build` in production).
3. FastAPI mounts all REST routers first and mounts the official MCP SDK Streamable HTTP app (`mcp_http_app`) as the fallback at `/` (serving `/mcp`), managed by FastAPI's `lifespan` context.
4. `POST /api/chat` runs `genie_agent.process_chat_turn()`, discovers MCP tools at runtime, calls Gemini with converted JSON Schemas, and executes every commerce action exclusively through the authenticated `/mcp` endpoint using the caller's own bearer token.

---

## 2. Authentication & Per-User Bearer-Token Flow

```mermaid
sequenceDiagram
    participant B as Browser / Client
    participant N as Next.js Proxy
    participant A as FastAPI /api/auth
    participant M as /mcp (DatabaseTokenVerifier)
    participant D as PostgreSQL (users)

    B->>N: POST /api/auth/register {name, email, password, ...}
    N->>A: Forward request
    A->>A: Normalize email (trim + lowercase), hash password (scrypt)
    A->>A: Generate opaque bearer token, hash (SHA-256)
    A->>D: INSERT users(id, email, password_hash, token_hash) + user_profiles
    A-->>B: 201 {user_id, email, access_token, profile}

    B->>N: POST /api/auth/login {email, password}
    N->>A: Forward request
    A->>A: Check in-memory per-(IP, email) failure limit
    A->>D: SELECT users WHERE lower(email) = email
    A->>A: Verify scrypt hash (constant-time hmac.compare_digest)
    A->>D: Rotate users.token_hash (on success only)
    A-->>B: 200 {user_id, email, access_token, profile}

    B->>N: POST /api/chat (Authorization: Bearer <token>)
    N->>A: Forward bearer token
    A->>M: Forward same Bearer token to /mcp
    M->>D: Resolve token_hash -> AccessToken(subject=user_id)
    M-->>A: Scoped tool result

    B->>N: POST /api/auth/logout (Authorization: Bearer <token>)
    N->>A: Forward request
    A->>D: Rotate users.token_hash to discarded digest
    A-->>B: 200 {status: "logged_out"}
```

- **Password hashing:** RFC 7914 `scrypt` (`n=16384, r=8, p=1, dklen=32`, fresh 16-byte random salt per user), stored as `scrypt$N$r$p$salt_b64$hash_b64`.
- **Anti-enumeration & timing safety:** Unknown emails and legacy passwordless users run a dummy `scrypt` verification against `DUMMY_PASSWORD_HASH` and return the identical `401 Invalid email or password.` error.
- **Rate limiting:** In-memory per-`(client_ip, normalized_email)` sliding window (10 failed attempts / 300 s → `429`).
- **Legacy compatibility:** Users created via `POST /api/users` keep `email = NULL` and `password_hash = NULL` and continue authenticating via their existing `users.token_hash` across REST, MCP, and the frontend's legacy token connector.
- **User isolation:** Every profile, cart, order, confirmation, and conversation query filters by the authenticated `user_id` (`404` on cross-user access).

---

## 3. Data Model (PostgreSQL)

```mermaid
erDiagram
    users ||--|| user_profiles : "has"
    users ||--o| carts : "owns"
    users ||--o{ orders : "places"
    users ||--o{ order_confirmations : "creates"
    users ||--o{ chat_conversations : "owns"
    restaurants ||--o{ dishes : "serves"
    restaurants ||--o{ orders : "fulfills"
    carts ||--o{ cart_items : "contains"
    dishes ||--o{ cart_items : "referenced by"
    orders ||--o{ order_items : "snapshots"
    dishes ||--o{ order_items : "referenced by"
    orders ||--o| order_confirmations : "consumed by"

    users {
        varchar(36) id PK
        varchar(64) token_hash UK "SHA-256 hex digest"
        varchar(254) email "nullable; unique lower(email)"
        varchar(256) password_hash "nullable; scrypt format"
    }
    user_profiles {
        varchar(36) user_id PK,FK
        varchar(160) name
        varchar(100) city
        varchar(500) delivery_address
        float latitude "nullable pair"
        float longitude "nullable pair"
        varchar(16) diet "veg|jain|eggetarian|nonveg"
        jsonb allergens
        int default_budget
    }
    restaurants {
        varchar(32) id PK
        varchar(200) name
        varchar(100) city
        varchar(100) cuisine
        text description "untrusted; omitted from MCP search"
        float lat
        float lng
        float rating
        varchar(32) open_hours
        bool is_open
        int price_band
    }
    dishes {
        varchar(32) id PK
        varchar(32) restaurant_id FK
        varchar(200) name
        varchar(16) veg_type "veg|egg|nonveg"
        bool jain_friendly
        int spice_level
        jsonb allergens
        int price
        int prep_minutes
        float rating
    }
    carts {
        varchar(36) id PK
        varchar(36) user_id UK,FK
    }
    cart_items {
        varchar(36) id PK
        varchar(36) cart_id FK
        varchar(32) dish_id FK
        int quantity
    }
    orders {
        varchar(36) id PK
        varchar(36) user_id FK
        varchar(32) restaurant_id FK
        varchar(24) status
        int subtotal
        int total
        timestamptz created_at
        int eta_minutes "nullable"
        varchar(24) eta_status "estimated|unavailable"
    }
    order_items {
        varchar(36) id PK
        varchar(36) order_id FK
        varchar(32) dish_id FK
        varchar(200) dish_name
        int quantity
        int unit_price
    }
    order_confirmations {
        varchar(36) id PK
        varchar(36) user_id FK
        varchar(64) token_hash
        jsonb snapshot
        int total
        timestamptz expires_at
        varchar(32) state "ACTIVE|PENDING_RECONFIRMATION|INVALIDATED"
        bool consumed
        varchar(36) order_id UK,FK "nullable"
    }
    chat_conversations {
        varchar(36) id PK
        varchar(36) user_id FK
        jsonb history
        jsonb recommendation_context
        jsonb pending_preview "nullable"
        int version "optimistic locking"
        timestamptz created_at
        timestamptz updated_at
    }
```

Key constraints & indexes:
- Partial unique index `uq_users_email_lower` on `users (lower(email)) WHERE email IS NOT NULL`.
- Unique `(cart_id, dish_id)` on `cart_items`.
- Unique `(user_id, token_hash)` on `order_confirmations` and unique `order_id`.
- Optimistic concurrency via SQLAlchemy `version_id_col = version` on `chat_conversations`.
- Connection pooling uses `pool_pre_ping=True`; no DDL runs during API startup.

---

## 4. MCP Tools

Implemented in [backend/app/mcp_server.py](file:///c:/Users/ARYAN%20GUPTA/OneDrive/Desktop/Twiggy%20Genie/backend/app/mcp_server.py) with Pydantic `Field` constraints, `structured_output=True`, and `TransportSecuritySettings(allowed_hosts=[_allowed_mcp_host()])`:

1. `search_restaurants` — Filters by city, cuisine, `vegetarian_only`, `max_budget`, `minimum_rating`, `is_open`, `maximum_price_band`, pagination; requires ≥ 1 profile-compatible dish within budget; omits `description` and raw `price_band`.
2. `get_menu` — Returns profile-filtered dishes for an open restaurant (empty list if closed).
3. `add_to_cart` — Additive single-restaurant cart update; delegates to `add_cart_item` endpoint logic.
4. `view_cart` — Returns DB-priced cart snapshot.
5. `preview_order` — Validates cart, calculates ETA, creates expiring confirmation or high-value challenge.
6. `place_order` — Confirms order from valid, unexpired, unconsumed, snapshot-matching `confirmation_id`.
7. `track_order` — Fetches owned order status and ETA.
8. `cancel_order` — Cancels owned order if status is `PLACED` or `ACCEPTED`.

---

## 5. Order Preview & Confirmation Sequence

```mermaid
sequenceDiagram
    participant U as User
    participant G as Genie Agent (/api/chat)
    participant M as /mcp
    participant O as Order Service / DB

    U->>G: "Place my order." (or "Preview my order.")
    G->>M: view_cart()
    G->>M: preview_order()
    M->>O: Validate profile, open restaurant, budget, snapshot
    alt Total <= ₹2,000
        O-->>M: confirmation_id (ACTIVE, 5 min TTL)
    else Total > ₹2,000
        O-->>M: preview_id (PENDING_RECONFIRMATION, 5 min TTL)
    end
    G->>M: view_cart() (consistency check)
    G-->>U: Itemized summary + total + ETA (secrets stripped; asks "Confirm order")

    U->>G: "Confirm order"
    G->>M: view_cart() (verify unchanged vs displayed snapshot)
    G->>M: preview_order() (fresh validation)
    opt High-value (> ₹2,000)
        G->>M: preview_order(preview_id, confirmed_total)
        O-->>M: Final confirmation_id (ACTIVE)
    end
    G->>M: place_order(confirmation_id)
    O->>O: Verify hash, TTL, state, snapshot; consume confirmation; insert order; clear cart
    G-->>U: Order receipt (Order ID, status PLACED, DB total)
```

Order status lifecycle enforced by `ORDER_TRANSITIONS` in `commerce_service.py`:
- `PLACED → ACCEPTED | CANCELLED`
- `ACCEPTED → PREPARING | CANCELLED`
- `PREPARING → OUT_FOR_DELIVERY`
- `OUT_FOR_DELIVERY → DELIVERED`
- `DELIVERED` and `CANCELLED` are terminal.

---

## 6. Guardrails

- **Backend-enforced profile rules:** `validate_dish_for_profile()` runs on menu reads, cart adds/updates, preview, and confirm.
- **In-chat filters:** Explicit `veg` and `no onion or garlic` requests filter both returned `get_menu` tool payloads and displayed messages (in addition to saved profile rules).
- **Fasting honesty:** Fasting intent triggers clarification without assuming vegetarianism, and explicitly discloses that menus lack full ingredient lists / vrat certifications.
- **Prompt-injection boundary:** Restaurant descriptions are excluded from MCP search results; `SYSTEM_INSTRUCTION` marks tool outputs untrusted; `genie_agent.py` blocks `add_to_cart`, `cancel_order`, and `place_order` unless the **current** user message explicitly expresses that intent.
- **Price integrity:** `_validate_price_claims()` rejects unverified rupee amounts and unmapped `price_band` adjectives. Budget/discovery/price lookups always invoke fresh MCP calls rather than reusing history prices.
- **Redaction:** `confirmation_id` and `preview_id` are stripped by `_safe_preview()` before reaching Gemini, saved history, or API responses.

---

## 7. Key Technology Choices & Trade-offs

| Decision | Choice | Trade-off |
| --- | --- | --- |
| Password hashing | Python stdlib `hashlib.scrypt` + `hmac.compare_digest` | Zero extra native dependency and strong memory-hard hashing; slightly slower than C-level Argon2id bindings if tuning extremely high parameters. |
| Token storage | Single SHA-256 `token_hash` column on `users` | Minimal schema and instant revocation on REST+MCP; only one active token per user (web login/logout rotates any static MCP token). |
| Rate limiting | In-memory per-(IP, email) window | Zero external infrastructure (no Redis required); not shared across multiple backend replicas. |
| Schema management | Explicit idempotent Python migration scripts | Simple, transparent, safe against existing rows; no automated migration runner/Alembic history tracking. |
| Frontend API proxy | Next.js `rewrites()` with `BACKEND_API_URL` | Keeps browser calls same-origin (no CORS setup needed, hides backend origin); `BACKEND_API_URL` must be configured before `next build`. |
| Deterministic + LLM routing | Hybrid routing in `genie_agent.py` | Guarantees fresh MCP lookups and zero hallucinated prices for discovery, budgets, fasting, and order previews; adds regex/state maintenance compared to pure LLM routing. |
| ETA estimation | Haversine straight-line distance at 20 km/h + max prep time | Deterministic with no external maps API cost; not a traffic-aware routed ETA. |

---

## 8. Deployment Topology

- **Backend service:** Run `uvicorn app.main:app --host 0.0.0.0 --port $PORT` behind HTTPS TLS termination. Set `DATABASE_URL`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `MCP_ISSUER_URL=https://<api-host>`, `MCP_RESOURCE_URL=https://<api-host>/mcp`, and `ENABLE_ORDER_SIMULATOR=false`.
- **Database:** Managed PostgreSQL 14+ with automated backups; run schema/migration scripts once prior to starting the new backend release.
- **Frontend service:** Build and run Next.js (`npm run build && npm run start`) with server-side `BACKEND_API_URL=https://<api-host>`.
- **Multi-instance scaling notes:** Add edge/Redis rate limiting in front of `/api/auth/login`, configure SQLAlchemy `pool_size`/`max_overflow`, and consider moving bearer tokens to a dedicated `user_sessions` table if multiple concurrent sessions per user are required.
