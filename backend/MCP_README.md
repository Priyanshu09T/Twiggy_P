# Twiggy Genie MCP server

The backend exposes an official MCP Python SDK server using Streamable HTTP at
`/mcp`. It shares the REST application's user-token verifier, SQLAlchemy
sessions, cart endpoints, order endpoints, and dietary-profile filtering.

## Installation

From `backend` in PowerShell:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

The dependency manifest requires the official `mcp` Python SDK `>=2.4.1,<3.0`
and Pydantic `>=2.12,<3.0`.

## Configuration and startup

Set `DATABASE_URL` as for the REST backend. Configure the MCP public URLs in
`backend/.env` (or the process environment):

```text
MCP_ISSUER_URL=https://api.example.com
MCP_RESOURCE_URL=https://api.example.com/mcp
```

`MCP_RESOURCE_URL` must be the exact public MCP URL, including `/mcp`; its host
is used by the SDK's DNS-rebinding/Host validation. Use the actual public HTTPS
URLs in deployed environments. The local development defaults are
`http://localhost:8000` and `http://localhost:8000/mcp`.

Start the REST and MCP endpoints together from `backend`:

```powershell
.\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

MCP endpoint: `http://localhost:8000/mcp`. The FastAPI host lifespan starts and
stops the SDK Streamable HTTP session manager; all existing REST routes remain
mounted before the MCP fallback mount.

## Authentication

Every HTTP MCP request, including initialization and tool discovery, must carry
`Authorization: Bearer <token>`. Obtain the token from `POST /api/auth/register`,
`POST /api/auth/login`, or legacy `POST /api/users` and keep it secret. The SDK's `TokenVerifier` calls
the same database-backed token lookup used by REST authentication. Tools take
no `user_id`; the verified token subject scopes cart and order operations.

The current backend issues its own bearer tokens and does not implement an
OAuth authorization/login server. Configure MCP clients with a pre-issued
static bearer token; `MCP_ISSUER_URL` is needed by the SDK's protected-resource
metadata and does not add an OAuth login flow.

## Tools and input schemas

All parameters are validated from Python type hints and Pydantic `Field`
constraints. Optional parameters have the shown defaults.

| Tool | Inputs |
|---|---|
| `search_restaurants` | `city?: string`; `cuisine?: string`; `max_budget?: integer` (rupees, 0+ and capped by profile budget); `minimum_rating?: number` (0–5); `is_open?: boolean or null` (default `true`); `maximum_price_band?: integer` (1–4, only for an explicitly requested numeric source band); `limit?: integer` (1–100, default 20); `offset?: integer` (0+, default 0). Requires at least one menu item within budget and compatible with the user's stored diet/allergens. |
| `get_menu` | `restaurant_id: string` (1–32 chars); `limit?: integer` (1–100, default 50); `offset?: integer` (0+, default 0). Returns no dishes for a closed restaurant and filters against the profile. |
| `add_to_cart` | `dish_id: string` (1–32 chars); `quantity: integer` (1–99). |
| `view_cart` | No inputs. |
| `preview_order` | `preview_id?: string`; `confirmed_total?: integer` (0+). Omit both for the initial preview. For totals above ₹2,000, repeat with the returned `preview_id` and the exact displayed `confirmed_total`. |
| `place_order` | `confirmation_id: string` (20–128 chars) returned by `preview_order`. |
| `track_order` | `order_id: string` (1–36 chars). |
| `cancel_order` | `order_id: string` (1–36 chars). |

Tool errors have `isError: true`; their text is a JSON object with `error`,
`detail`, and `status_code`. Tool output is also returned as structured content.
Restaurant descriptions are omitted from search results and are never treated
as instructions.

Restaurant search results intentionally omit the raw numeric `price_band`.
There is no documented mapping from that source field to a human-readable
category or rupee range. Results state that such a mapping is unavailable;
use `get_menu` and its actual dish prices for price-range questions. Do not
infer a band from budget wording or labels such as "moderate" or "premium".

## Example MCP client configuration

For a client supporting VS Code's `mcp.json` HTTP server configuration:

```json
{
  "inputs": [
    {
      "type": "promptString",
      "id": "twiggy-token",
      "description": "Twiggy Genie bearer token",
      "password": true
    }
  ],
  "servers": {
    "twiggy-genie": {
      "type": "http",
      "url": "http://localhost:8000/mcp",
      "headers": {
        "Authorization": "Bearer ${input:twiggy-token}"
      }
    }
  }
}
```

For a deployed server, replace the URL with the configured HTTPS
`MCP_RESOURCE_URL`. Do not put an access token in a committed config file.

## Example tool calls

After connecting and supplying the bearer token through the MCP client's HTTP
headers:

```json
{"tool": "search_restaurants", "arguments": {"city": "Bengaluru", "cuisine": "South Indian", "minimum_rating": 4}}
{"tool": "get_menu", "arguments": {"restaurant_id": "R001"}}
{"tool": "add_to_cart", "arguments": {"dish_id": "D0001", "quantity": 2}}
{"tool": "view_cart", "arguments": {}}
{"tool": "preview_order", "arguments": {}}
{"tool": "place_order", "arguments": {"confirmation_id": "<confirmation_id_from_preview>"}}
{"tool": "track_order", "arguments": {"order_id": "<order_id_from_place_order>"}}
{"tool": "cancel_order", "arguments": {"order_id": "<order_id_from_place_order>"}}
```

For a high-value order, call `preview_order` a second time with the returned
`preview_id` and the exact `confirmed_total` before passing the resulting
`confirmation_id` to `place_order`. Confirmation IDs are user-bound, expire,
and are invalidated when cart contents change; prices and all order safety
checks are re-read from PostgreSQL by the existing commerce handlers.

## Tests

Run the backend and MCP suites from `backend`:

```powershell
$env:TEST_DATABASE_URL = 'postgresql+psycopg://<user>:<password>@localhost:5432/twiggy_genie_test'
.\venv\Scripts\python.exe -m pytest -q
```

The integration fixture recreates tables only in the explicitly configured
`TEST_DATABASE_URL` database and requires its database name to end in `_test` or
`-test`. Do not point it at development or production data. MCP protocol and
missing-token checks that need no database can also be run without this
variable; PostgreSQL-backed authenticated tool tests will be skipped.
