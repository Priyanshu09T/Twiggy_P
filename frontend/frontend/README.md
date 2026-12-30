# Twiggy Genie frontend

The Next.js app provides an authenticated chat with the FastAPI Genie backend,
shows tool activity returned by the backend, and displays the authenticated
user's live cart.

## Run locally

Start the FastAPI service from `backend` (with its database and Gemini settings
configured), then start the frontend:

```powershell
Set-Location frontend\frontend
npm run dev
```

The frontend proxies same-origin `/api/*` requests to
`http://127.0.0.1:8000/api/*` by default. To use another backend, set the
server-only `BACKEND_API_URL` environment variable before starting or building
Next.js. It must be an origin/base URL without an `/api` suffix, for example
`https://api.example.test`.

Sign in with an email/password account (`POST /api/auth/login`) or create one
(`POST /api/auth/register`) from the login screen. Legacy accounts without
email/password credentials can still connect through the collapsible
“Connect with an existing access token” option using a bearer token issued by
`POST /api/users`. The frontend validates sessions via `GET /api/auth/me` and
`GET /api/cart`, keeps the active bearer token in `sessionStorage` for the
current browser tab, and calls `POST /api/auth/logout` on sign-out to revoke
the token server-side and clear all local state. Gemini credentials and MCP
credentials are configured only on the backend and are never sent to the
browser.

Order previews are displayed from chat responses. The confirmation control
sends “Confirm order” through `POST /api/chat`; it does not call order or MCP
endpoints directly. High-value previews display the backend's additional
confirmation requirement.

## Checks

```powershell
npm run lint
npm run build
```
