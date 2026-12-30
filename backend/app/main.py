"""FastAPI application entry point."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import auth, cart, chat, health, orders, restaurants, users
from app.api.dishes import router as dishes_router
from app.mcp_server import mcp_http_app, mcp_server


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Run the MCP Streamable HTTP session manager for the host app lifetime."""
    async with mcp_server.session_manager.run():
        yield


app = FastAPI(title="Twiggy Genie API", version="1.0.0", lifespan=lifespan)
app.include_router(health.router)
app.include_router(auth.router)
app.include_router(restaurants.router)
app.include_router(dishes_router)
app.include_router(users.router)
app.include_router(cart.router)
app.include_router(orders.router)
app.include_router(orders.simulator_router)
app.include_router(chat.router)
app.mount("/", mcp_http_app)
