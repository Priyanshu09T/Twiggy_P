"""Authenticated conversational Genie endpoint."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Security, status
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy.orm import Session

from app.core.auth import bearer_scheme, require_current_user
from app.core.database import get_db
from app.models import User
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.genie_agent import (
    AgentConversationConflict,
    AgentConversationNotFound,
    AgentGeminiError,
    AgentMCPError,
    AgentNotConfigured,
    AgentTimeout,
    process_chat_turn,
)

router = APIRouter(prefix="/api/chat", tags=["chat"])
logger = logging.getLogger(__name__)


@router.post("", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Security(bearer_scheme)
    ],
    current_user: User = Depends(require_current_user),
    session: Session = Depends(get_db),
) -> ChatResponse:
    """Continue an authenticated user's conversation with Genie."""
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Bearer token required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        result = await process_chat_turn(
            session=session,
            user_id=current_user.id,
            bearer_token=credentials.credentials,
            message=payload.message,
            conversation_id=str(payload.conversation_id)
            if payload.conversation_id is not None
            else None,
        )
    except AgentNotConfigured as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except AgentConversationNotFound as error:
        raise HTTPException(status_code=404, detail="Conversation not found") from error
    except AgentConversationConflict as error:
        raise HTTPException(
            status_code=409,
            detail="Conversation was updated by another request; retry this turn.",
        ) from error
    except AgentGeminiError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except AgentMCPError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except AgentTimeout as error:
        logger.warning("Chat request timed out (conversation_id=%s): %s", payload.conversation_id, type(error).__name__)
        raise HTTPException(status_code=504, detail=str(error)) from error
    except Exception as error:
        logger.exception(
            "Unhandled error during chat turn (conversation_id=%s): %s",
            payload.conversation_id,
            type(error).__name__,
        )
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing your message.",
        ) from error
    return ChatResponse.model_validate(result)
