import asyncio
from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from sqlalchemy.orm import Session
from configs import OPEN_END_POINTS_NORMALIZED, JWT_SECRET_KEY, JWT_ALGORITHM, normalized_path
from custom_logger import get_logger
from fastapi.responses import JSONResponse
from jose import jwt
import os
from database import get_sync_db_context
from models.user_model import User
from services.auth_service import validate_token
from services.user_service import getUserWithRoleAndPermissions

logger = get_logger()


def validated_token(token, db: Session):
    try:
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        user_payload = payload.get('sub')
        data_tuple = eval(user_payload)
        filter = [User.id == data_tuple[2]]
        current_user = getUserWithRoleAndPermissions(filter, db)
        return current_user
    except Exception as e:
        logger.info(e)
        raise e


def _sync_validate_token(request: Request) -> None:
    """Run in thread so we can use sync Session with .query()."""
    with get_sync_db_context() as db:
        validate_token(request, db)


class AuthorizationMiddleware(BaseHTTPMiddleware):

    async def dispatch(self, request: Request, call_next):
        if request.method == "OPTIONS":
            response = await call_next(request)
            return response
        if normalized_path(request.url.path) not in OPEN_END_POINTS_NORMALIZED:
            logger.info("request %s %s (protected)", request.method, request.url.path)
            try:
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(None, lambda: _sync_validate_token(request))
                user = getattr(request.state, "current_user", None)
                if user:
                    logger.info("user id=%s email=%s → token valid", getattr(user, "id", ""), getattr(user, "email", ""))
            except Exception as e:
                logger.warning("request %s %s → token invalid: %s", request.method, request.url.path, e)
                return JSONResponse(status_code=401, content={'message': str(e)})
        else:
            logger.info("request %s %s (open)", request.method, request.url.path)
        response = await call_next(request)
        return response
