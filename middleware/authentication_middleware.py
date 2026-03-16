from starlette.middleware.base import BaseHTTPMiddleware
from fastapi import Request
from fastapi.responses import JSONResponse

from custom_logger import get_logger
from services.auth_service import isAuthenticated
from configs import OPEN_END_POINTS_NORMALIZED


logger = get_logger()


def _normalized_path(path: str) -> str:
    return path.rstrip("/") or "/"


class AuthenticationMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if _normalized_path(request.url.path) not in OPEN_END_POINTS_NORMALIZED:
            try:
                hasCurrentUser = hasattr(request.state, 'current_user')
                if hasCurrentUser:
                    currentUser = request.state.current_user
                    isRouteAllowed = isAuthenticated(request, currentUser)
                    user_id = getattr(currentUser, "id", "")
                    user_email = getattr(currentUser, "email", "")
                    logger.info("permission %s %s user id=%s email=%s → allowed=%s", request.method, request.url.path, user_id, user_email, isRouteAllowed)
                    if not isRouteAllowed:
                        logger.warning("permission denied %s %s user id=%s", request.method, request.url.path, user_id)
                        return JSONResponse(status_code=401, content={'message': "Permission denied"})
            except Exception as e:
                logger.warning("auth %s %s failed: %s", request.method, request.url.path, e)
                return JSONResponse(status_code=401, content={'message': str(e)})
        response = await call_next(request)
        return response
