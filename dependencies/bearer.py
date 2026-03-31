from __future__ import annotations

from fastapi import HTTPException, Request, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

# Use auto_error=False so we can selectively enforce auth based on route/path.
bearer_scheme = HTTPBearer(auto_error=False)


def require_bearer_except_public_routes(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
) -> HTTPAuthorizationCredentials | None:
    """
    Enforce the presence of an Authorization: Bearer <token> header on all routes
    except a small set of public endpoints.

    Note: This validates *presence* of a Bearer credential. Actual token validation
    should happen in your auth middleware/services.
    """

    path = request.url.path
    public_paths = {
        "/auth/token",
        "/health",
        "/docs",
        "/redoc",
        "/openapi.json",
    }

    if path in public_paths:
        return credentials

    if credentials is None or not credentials.scheme or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return credentials

