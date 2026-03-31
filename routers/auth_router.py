from logging import Logger
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from custom_logger import get_logger
from database import get_sync_db
from services.auth_service import generate_refresh_token, generate_token, genreate_user
from services.current_user_service import get_current_user
from schemas.user_schema import UserCreateWithRole, UserLogin


router = APIRouter(
    prefix="/auth",  # Prefix for all user-related routes
    tags=["auth"],   # Tag for grouping these routes in the docs
)


# @router.post("/verify/token")
# def getToken(user: UserLogin, logger: Logger = Depends(get_logger), currentUser=Depends(get_current_user)):
#     logger.info('verifying token')
#     return currentUser


# @router.post("/verify/token2")
# def getToken2(user: UserLogin, currentUser=Depends(get_current_user)):
#     return currentUser


from fastapi import Body

@router.post("/token")
def getToken(
    user: UserLogin = Body(
        ...,
        example={
            "email": "admin@example.com",
            "password": "12345"
        }
    ),
    db: Session = Depends(get_sync_db),
    logger=Depends(get_logger),
):
    logger.warning("POST /auth/token start")
    out = generate_token(user, db)
    logger.warning("POST /auth/token done")
    return out


@router.post("/refresh")
def refresh_token(user: UserLogin, db: Session = Depends(get_sync_db), currentUser=Depends(get_current_user), logger=Depends(get_logger)):
    logger.warning("POST /auth/refresh start")
    out = generate_refresh_token(db, currentUser)
    logger.warning("POST /auth/refresh done")
    return out


@router.post("/register")
def create_user(user: UserCreateWithRole, logger: Logger = Depends(get_logger), db: Session = Depends(get_sync_db)):
    logger.warning("POST /auth/register start")
    out = genreate_user(user, logger, db)
    logger.warning("POST /auth/register done")
    return out
