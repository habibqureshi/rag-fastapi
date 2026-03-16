from logging import Logger
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from custom_logger import get_logger
from database import get_sync_db
from models.user_model import User
from schemas.user_schema import UserCreate
from sqlalchemy.orm import joinedload

router = APIRouter(
    prefix="/users",  # Prefix for all user-related routes
    tags=["users"],   # Tag for grouping these routes in the docs
)


@router.get("/")
def read_users(skip: int = 0, limit: int = 10, db: Session = Depends(get_sync_db), logger: Logger = Depends(get_logger)):
    logger.warning("GET /users start skip=%s limit=%s", skip, limit)
    users = db.query(User).options(joinedload(User.roles)).offset(skip).limit(limit).all()
    logger.warning("GET /users done count=%s", len(users))
    return users


@router.post("/")
def create_user(user: UserCreate, db: Session = Depends(get_sync_db), logger: Logger = Depends(get_logger)):
    logger.warning("POST /users start email=%s", user.email)
    db_user = db.query(User).filter(User.email == user.email).first()
    if db_user:
        raise HTTPException(status_code=400, detail="Email already registered")
    new_user = User(name=user.name, email=user.email)
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    logger.warning("POST /users done user_id=%s", new_user.id)
    return new_user
