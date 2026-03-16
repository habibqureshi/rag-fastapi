from logging import Logger
from sqlalchemy.orm import Session, joinedload
from models.roles_model import Role
from models.user_model import User
from fastapi import HTTPException

from custom_logger import get_logger
from schemas.user_schema import UserCreateWithRole

logger = get_logger()


def getUserById(id: int,  db: Session) -> User:
    logger.info("user_service get_by_id id=%s", id)
    db_user = db.query(User).filter(User.id == id).first()
    if not db_user:
        raise HTTPException(status_code=400, detail="User not found")
    return db_user


def getUserWithRoleAndPermissions(filter,  db: Session) -> User:
    db_user = db.query(User).options(joinedload(User.roles)
                                     .joinedload(Role.permissions)
                                     ).filter(*filter).first()
    if not db_user:
        raise HTTPException(status_code=400, detail="User not found")
    return db_user


def create_new_user(user: UserCreateWithRole, db: Session, logger: Logger):
    logger.info("user_service create start email=%s", user.email)
    existing = db.query(User).filter(User.email == user.email).first()
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered")
    try:
        user_data = {k: v for k, v in user.model_dump().items() if k != "roles"}
        new_user = User(**user_data)
        new_user.roles = [db.get(Role, role.id) for role in user.roles]
        db.add(new_user)
        db.commit()
        db.refresh(new_user)
        logger.info("user_service create done user_id=%s", new_user.id)
        return {"id": new_user.id, "name": new_user.name, "email": new_user.email, "message": "User created"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error("user_service create error: %s", e)
        raise HTTPException(
            status_code=400, detail=f"Error while creating new user: {type(e).__name__}: {str(e)}")
