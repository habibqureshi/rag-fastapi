
from logging import Logger
from fastapi import Request
from sqlalchemy.orm import Session
from custom_logger import get_logger


from models.user_model import User
from schemas.user_schema import UserLogin
from fastapi import HTTPException
from schemas.user_schema import UserCreateWithRole
from jose import jwt
from datetime import datetime, timedelta
from passlib.context import CryptContext
from services.user_service import create_new_user, getUserWithRoleAndPermissions
from configs import JWT_ALGORITHM, JWT_SECRET_KEY, JWT_REFRESH_SECRET_KEY
ACCESS_TOKEN_EXPIRE_SECONDS = 60 * 60 * 1  # 1 hour
REFRESH_TOKEN_EXPIRE_SECONDS = 60  # 7 days


password_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
logger = get_logger()


def verify_password(password: str, hashed_pass: str) -> bool:
    # match get_hashed_password: truncate to 72 bytes for bcrypt
    if not isinstance(password, str):
        password = str(password)
    pwd_bytes = password.encode("utf-8")[:72]
    password = pwd_bytes.decode("utf-8", errors="replace") or "x"
    return password_context.verify(password, hashed_pass)


def create_jwt_token(payload: dict, expires_delta: int, SECRET_KEY) -> dict:

    exp_time = datetime.utcnow() + timedelta(seconds=expires_delta)
    to_encode = {"exp": exp_time, "sub": str(payload)}
    encoded_jwt = jwt.encode(to_encode,  SECRET_KEY, JWT_ALGORITHM)
    return dict(token=encoded_jwt, expire=expires_delta)


def generate_refresh_token(db, current_user):
    logger.info("refresh token start user_id=%s", getattr(current_user, "id", ""))
    tokenData = create_jwt_token((current_user.name, current_user.email,
                                  current_user.id), ACCESS_TOKEN_EXPIRE_SECONDS, JWT_SECRET_KEY)
    refreshToken = create_jwt_token((current_user.name, current_user.email,
                                     current_user.id), REFRESH_TOKEN_EXPIRE_SECONDS, JWT_REFRESH_SECRET_KEY)
    logger.info("refresh token done user_id=%s", getattr(current_user, "id", ""))
    return {
        "access_token": tokenData['token'],
        "access_token_expire_in": tokenData['expire'],
        "refresh_token": refreshToken['token'],
        "refresh_token_expire_in": refreshToken['expire'],
        **current_user.__dict__}


def generate_token(user: UserLogin, db: Session) -> dict:
    logger.info("login start email=%s", user.email)
    dbUser = getUserWithRoleAndPermissions([User.email == user.email], db)
    if not dbUser:
        raise HTTPException(
            status_code=400, detail=f"User email / password not correct")

    isUserPasswordValid = verify_password(user.password, dbUser.password)
    if not isUserPasswordValid:
        raise HTTPException(
            status_code=400, detail=f"User email / password not correct")
    user_dict = dbUser.__dict__
    del user_dict['password']
    tokenData = create_jwt_token((dbUser.name, dbUser.email,
                                  dbUser.id), ACCESS_TOKEN_EXPIRE_SECONDS, JWT_SECRET_KEY)
    refreshToken = create_jwt_token((dbUser.name, dbUser.email,
                                     dbUser.id), REFRESH_TOKEN_EXPIRE_SECONDS, JWT_REFRESH_SECRET_KEY)
    logger.info("login done user_id=%s", dbUser.id)
    return {
        "access_token": tokenData['token'],
        "access_token_expire_in": tokenData['expire'],
        "refresh_token": refreshToken['token'],
        "refresh_token_expire_in": refreshToken['expire'],
        **user_dict}


def validateTokenAndReturnCurrentUser(token, db: Session):
    try:
        try:
            payload = jwt.decode(token, JWT_SECRET_KEY,
                                 algorithms=[JWT_ALGORITHM])
        except Exception:
            payload = jwt.decode(token, JWT_REFRESH_SECRET_KEY,
                                 algorithms=[JWT_ALGORITHM])

        user_payload = payload.get('sub')
        data_tuple = eval(user_payload)
        filter = [User.id == data_tuple[2]]
        current_user = getUserWithRoleAndPermissions(filter, db)
        return current_user
    except Exception as e:
        logger.info(e)
        raise e


def validate_token(request: Request, db: Session):
    authorization_token = request.headers.get("Authorization")
    if authorization_token and authorization_token.startswith("Bearer "):
        token = authorization_token[len("Bearer "):]
        current_user = validateTokenAndReturnCurrentUser(token, db)
        current_user.ip = request.client.host
        request.state.current_user = current_user
    else:
        # Raise an exception if the token does not start with "Bearer "
        raise HTTPException(
            status_code=400, detail=f"Invalid token")


def get_hashed_password(password: str) -> str:
    # bcrypt has a 72-byte limit; truncate and ensure we pass a string
    if not isinstance(password, str):
        password = str(password)
    pwd_bytes = password.encode("utf-8")[:72]
    password = pwd_bytes.decode("utf-8", errors="replace") or "x"
    return password_context.hash(password)


def genreate_user(user: UserCreateWithRole, logger: Logger, db: Session) -> dict:
    user.password = get_hashed_password(user.password)
    return create_new_user(user, db, logger)


def isAuthenticated(request, currentUser):
    permissions_dict = {
        permission.url: permission.name
        for role in currentUser.roles
        for permission in role.permissions
    }
    # it will check METHOD:API_PATH or * for super admin permission
    return permissions_dict.get(
        request.method+":"+request.url.path, None) or permissions_dict.get("*", None)
