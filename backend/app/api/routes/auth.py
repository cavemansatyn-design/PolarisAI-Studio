"""Auth scaffold routes."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.db_models import User
from app.schemas import MessageResponse, TokenResponse, UserCreate, UserResponse
from app.services.auth_service import create_access_token, hash_password

router = APIRouter()


@router.post("/register", response_model=UserResponse)
def register(payload: UserCreate, db: Session = Depends(get_db)) -> User:
    user = User(email=payload.email, hashed_password=hash_password(payload.password))
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@router.post("/login", response_model=TokenResponse)
def login(payload: UserCreate, db: Session = Depends(get_db)) -> TokenResponse:
    user = db.query(User).filter(User.email == payload.email).first()
    if not user:
        from app.core.exceptions import ValidationError
        raise ValidationError("Invalid credentials")
    token = create_access_token(user.email)
    return TokenResponse(access_token=token)
