import uuid
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.agent.graph import resume_agent_approval, run_agent_turn
from app.api.schemas import (
    ApprovalRequest,
    AuthResponse,
    ChatRequest,
    ChatResponse,
    LoginRequest,
    RegisterRequest,
)
from app.db.models import User
from app.db.session import get_db
from app.services import clinic_api
from app.services.auth import (
    create_access_token,
    get_current_user,
    hash_password,
    verify_password,
)

router = APIRouter(prefix="/api")


@router.get("/health")
def health_check(db: Session = Depends(get_db)):
    db.execute(text("SELECT 1"))
    return {"status": "ok", "service": "clinic-appointment-agent"}


@router.post("/auth/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, db: Session = Depends(get_db)):
    existing = db.scalar(select(User).where(User.email == payload.email.lower()))
    if existing:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email already registered")

    user = User(
        email=payload.email.lower(),
        full_name=payload.full_name.strip(),
        hashed_password=hash_password(payload.password),
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token(user.id, user.email)
    return AuthResponse(
        access_token=token,
        user={"id": user.id, "email": user.email, "full_name": user.full_name},
    )


@router.post("/auth/login", response_model=AuthResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.email == payload.email.lower()))
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")

    token = create_access_token(user.id, user.email)
    return AuthResponse(
        access_token=token,
        user={"id": user.id, "email": user.email, "full_name": user.full_name},
    )


@router.get("/auth/me")
def me(current_user: User = Depends(get_current_user)):
    return {"id": current_user.id, "email": current_user.email, "full_name": current_user.full_name}


@router.get("/appointments")
def get_my_appointments(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return {"appointments": clinic_api.list_user_appointments(db, user_id=current_user.id)}


@router.get("/doctors")
def get_doctors(specialty: str | None = None, db: Session = Depends(get_db)):
    return {"doctors": clinic_api.list_doctors(db, specialty=specialty)}


@router.post("/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    thread_id = payload.thread_id or uuid.uuid4().hex
    result = run_agent_turn(
        db=db,
        user_id=current_user.id,
        thread_id=thread_id,
        user_message=payload.message,
    )
    return ChatResponse(
        thread_id=result.thread_id,
        status=result.status,
        reply=result.reply,
        pending_action=result.pending_action,
        tool_traces=result.tool_traces,
        rag_sources=result.rag_sources,
    )


@router.post("/chat/approve", response_model=ChatResponse)
def approve_action(
    payload: ApprovalRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    result = resume_agent_approval(
        db=db,
        user_id=current_user.id,
        thread_id=payload.thread_id,
        approved=payload.approved,
        feedback=payload.feedback,
    )
    return ChatResponse(
        thread_id=result.thread_id,
        status=result.status,
        reply=result.reply,
        pending_action=result.pending_action,
        tool_traces=result.tool_traces,
        rag_sources=result.rag_sources,
    )
