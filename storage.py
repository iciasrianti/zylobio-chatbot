# storage.py
from sqlalchemy import desc
from sqlalchemy.orm import joinedload
from db import SessionLocal, User, ChatSession, Message, ConversationSummary

def _get_or_create_active_session(db, student_username: str):
    user = db.query(User).filter(User.username == student_username).first()
    if not user:
        return None

    active_session = (
        db.query(ChatSession)
        .filter(ChatSession.user_id == user.id, ChatSession.ended_at.is_(None))
        .order_by(desc(ChatSession.started_at))
        .first()
    )

    if active_session:
        return active_session

    active_session = ChatSession(user_id=user.id)
    db.add(active_session)
    db.commit()
    db.refresh(active_session)
    return active_session


def start_new_session(student_username: str):
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.username == student_username).first()
        if not user:
            return None

        session = ChatSession(user_id=user.id)
        db.add(session)
        db.commit()
        db.refresh(session)
        return session.id
    finally:
        db.close()


def close_active_session(student_username: str):
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.username == student_username).first()
        if not user:
            return

        active_session = (
            db.query(ChatSession)
            .filter(ChatSession.user_id == user.id, ChatSession.ended_at.is_(None))
            .order_by(desc(ChatSession.started_at))
            .first()
        )

        if active_session:
            from datetime import datetime
            active_session.ended_at = datetime.utcnow()
            db.commit()
    finally:
        db.close()


def append_message(student_username: str, role: str, content: str, retrieved_context: str = None, final_answer: str = None):
    db = SessionLocal()
    try:
        session = _get_or_create_active_session(db, student_username)
        if not session:
            return

        msg = Message(
            session_id=session.id,
            role=role,
            content=content,
            retrieved_context=retrieved_context,
            final_answer=final_answer,
        )
        db.add(msg)
        db.commit()
    finally:
        db.close()


def get_students():
    db = SessionLocal()
    try:
        rows = db.query(User).filter(User.role == "siswa").order_by(User.username.asc()).all()
        return [r.username for r in rows]
    finally:
        db.close()


def get_chat(student_username: str):
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.username == student_username).first()
        if not user:
            return []

        session = (
            db.query(ChatSession)
            .filter(ChatSession.user_id == user.id)
            .order_by(desc(ChatSession.started_at))
            .first()
        )
        if not session:
            return []

        messages = (
            db.query(Message)
            .filter(Message.session_id == session.id)
            .order_by(Message.created_at.asc())
            .all()
        )

        return [
            {
                "ts": m.created_at.isoformat(timespec="seconds"),
                "role": m.role,
                "content": m.content,
            }
            for m in messages
        ]
    finally:
        db.close()


# ==========================================
# FUNGSI BARU UNTUK FITUR SIDEBAR RIWAYAT
# ==========================================

def get_user_sessions(student_username: str):
    """Mengambil seluruh riwayat sesi obrolan pengguna beserta summary-nya."""
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.username == student_username).first()
        if not user:
            return []

        # joinedload memastikan tabel summary ikut diambil agar query lebih cepat
        sessions = (
            db.query(ChatSession)
            .options(joinedload(ChatSession.summary))
            .filter(ChatSession.user_id == user.id)
            .order_by(desc(ChatSession.started_at))
            .all()
        )
        return sessions
    finally:
        db.close()


def get_chat_by_id(session_id: int):
    """Mengambil pesan dari sesi tertentu ketika diklik di sidebar."""
    db = SessionLocal()
    try:
        messages = (
            db.query(Message)
            .filter(Message.session_id == session_id)
            .order_by(Message.created_at.asc())
            .all()
        )

        return [
            {
                "ts": m.created_at.isoformat(timespec="seconds"),
                "role": m.role,
                "content": m.content,
            }
            for m in messages
        ]
    finally:
        db.close()

# ==========================================

def save_summary(student_username: str, summary_text: str):
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.username == student_username).first()
        if not user:
            return

        session = (
            db.query(ChatSession)
            .filter(ChatSession.user_id == user.id)
            .order_by(desc(ChatSession.started_at))
            .first()
        )
        if not session:
            return

        existing = db.query(ConversationSummary).filter(ConversationSummary.session_id == session.id).first()
        if existing:
            existing.summary_text = summary_text
        else:
            db.add(ConversationSummary(session_id=session.id, summary_text=summary_text))
        db.commit()
    finally:
        db.close()


def get_summary(student_username: str):
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.username == student_username).first()
        if not user:
            return None

        session = (
            db.query(ChatSession)
            .filter(ChatSession.user_id == user.id)
            .order_by(desc(ChatSession.started_at))
            .first()
        )
        if not session:
            return None

        summary = db.query(ConversationSummary).filter(ConversationSummary.session_id == session.id).first()
        return summary.summary_text if summary else None
    finally:
        db.close()