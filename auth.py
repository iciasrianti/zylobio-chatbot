# auth.py
from db import SessionLocal, User

def seed_default_users():
    
    db = SessionLocal()
    try:
        # Akun Guru dikonfigurasi secara eksklusif oleh sistem (Developer)
        defaults = [
            {
                "username": "Guru_Biologi", 
                "password": "AdminBio123!", 
                "role": "guru"
            }
        ]

        for item in defaults:
            exists = db.query(User).filter(User.username == item["username"]).first()
            if not exists:
                db.add(User(**item))
        db.commit()
    finally:
        db.close()

def authenticate(username: str, password: str):
    db = SessionLocal()
    try:
        user = (
            db.query(User)
            .filter(User.username == username, User.password == password)
            .first()
        )
        if not user:
            return None
        return {"username": user.username, "role": user.role}
    finally:
        db.close()


def register_user(nama_lengkap: str, kelas: str, absen: str, password: str):
    db = SessionLocal()
    try:
        
        # Contoh: "Ici Asrianti", "MIPA 4", "15" -> "Iciasrianti_MIPA4_15"
        nama_bersih = nama_lengkap.replace(" ", "").capitalize()
        kelas_bersih = kelas.replace(" ", "").upper()
        username_format = f"{nama_bersih}_{kelas_bersih}_{absen}"

      
        existing_user = db.query(User).filter(User.username == username_format).first()
        if existing_user:
            return False, f"Akun dengan username {username_format} sudah terdaftar!"

        # Simpan user baru ke database PostgreSQL
        new_user = User(username=username_format, password=password, role="siswa")
        db.add(new_user)
        db.commit()
        return True, username_format
    except Exception as e:
        db.rollback()
        return False, f"Terjadi kesalahan database: {str(e)}"
    finally:
        db.close()