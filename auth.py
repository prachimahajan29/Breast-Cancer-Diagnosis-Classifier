"""Simple, secure local authentication with salted PBKDF2-HMAC-SHA256 password hashing.

Never stores passwords in plain text. Automatically seeds one clearly labeled
Demo User account for testing the application.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
from datetime import datetime
from pathlib import Path
from typing import Any

from config import DEMO_USER_EMAIL, DEMO_USER_NAME, USERS_PATH, ensure_directories

_HASH_ITERATIONS = 260_000
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_DEFAULT_DEMO_SECRET = "Demo@123"


def _hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random per-user salt."""
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        _HASH_ITERATIONS,
    )
    return salt.hex(), digest.hex()


def _verify_password(password: str, salt_hex: str, stored_hash_hex: str) -> bool:
    """Verify a password against a stored salt + hash using constant-time comparison."""
    try:
        _, candidate_hex = _hash_password(password, salt_hex=salt_hex)
    except ValueError:
        return False
    return hmac.compare_digest(candidate_hex, stored_hash_hex)


def _read_users(users_path: Path = USERS_PATH) -> dict[str, dict[str, Any]]:
    if not users_path.exists():
        return {}
    try:
        data = json.loads(users_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _write_users(users: dict[str, dict[str, Any]], users_path: Path = USERS_PATH) -> None:
    ensure_directories()
    users_path.parent.mkdir(parents=True, exist_ok=True)
    users_path.write_text(json.dumps(users, indent=2), encoding="utf-8")


def _public_user(record: dict[str, Any]) -> dict[str, Any]:
    """Return safe user metadata without password hash or salt."""
    return {
        "name": str(record["name"]),
        "email": str(record["email"]),
        "is_demo": bool(record.get("is_demo", False)),
        "created_at": str(record.get("created_at", "")),
    }


def ensure_demo_user(users_path: Path = USERS_PATH) -> dict[str, Any]:
    """Ensure the single sample Demo User account exists with a salted password hash."""
    users = _read_users(users_path)
    key = DEMO_USER_EMAIL.strip().lower()
    if key not in users:
        salt_hex, hash_hex = _hash_password(_DEFAULT_DEMO_SECRET)
        users[key] = {
            "name": DEMO_USER_NAME,
            "email": key,
            "salt": salt_hex,
            "password_hash": hash_hex,
            "is_demo": True,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
        _write_users(users, users_path)
    return _public_user(users[key])


def register_user(
    name: str,
    email: str,
    password: str,
    confirm_password: str,
    users_path: Path = USERS_PATH,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Validate and register a new user account with a salted hashed password."""
    ensure_demo_user(users_path)

    clean_name = name.strip()
    clean_email = email.strip().lower()

    if len(clean_name) < 2:
        return False, "Please enter your full name (at least 2 characters).", None
    if not _EMAIL_RE.match(clean_email):
        return False, "Please enter a valid email address.", None
    if len(password) < 6:
        return False, "Password must be at least 6 characters long.", None
    if password != confirm_password:
        return False, "Passwords do not match. Please re-enter them.", None

    users = _read_users(users_path)
    if clean_email in users:
        return False, "An account with this email already exists. Please log in instead.", None

    salt_hex, hash_hex = _hash_password(password)
    users[clean_email] = {
        "name": clean_name,
        "email": clean_email,
        "salt": salt_hex,
        "password_hash": hash_hex,
        "is_demo": False,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    _write_users(users, users_path)
    return True, f"Account created successfully! Welcome, {clean_name}.", _public_user(users[clean_email])


def authenticate_user(
    email: str,
    password: str,
    users_path: Path = USERS_PATH,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Authenticate an existing user by email and password."""
    ensure_demo_user(users_path)

    clean_email = email.strip().lower()
    if not clean_email or not password:
        return False, "Please enter both your email address and password.", None

    users = _read_users(users_path)
    record = users.get(clean_email)
    if record is None:
        return False, "Invalid email or password. Please try again.", None

    if not _verify_password(password, record.get("salt", ""), record.get("password_hash", "")):
        return False, "Invalid email or password. Please try again.", None

    return True, f"Welcome back, {record['name']}!", _public_user(record)
