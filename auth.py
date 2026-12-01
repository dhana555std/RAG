"""
HTTP Basic authentication for the REST API.

Credentials come from the environment (.env):
    API_USERNAME
    API_PASSWORD

The check is attached to the whole FastAPI app (see app.py), so every
endpoint requires it, including endpoints added later. If the credentials
are not configured, requests are refused rather than allowed through.

Basic auth sends the credentials with every request (base64, not
encrypted). Use HTTPS when the API is reachable beyond localhost.
FastAPI reads Basic credentials as ASCII, so use an ASCII username and
password.
"""

import os
import secrets

from fastapi import Depends, HTTPException
from fastapi.security import HTTPBasic, HTTPBasicCredentials

_basic = HTTPBasic(realm="RAG API")


def _same(supplied: str, expected: str) -> bool:
    # Constant-time comparison (avoids leaking how much of the value matched).
    return secrets.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8"))


def require_basic_auth(
    credentials: HTTPBasicCredentials = Depends(_basic),
) -> None:
    username = os.getenv("API_USERNAME", "")
    password = os.getenv("API_PASSWORD", "")

    if not username or not password:
        raise HTTPException(
            status_code=500,
            detail="API authentication is not configured. "
                   "Set API_USERNAME and API_PASSWORD in the .env file.",
        )

    # Evaluate both comparisons so timing does not reveal which one failed.
    username_ok = _same(credentials.username, username)
    password_ok = _same(credentials.password, password)

    if not (username_ok and password_ok):
        raise HTTPException(
            status_code=401,
            detail="Invalid username or password.",
            headers={"WWW-Authenticate": 'Basic realm="RAG API"'},
        )
