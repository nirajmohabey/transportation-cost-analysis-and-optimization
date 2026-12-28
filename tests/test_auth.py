from datetime import datetime
import os
import secrets
import unittest
from unittest.mock import patch

from src.auth import SecurityManager, User, UserRole, require_role


class AuthenticationTests(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    def test_key_is_required(self):
        for key in (None, "", "short", " " * 64, "x" * 64):
            with self.assertRaises(ValueError):
                SecurityManager(key)

    @patch.object(SecurityManager, "_load_users", return_value=None)
    def test_replacement_and_logout(self, _):
        manager = SecurityManager(secrets.token_hex(32))
        user = User("1", "test", "test@example.org", UserRole.VIEWER, datetime.now())
        manager.users_db[user.user_id] = user
        first = manager.generate_token(user)
        self.assertIs(manager.verify_token(first), user)
        current = manager.generate_token(user)
        self.assertIsNone(manager.verify_token(first))
        self.assertFalse(manager.revoke_token(first))
        self.assertIs(manager.verify_token(current), user)
        self.assertTrue(manager.revoke_token(current))
        self.assertIsNone(manager.verify_token(current))
        manager.generate_token(user)
        self.assertIsNone(manager.verify_token(current))


def test_role_guard_requires_active_verified_session(tmp_path, monkeypatch):
    import pytest

    monkeypatch.chdir(tmp_path)
    secret = secrets.token_hex(32)
    manager = SecurityManager(secret)
    password = secrets.token_urlsafe()
    manager.create_user("reviewer", "reviewer@example.org", password, UserRole.VIEWER)
    manager = SecurityManager(secret)
    assert manager.authenticate_user("reviewer", "x" * 73) is None
    user = manager.authenticate_user("reviewer", password)
    token = manager.generate_token(user)
    calls = []

    @require_role(UserRole.ANALYST)
    def report(value):
        calls.append(value)

    with pytest.raises(PermissionError):
        report(1, security_manager=manager, token=token)
    manager.update_user_role(user.user_id, UserRole.ANALYST)
    report(2, security_manager=manager, token=token)
    manager.deactivate_user(user.user_id)
    with pytest.raises(PermissionError):
        report(3, security_manager=manager, token=token)
    assert calls == [2]
