from datetime import datetime
import os
import secrets
import unittest
from unittest.mock import patch

from src.auth import SecurityManager, User, UserRole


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
