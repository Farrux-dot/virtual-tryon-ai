"""CPU-only tests for the reviewed Studio v2 authentication mitigation."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
import secrets
import sys
import types
import unittest
from unittest.mock import patch

from fashn_modal.studio_v2_session import (
    REAUTHENTICATION_MESSAGE,
    SESSION_POLICY,
    credentials_match,
)


ROOT = Path(__file__).resolve().parents[1]
PATCH_MODULE = ROOT / "fashn_modal" / "studio_v2_auth_patch.py"


class MockProcessLocalGradioAuth:
    """Model Gradio 5.50's per-process cookie ID and in-memory token map."""

    def __init__(self, username="tester", password="correct-password"):
        self.username = username
        self.password = password
        self.cookie_id = secrets.token_urlsafe(8)
        self.tokens = {}

    def login(self, username, password):
        if not credentials_match(username, password, self.username, self.password):
            return None
        token = secrets.token_urlsafe(8)
        self.tokens[token] = username
        return self.cookie_id, token

    def authorized(self, cookie_id, token):
        return cookie_id == self.cookie_id and self.tokens.get(token) == self.username


class StudioV2AuthenticationTests(unittest.TestCase):
    def test_successful_login(self):
        process = MockProcessLocalGradioAuth()
        cookie = process.login("tester", "correct-password")
        self.assertIsNotNone(cookie)
        self.assertTrue(process.authorized(*cookie))

    def test_invalid_credentials_are_rejected(self):
        process = MockProcessLocalGradioAuth()
        self.assertIsNone(process.login("tester", "wrong-password"))
        self.assertIsNone(process.login("wrong-user", "correct-password"))
        self.assertFalse(credentials_match(None, "value", "tester", "value"))

    def test_authenticated_callback_access_does_not_require_gpu_in_test(self):
        process = MockProcessLocalGradioAuth()
        cookie = process.login("tester", "correct-password")
        backend_calls = []

        def mocked_generation_callback():
            if not process.authorized(*cookie):
                raise PermissionError("Not authenticated")
            backend_calls.append("mock only")
            return "validated"

        self.assertEqual(mocked_generation_callback(), "validated")
        self.assertEqual(backend_calls, ["mock only"])

    def test_expired_session_requires_fresh_login_before_backend_access(self):
        original = MockProcessLocalGradioAuth()
        old_cookie = original.login("tester", "correct-password")
        replacement = MockProcessLocalGradioAuth()
        backend_calls = []

        def protected_callback(process, cookie):
            if not process.authorized(*cookie):
                raise PermissionError("Not authenticated")
            backend_calls.append("mock only")

        self.assertFalse(replacement.authorized(*old_cookie))
        with self.assertRaises(PermissionError):
            protected_callback(replacement, old_cookie)
        self.assertEqual(backend_calls, [])

        new_cookie = replacement.login("tester", "correct-password")
        self.assertTrue(replacement.authorized(*new_cookie))
        protected_callback(replacement, new_cookie)
        self.assertEqual(backend_calls, ["mock only"])

    def test_unauthorized_callback_is_blocked_before_backend(self):
        process = MockProcessLocalGradioAuth()
        backend_calls = []

        def protected_callback(cookie_id, token):
            if not process.authorized(cookie_id, token):
                raise PermissionError("Not authenticated")
            backend_calls.append("unexpected")

        with self.assertRaises(PermissionError):
            protected_callback("stale-cookie", "stale-token")
        self.assertEqual(backend_calls, [])

    def test_session_policy_allows_cost_efficient_idle_shutdown(self):
        self.assertEqual(SESSION_POLICY.min_containers, 0)
        self.assertEqual(SESSION_POLICY.max_containers, 1)
        self.assertEqual(SESSION_POLICY.scaledown_window_seconds, 1_200)
        self.assertIn("shut down after inactivity", REAUTHENTICATION_MESSAGE)
        self.assertIn("refresh the page and sign in again", REAUTHENTICATION_MESSAGE)

    def test_patch_preserves_v2_names_interface_and_backend_contract(self):
        source = PATCH_MODULE.read_text(encoding="utf-8")
        ast.parse(source, filename=str(PATCH_MODULE))
        self.assertIn('STUDIO_V2_APP_NAME = "fashn-testing-studio"', source)
        self.assertIn('STUDIO_V2_BACKEND_APP_NAME = "fashn-vton-backend"', source)
        self.assertIn('STUDIO_V2_BACKEND_FUNCTION_NAME = "generate_tryon"', source)
        self.assertIn('STUDIO_V2_SECRET_NAME = "fashn-testing-auth"', source)
        self.assertIn("output_bytes, metadata = backend.remote(", source)
        self.assertIn("inputs=[person, garment, category, photo_type, steps, seed]", source)
        self.assertIn("metadata['test_id']", source)
        self.assertIn("metadata['duration_seconds']", source)
        self.assertIn("metadata['steps']", source)
        self.assertIn("auth=authenticate", source)
        self.assertIn("auth_message=REAUTHENTICATION_MESSAGE", source)
        self.assertIn("queue=False", source)
        self.assertNotIn("gpu=", source)
        self.assertNotIn(".deploy(", source)

    def test_modal_definition_import_is_cpu_only_and_makes_no_remote_call(self):
        class FakeImage:
            def __init__(self):
                self.operations = []

            def pip_install(self, *values, **options):
                self.operations.append(("pip_install", values, options))
                return self

            def add_local_python_source(self, *values, **options):
                self.operations.append(("add_local_python_source", values, options))
                return self

        class ImageFactory:
            @staticmethod
            def debian_slim(*values, **options):
                return FakeImage()

        class FakeApp:
            def __init__(self, name):
                self.name = name
                self.options = None

            def function(self, **options):
                self.options = options
                return lambda function: function

        class FakeSecret:
            def __init__(self, name):
                self.name = name

            @staticmethod
            def from_name(name):
                return FakeSecret(name)

        fake_modal = types.ModuleType("modal")
        fake_modal.Image = ImageFactory
        fake_modal.App = FakeApp
        fake_modal.Secret = FakeSecret
        fake_modal.asgi_app = lambda: (lambda function: function)

        module_name = "fashn_modal.studio_v2_auth_patch"
        sys.modules.pop(module_name, None)
        try:
            with patch.dict(sys.modules, {"modal": fake_modal}):
                module = importlib.import_module(module_name)
            self.assertEqual(module.app.name, "fashn-testing-studio")
            self.assertEqual(module.studio_auth.name, "fashn-testing-auth")
            self.assertEqual(module.studio_app.options["min_containers"], 0)
            self.assertEqual(module.studio_app.options["max_containers"], 1)
            self.assertEqual(module.studio_app.options["scaledown_window"], 1_200)
            self.assertNotIn("gpu", module.studio_app.options)
        finally:
            sys.modules.pop(module_name, None)


if __name__ == "__main__":
    unittest.main()
