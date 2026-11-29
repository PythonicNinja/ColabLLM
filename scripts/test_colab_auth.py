#!/usr/bin/env python3
"""Offline unit tests for scripts/colab_auth.py across CLI token store layouts."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import colab_auth


def _fake_google_modules():
    """Minimal google.auth / google.oauth2 stand-ins so tests run on stdlib Python."""
    class RefreshError(Exception):
        pass

    class FakeCreds:
        def __init__(self, info):
            self._info = info
            self.refresh_token = info.get("refresh_token")
            self.token = info.get("token", "access-tok")

        @classmethod
        def from_authorized_user_info(cls, info):
            if not isinstance(info, dict):
                raise ValueError("not a dict")
            return cls(info)

        def refresh(self, request):
            if self._info.get("fail_refresh") == "expired":
                raise RefreshError("invalid_grant")
            if self._info.get("fail_refresh") == "network":
                raise OSError("network down")
            self.token = "refreshed-tok"

    google_mod = types.ModuleType("google")
    auth_mod = types.ModuleType("google.auth")
    exc_mod = types.ModuleType("google.auth.exceptions")
    exc_mod.RefreshError = RefreshError
    transport_mod = types.ModuleType("google.auth.transport")
    req_mod = types.ModuleType("google.auth.transport.requests")
    req_mod.Request = lambda: object()
    oauth2_mod = types.ModuleType("google.oauth2")
    creds_mod = types.ModuleType("google.oauth2.credentials")
    creds_mod.Credentials = FakeCreds
    auth_mod.exceptions = exc_mod
    return {
        "google": google_mod,
        "google.auth": auth_mod,
        "google.auth.exceptions": exc_mod,
        "google.auth.transport": transport_mod,
        "google.auth.transport.requests": req_mod,
        "google.oauth2": oauth2_mod,
        "google.oauth2.credentials": creds_mod,
    }


def _fake_keyring_modules(store: dict):
    class PasswordDeleteError(Exception):
        pass

    kr_mod = types.ModuleType("keyring")
    kr_err_mod = types.ModuleType("keyring.errors")
    kr_err_mod.PasswordDeleteError = PasswordDeleteError
    kr_mod.errors = kr_err_mod

    def get_password(service, user):
        if "get_err" in store:
            raise store["get_err"]
        return store.get((service, user))

    def set_password(service, user, value):
        if "set_err" in store:
            raise store["set_err"]
        store[(service, user)] = value

    def delete_password(service, user):
        if "del_err" in store:
            raise store["del_err"]
        if (service, user) not in store:
            raise PasswordDeleteError("not found")
        del store[(service, user)]

    kr_mod.get_password = get_password
    kr_mod.set_password = set_password
    kr_mod.delete_password = delete_password
    return {"keyring": kr_mod, "keyring.errors": kr_err_mod}


class ColabAuthTests(unittest.TestCase):
    SAMPLE_TOKEN = json.dumps({"refresh_token": "r-tok", "client_id": "cid", "client_secret": "csec"})
    SAMPLE_INFO = {
        "email": "user@example.com",
        "scope": " ".join(colab_auth.NEEDED),
    }

    def _run_status(self, fake_auth, extra_modules=None, version="0.8.0"):
        mods = _fake_google_modules()
        if extra_modules:
            mods.update(extra_modules)
        with mock.patch.dict(sys.modules, mods), \
                mock.patch.object(colab_auth, "_cli_auth", return_value=fake_auth), \
                mock.patch.object(colab_auth, "version", return_value=version), \
                mock.patch.object(colab_auth, "tokeninfo", return_value=self.SAMPLE_INFO):
            return colab_auth.cmd_status()

    def test_file_store_pre_080(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "token.json")
            fake_auth = types.SimpleNamespace(TOKEN_CONFIG_PATH=path)

            out = self._run_status(fake_auth, version="0.7.4")
            self.assertEqual(out, {"version": "0.7.4", "token": "none", "account": None})

            colab_auth._save_token(fake_auth, self.SAMPLE_TOKEN)
            self.assertTrue(os.path.exists(path))
            out = self._run_status(fake_auth, version="0.7.4")
            self.assertEqual(out, {"version": "0.7.4", "token": "ok", "account": "user@example.com"})

            buf = io.StringIO()
            with mock.patch.object(colab_auth, "_cli_auth", return_value=fake_auth), \
                    mock.patch.object(colab_auth, "_revoke", return_value=True), \
                    contextlib.redirect_stdout(buf):
                rc = colab_auth.cmd_logout()
            self.assertEqual(rc, 0)
            self.assertEqual(buf.getvalue().strip(), "LOGOUT ok")
            self.assertFalse(os.path.exists(path))

    def test_keyring_store_080_status_save_and_logout(self):
        with tempfile.TemporaryDirectory() as td:
            legacy = os.path.join(td, "token.json")
            store = {}
            kr_mods = _fake_keyring_modules(store)

            def get_kr():
                return kr_mods["keyring"].get_password("google-colab-cli", "oauth_token")

            def save_kr(text):
                kr_mods["keyring"].set_password("google-colab-cli", "oauth_token", text)

            def rm_legacy():
                if os.path.exists(legacy):
                    os.remove(legacy)

            fake_auth = types.SimpleNamespace(
                KEYRING_SERVICE_NAME="google-colab-cli",
                KEYRING_USERNAME="oauth_token",
                LEGACY_TOKEN_PATH=legacy,
                _get_token_from_keyring=get_kr,
                _save_token_to_keyring=save_kr,
                _remove_legacy_token=rm_legacy,
                _run_with_timeout=lambda fn, *a, timeout=30.0: fn(*a),
            )

            # Empty keyring and no legacy file -> signed out
            out = self._run_status(fake_auth, kr_mods)
            self.assertEqual(out, {"version": "0.8.0", "token": "none", "account": None})

            # Legacy file only -> read without deleting (status is read-only)
            with open(legacy, "w", encoding="utf-8") as fh:
                fh.write(self.SAMPLE_TOKEN)
            out = self._run_status(fake_auth, kr_mods)
            self.assertEqual(out, {"version": "0.8.0", "token": "ok", "account": "user@example.com"})
            self.assertTrue(os.path.exists(legacy))

            # Saving writes to keyring and cleans up legacy file
            colab_auth._save_token(fake_auth, self.SAMPLE_TOKEN)
            self.assertEqual(store[("google-colab-cli", "oauth_token")], self.SAMPLE_TOKEN)
            self.assertFalse(os.path.exists(legacy))

            # Status reads from keyring
            out = self._run_status(fake_auth, kr_mods)
            self.assertEqual(out, {"version": "0.8.0", "token": "ok", "account": "user@example.com"})

            # Logout revokes and deletes keyring entry
            buf = io.StringIO()
            with mock.patch.dict(sys.modules, kr_mods), \
                    mock.patch.object(colab_auth, "_cli_auth", return_value=fake_auth), \
                    mock.patch.object(colab_auth, "_revoke", return_value=True) as rev, \
                    contextlib.redirect_stdout(buf):
                rc = colab_auth.cmd_logout()
            self.assertEqual(rc, 0)
            self.assertEqual(buf.getvalue().strip(), "LOGOUT ok")
            rev.assert_called_once_with(self.SAMPLE_TOKEN)
            self.assertNotIn(("google-colab-cli", "oauth_token"), store)

            # Logout when already signed out is a no-op
            buf = io.StringIO()
            with mock.patch.dict(sys.modules, kr_mods), \
                    mock.patch.object(colab_auth, "_cli_auth", return_value=fake_auth), \
                    contextlib.redirect_stdout(buf):
                rc = colab_auth.cmd_logout()
            self.assertEqual(rc, 0)
            self.assertEqual(buf.getvalue().strip(), "LOGOUT ok")

    def test_keyring_error_reports_unverified_not_crash(self):
        with tempfile.TemporaryDirectory() as td:
            legacy = os.path.join(td, "token.json")
            fake_auth = types.SimpleNamespace(
                KEYRING_SERVICE_NAME="google-colab-cli",
                KEYRING_USERNAME="oauth_token",
                LEGACY_TOKEN_PATH=legacy,
                _get_token_from_keyring=mock.Mock(side_effect=TimeoutError("keyring locked")),
            )

            out = self._run_status(fake_auth)
            self.assertEqual(out["version"], "0.8.0")
            self.assertEqual(out["token"], "unverified")
            self.assertIn("keyring locked", out["error"])

            # If a legacy file still exists, status falls back to it even when keyring fails
            with open(legacy, "w", encoding="utf-8") as fh:
                fh.write(self.SAMPLE_TOKEN)
            out = self._run_status(fake_auth)
            self.assertEqual(out, {"version": "0.8.0", "token": "ok", "account": "user@example.com"})

    def test_unsupported_store_reports_unverified(self):
        fake_auth = types.SimpleNamespace()
        out = self._run_status(fake_auth, version="9.9.9")
        self.assertEqual(out["version"], "9.9.9")
        self.assertEqual(out["token"], "unverified")
        self.assertIn("unsupported", out["error"])


if __name__ == "__main__":
    unittest.main()
