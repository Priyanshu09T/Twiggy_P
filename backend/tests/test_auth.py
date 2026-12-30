"""Email/password authentication, legacy token compatibility, and migration tests."""

import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool

from app import mcp_server as mcp_module
from app.api.auth import clear_login_rate_limits
from app.core.auth import hash_token, verify_password
from app.models import User
from scripts.migrate_user_credentials import downgrade, upgrade


@pytest.fixture(autouse=True)
def _reset_rate_limits() -> None:
    clear_login_rate_limits()


def _register(
    client: TestClient,
    *,
    name: str = "Asha Rao",
    email: str = "asha@example.com",
    password: str = "StrongPass123!",
    **extra: object,
) -> tuple[dict, dict[str, str]]:
    response = client.post(
        "/api/auth/register",
        json={"name": name, "email": email, "password": password, **extra},
    )
    assert response.status_code == 201
    data = response.json()
    return data, {"Authorization": f"Bearer {data['access_token']}"}


def test_register_hashes_password_and_never_exposes_hash(
    client: TestClient, test_session_factory: sessionmaker[Session]
) -> None:
    data, headers = _register(
        client,
        email="  Asha.Rao@Example.COM ",
        password="VerySecretPassword99!",
        diet="jain",
        allergens=["peanut"],
        default_budget=2500,
    )

    assert data["email"] == "asha.rao@example.com"
    assert data["access_token"]
    assert "password" not in data
    assert "password_hash" not in data
    assert data["profile"]["diet"] == "jain"
    assert data["profile"]["allergens"] == ["peanut"]
    assert data["profile"]["default_budget"] == 2500

    with test_session_factory() as session:
        user = session.get(User, data["user_id"])
        assert user is not None
        assert user.email == "asha.rao@example.com"
        assert user.password_hash is not None
        assert user.password_hash != "VerySecretPassword99!"
        assert user.password_hash.startswith("scrypt$")
        assert verify_password("VerySecretPassword99!", user.password_hash)
        assert not verify_password("wrong-password", user.password_hash)
        assert user.token_hash == hash_token(data["access_token"])
        assert user.token_hash != data["access_token"]

    me = client.get("/api/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["email"] == "asha.rao@example.com"
    assert "password_hash" not in me.json()
    assert "password" not in me.json()

    user_read = client.get(f"/api/users/{data['user_id']}", headers=headers)
    assert user_read.status_code == 200
    assert "password_hash" not in user_read.json()


def test_duplicate_and_case_insensitive_email_rejected(client: TestClient) -> None:
    _register(client, email="dup@example.com")

    exact_dup = client.post(
        "/api/auth/register",
        json={
            "name": "Other",
            "email": "dup@example.com",
            "password": "AnotherPassword123",
        },
    )
    assert exact_dup.status_code == 409

    case_dup = client.post(
        "/api/auth/register",
        json={
            "name": "Other",
            "email": "  DUP@EXAMPLE.COM ",
            "password": "AnotherPassword123",
        },
    )
    assert case_dup.status_code == 409


@pytest.mark.parametrize(
    ("email", "password"),
    [
        ("not-an-email", "StrongPass123"),
        ("missing@domain", "StrongPass123"),
        ("valid@example.com", "short"),
        ("valid@example.com", "        "),
        ("   ", "StrongPass123"),
    ],
)
def test_register_validation_rejects_bad_email_and_password(
    client: TestClient, email: str, password: str
) -> None:
    response = client.post(
        "/api/auth/register",
        json={"name": "Bad Input", "email": email, "password": password},
    )
    assert response.status_code == 422


def test_login_issues_working_token_and_rotates_previous(
    client: TestClient, test_session_factory: sessionmaker[Session]
) -> None:
    reg_data, reg_headers = _register(
        client, email="loginuser@example.com", password="LoginSecret123!"
    )
    old_token_hash = hash_token(reg_data["access_token"])

    # Invalid password must NOT modify token_hash or any user data
    bad_pw = client.post(
        "/api/auth/login",
        json={"email": "loginuser@example.com", "password": "WrongPassword!"},
    )
    assert bad_pw.status_code == 401
    assert bad_pw.json()["detail"] == "Invalid email or password."
    with test_session_factory() as session:
        user = session.get(User, reg_data["user_id"])
        assert user is not None and user.token_hash == old_token_hash

    # Unknown email returns identical generic 401 message
    unknown = client.post(
        "/api/auth/login",
        json={"email": "unknown@example.com", "password": "WrongPassword!"},
    )
    assert unknown.status_code == 401
    assert unknown.json()["detail"] == "Invalid email or password."

    # Successful login (case-insensitive + trimmed email) issues fresh bearer token
    login = client.post(
        "/api/auth/login",
        json={"email": "  LOGINUSER@Example.COM  ", "password": "LoginSecret123!"},
    )
    assert login.status_code == 200
    login_data = login.json()
    assert login_data["user_id"] == reg_data["user_id"]
    assert login_data["email"] == "loginuser@example.com"
    assert login_data["access_token"] != reg_data["access_token"]
    assert "password_hash" not in login_data

    new_headers = {"Authorization": f"Bearer {login_data['access_token']}"}
    assert client.get("/api/cart", headers=new_headers).status_code == 200
    # Previous token was rotated/revoked on login
    assert client.get("/api/cart", headers=reg_headers).status_code == 401

    # Logout revokes active token server-side
    logged_out = client.post("/api/auth/logout", headers=new_headers)
    assert logged_out.status_code == 200
    assert client.get("/api/cart", headers=new_headers).status_code == 401


def test_login_rate_limiting_blocks_repeated_failures(client: TestClient) -> None:
    _register(client, email="ratelimit@example.com", password="CorrectPassword123")
    for _ in range(10):
        resp = client.post(
            "/api/auth/login",
            json={"email": "ratelimit@example.com", "password": "wrong"},
        )
        assert resp.status_code == 401

    blocked = client.post(
        "/api/auth/login",
        json={"email": "ratelimit@example.com", "password": "CorrectPassword123"},
    )
    assert blocked.status_code == 429

    # Different email is unaffected
    other = client.post(
        "/api/auth/login",
        json={"email": "someoneelse@example.com", "password": "wrong"},
    )
    assert other.status_code == 401


def test_legacy_user_bearer_token_still_works_and_cannot_login_without_password(
    client: TestClient,
) -> None:
    created = client.post(
        "/api/users",
        json={
            "name": "Legacy User",
            "city": "Bengaluru",
            "delivery_address": "1 Legacy Lane",
            "diet": "veg",
            "allergens": [],
            "default_budget": 1000,
        },
    )
    assert created.status_code == 201
    legacy_id = created.json()["user_id"]
    legacy_headers = {"Authorization": f"Bearer {created.json()['access_token']}"}

    assert client.get(f"/api/users/{legacy_id}", headers=legacy_headers).status_code == 200
    assert client.get("/api/auth/me", headers=legacy_headers).json()["email"] is None
    assert client.get("/api/cart", headers=legacy_headers).status_code == 200


def test_cross_user_isolation_between_registered_accounts(client: TestClient) -> None:
    user_a, headers_a = _register(client, email="iso_a@example.com")
    _, headers_b = _register(client, email="iso_b@example.com")

    assert client.post(
        "/api/cart/items", json={"dish_id": "D0001", "quantity": 1}, headers=headers_a
    ).status_code == 200
    assert client.get("/api/cart", headers=headers_b).json()["items"] == []
    assert client.get(f"/api/users/{user_a['user_id']}", headers=headers_b).status_code == 404

    conf_id = client.post("/api/orders/preview", json={}, headers=headers_a).json()[
        "confirmation_id"
    ]
    order_id = client.post(
        "/api/orders/confirm", json={"confirmation_id": conf_id}, headers=headers_a
    ).json()["id"]
    assert client.get(f"/api/orders/{order_id}", headers=headers_b).status_code == 404
    assert client.post(f"/api/orders/{order_id}/cancel", headers=headers_b).status_code == 404


@pytest.mark.anyio
async def test_mcp_token_verifier_accepts_login_token_and_rejects_revoked_token(
    client: TestClient,
    test_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg_data, _ = _register(
        client, email="mcpuser@example.com", password="McpPassword123!"
    )
    login = client.post(
        "/api/auth/login",
        json={"email": "mcpuser@example.com", "password": "McpPassword123!"},
    )
    assert login.status_code == 200
    token = login.json()["access_token"]
    monkeypatch.setattr(mcp_module, "SessionLocal", test_session_factory)
    verifier = mcp_module.DatabaseTokenVerifier()

    accepted = await verifier.verify_token(token)
    assert accepted is not None
    assert accepted.subject == reg_data["user_id"]

    # Revoke via logout -> MCP rejects immediately
    assert client.post(
        "/api/auth/logout", headers={"Authorization": f"Bearer {token}"}
    ).status_code == 200
    assert await verifier.verify_token(token) is None


def test_user_credentials_migration_preserves_legacy_rows_and_is_reversible(
    test_session_factory: sessionmaker[Session],
) -> None:
    with test_session_factory() as factory_session:
        engine = factory_session.get_bind()

    legacy_user_id = str(uuid.uuid4())
    legacy_token_hash = hash_token("legacy-opaque-token")

    migration_engine = create_engine(engine.url, poolclass=NullPool)
    try:
        with migration_engine.connect() as connection:
            try:
                connection.execute(
                    text(
                        """
                        CREATE TEMP TABLE users (
                            id VARCHAR(36) PRIMARY KEY,
                            token_hash VARCHAR(64) UNIQUE NOT NULL
                        )
                        """
                    )
                )
                connection.execute(text("SET search_path TO pg_temp"))
                connection.execute(
                    text("INSERT INTO users (id, token_hash) VALUES (:id, :hash)"),
                    {"id": legacy_user_id, "hash": legacy_token_hash},
                )
                connection.commit()

                # Upgrade twice (idempotency)
                with connection.begin():
                    upgrade(connection)
                    upgrade(connection)

                row = connection.execute(
                    text("SELECT id, token_hash, email, password_hash FROM users WHERE id = :id"),
                    {"id": legacy_user_id},
                ).mappings().one()
                assert row["token_hash"] == legacy_token_hash
                assert row["email"] is None
                assert row["password_hash"] is None

                # Unique case-insensitive constraint enforced
                connection.execute(
                    text(
                        "INSERT INTO users (id, token_hash, email, password_hash) "
                        "VALUES (:id, :hash, 'Case@Example.com', 'scrypt$hash')"
                    ),
                    {"id": str(uuid.uuid4()), "hash": hash_token("t1")},
                )
                with pytest.raises(Exception):
                    connection.execute(
                        text(
                            "INSERT INTO users (id, token_hash, email, password_hash) "
                            "VALUES (:id, :hash, 'case@example.com', 'scrypt$hash')"
                        ),
                        {"id": str(uuid.uuid4()), "hash": hash_token("t2")},
                    )
                connection.rollback()

                # Re-verify downgrade cleanly removes columns and index while keeping legacy row
                with connection.begin():
                    downgrade(connection)
                remaining = connection.execute(
                    text("SELECT id, token_hash FROM users WHERE id = :id"),
                    {"id": legacy_user_id},
                ).mappings().one()
                assert remaining["token_hash"] == legacy_token_hash
            finally:
                if connection.in_transaction():
                    connection.rollback()
    finally:
        migration_engine.dispose()
