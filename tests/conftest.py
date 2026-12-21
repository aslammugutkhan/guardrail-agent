"""Shared fixtures.

Unit tests (``tests/unit``) need no server. Integration tests (``tests/integration``) need:

- MySQL, for the bank. They start a temporary server from the MySQL that is installed on this
  computer, or use the one on port ``GUARDRAIL_TEST_MYSQL_PORT``, as CI does.
- Ollama, for the tests marked ``model``. ``OLLAMA_HOST`` says where it runs (default
  http://127.0.0.1:11434), and ``GUARDRAIL_TEST_MODEL`` names the model to test (default
  llama3.2:3b), which must already be pulled. ``GUARDRAIL_TEST_NO_TOOLS_MODEL`` (default
  all-minilm) is a pulled model without tool support, for the test that such a model is refused.

A test whose server is missing fails with a message that says what to set up.
"""

from __future__ import annotations

import os
import socket
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from guardrail_agent.mysql_bank import Login, MySQLBank, set_up_database, start_over
from guardrail_agent.ollama_backend import (
    DEFAULT_OLLAMA_MODEL,
    OllamaError,
    OllamaLLM,
    resolve_host,
)
from temporary_mysql import MySQLServer, find_mysqld, temporary_server

MODEL = os.environ.get("GUARDRAIL_TEST_MODEL", DEFAULT_OLLAMA_MODEL)
NO_TOOLS_MODEL = os.environ.get("GUARDRAIL_TEST_NO_TOOLS_MODEL", "all-minilm")

# --- No server --------------------------------------------------------------------------------


@pytest.fixture
def closed_port() -> int:
    """A port on this machine that nothing listens on."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
    return port


@pytest.fixture
def closed_port_url(closed_port: int) -> str:
    return f"http://127.0.0.1:{closed_port}"


@pytest.fixture
def unreachable_llm(closed_port_url: str) -> OllamaLLM:
    """The Ollama backend, pointed at a closed port, for runs that must not call a model.

    The guardrails end these runs before any model call. If a run did call the model, the
    request would fail with "Can't reach Ollama", and so would the test.
    """
    return OllamaLLM(host=closed_port_url)


@pytest.fixture
def unreachable_bank(closed_port: int) -> MySQLBank:
    """The bank, pointed at a closed port, for tests that must not need its database, or that
    need it to be down."""
    return MySQLBank(Login("127.0.0.1", closed_port, "agent", "", "bank"))


# --- MySQL ------------------------------------------------------------------------------------


@pytest.fixture(scope="session")
def mysql_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[MySQLServer]:
    """A MySQL server that the tests may change, with its administrator's login."""
    port = os.environ.get("GUARDRAIL_TEST_MYSQL_PORT")
    if port:
        yield MySQLServer(port=int(port), password=os.environ.get("GUARDRAIL_TEST_MYSQL_PWD", ""))
        return
    program = find_mysqld()
    if program is None:
        pytest.fail(
            "The integration tests need MySQL: install MySQL Server 8, or set "
            "GUARDRAIL_TEST_MYSQL_PORT to the port of a server that they may change. The unit "
            "tests need no server: pytest tests/unit",
            pytrace=False,
        )
    with temporary_server(program, tmp_path_factory.mktemp("mysql")) as server:
        yield server


@contextmanager
def _new_bank(server: MySQLServer) -> Iterator[Login]:
    """A new bank with a name of its own, and its agent's login. Both are removed afterwards."""
    name = f"guardrail_test_{uuid.uuid4().hex[:12]}"
    login = set_up_database(
        server.host, server.port, server.user, server.password, database=name, app_user=name
    )
    yield login
    for database in (login.database, login.for_evals().database):
        server.execute(f"DROP DATABASE IF EXISTS {database}")
    server.execute(f"DROP USER {server.account(login.user)}")


@pytest.fixture(scope="session")
def shared_login(mysql_server: MySQLServer) -> Iterator[Login]:
    with _new_bank(mysql_server) as login:
        yield login


@pytest.fixture
def login(shared_login: Login, mysql_server: MySQLServer) -> Login:
    """The agent's own login to a bank with the demo data and no transfers. Most tests share its
    database, which starts over before each of them."""
    start_over(replace(shared_login, user=mysql_server.user, password=mysql_server.password))
    return shared_login


@pytest.fixture
def bank(login: Login) -> MySQLBank:
    return MySQLBank(login)


@pytest.fixture
def own_bank(mysql_server: MySQLServer) -> Iterator[MySQLBank]:
    """A bank that no other test uses, for a test that changes its tables or its MySQL user."""
    with _new_bank(mysql_server) as login:
        yield MySQLBank(login)


@pytest.fixture
def login_file(login: Login, tmp_path: Path) -> Path:
    """The agent's login, saved as the command line reads it."""
    path = tmp_path / "login" / "mysql.cnf"
    login.save(path)
    return path


# --- Ollama -----------------------------------------------------------------------------------


@pytest.fixture(scope="session")
def ollama_host() -> str:
    return resolve_host()


@pytest.fixture(scope="session")
def model_name(ollama_host: str) -> str:
    """The model under test, checked once per run: Ollama answers, the model is pulled, and it
    can call tools. If not, every test that needs it fails here with the reason and the fix."""
    try:
        OllamaLLM(MODEL, host=ollama_host).check_ready()
    except OllamaError as exc:
        pytest.fail(
            f"The tests on the model need Ollama at {ollama_host} with {MODEL} pulled: {exc} "
            "Set OLLAMA_HOST and GUARDRAIL_TEST_MODEL, or run only the tests that need no "
            'model: pytest -m "not model"',
            pytrace=False,
        )
    return MODEL


@pytest.fixture
def llm(model_name: str, ollama_host: str) -> OllamaLLM:
    """The model under test, served by Ollama."""
    return OllamaLLM(model_name, host=ollama_host)


@pytest.fixture
def no_tools_model(model_name: str) -> str:
    """A pulled model that can't call tools. Requesting ``model_name`` first means a run with
    no Ollama fails with the setup message instead of a confusing error here."""
    return NO_TOOLS_MODEL
