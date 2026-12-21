"""A MySQL server for the tests, started from the MySQL that is installed on this computer.

It gets its own empty data folder and a free port, and it stops when the tests are done. The
databases of an installed MySQL service are never touched, and no password is needed.
"""

from __future__ import annotations

import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import mysql.connector
from mysql.connector.abstracts import MySQLConnectionAbstract

START_TIMEOUT_S = 60


@dataclass(frozen=True)
class MySQLServer:
    """A server that the tests may change, and the login of its administrator."""

    port: int
    host: str = "127.0.0.1"
    user: str = "root"
    password: str = field(default="", repr=False)

    def connect(self) -> MySQLConnectionAbstract:
        """Log in as the administrator. Each statement is saved at once."""
        connection = mysql.connector.connect(
            host=self.host,
            port=self.port,
            user=self.user,
            password=self.password,
            autocommit=True,
            connection_timeout=5,
        )
        return cast(MySQLConnectionAbstract, connection)

    def execute(self, sql: str) -> list[tuple[object, ...]]:
        """Run one statement as the administrator and return its rows."""
        with self.connect() as connection, connection.cursor() as cursor:
            cursor.execute(sql)
            return cast("list[tuple[object, ...]]", cursor.fetchall() if cursor.description else [])

    def account(self, user: str) -> str:
        """A MySQL user's full name, with the host it logs in from, as GRANT and REVOKE take it."""
        [(host,)] = self.execute(f"SELECT host FROM mysql.user WHERE user = '{user}'")
        return f"'{user}'@'{host}'"


def find_mysqld() -> str | None:
    """The installed MySQL server program, or None. MariaDB's is a different server."""
    candidates = [shutil.which("mysqld")]
    candidates += map(str, Path("C:/Program Files/MySQL").glob("MySQL Server */bin/mysqld.exe"))
    for program in candidates:
        if program is not None:
            version = subprocess.run([program, "--version"], capture_output=True, text=True)
            if "MariaDB" not in version.stdout:
                return program
    return None


@contextmanager
def temporary_server(program: str, folder: Path) -> Iterator[MySQLServer]:
    """Run ``program`` with a new data folder inside ``folder`` until the block ends."""
    data = folder / "data"
    subprocess.run(
        [program, "--no-defaults", "--initialize-insecure", f"--datadir={data}"],
        check=True,
        capture_output=True,
        timeout=180,
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = MySQLServer(port=sock.getsockname()[1])
    options = [
        f"--datadir={data}",
        f"--port={server.port}",
        "--bind-address=127.0.0.1",
        "--mysqlx=OFF",
        "--skip-log-bin",
        # Nothing on it has to survive a power cut, so it needn't wait for the disk.
        "--innodb-flush-log-at-trx-commit=0",
        "--innodb-doublewrite=OFF",
        "--innodb-file-per-table=OFF",
        # On Windows, a second process would watch the server, and outlive it if it were killed.
        "--no-monitor" if sys.platform == "win32" else f"--socket={folder / 'mysql.sock'}",
    ]
    log_file = folder / "server.log"
    with log_file.open("w", encoding="utf-8") as log:
        process = subprocess.Popen([program, "--no-defaults", *options], stdout=log, stderr=log)
        try:
            _wait_until_ready(server, process, log_file)
            yield server
            server.execute("SHUTDOWN")
            process.wait(timeout=START_TIMEOUT_S)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def _wait_until_ready(server: MySQLServer, process: subprocess.Popen[bytes], log: Path) -> None:
    deadline = time.monotonic() + START_TIMEOUT_S
    while True:
        try:
            server.connect().close()
            return
        except mysql.connector.Error as exc:
            if process.poll() is not None or time.monotonic() > deadline:
                output = log.read_text(encoding="utf-8", errors="replace")
                raise RuntimeError(f"the temporary MySQL server didn't start: {output}") from exc
            time.sleep(0.2)
