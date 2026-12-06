import os
import sys

import psycopg2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import DB_SETTINGS  # noqa: E402  (settings come from .env, see .env.example)


def get_connection():
    """Open a connection to the PostgreSQL user database configured in .env."""
    return psycopg2.connect(**DB_SETTINGS)
