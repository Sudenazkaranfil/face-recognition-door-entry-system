-- Users table for the face recognition door entry system (used by database/insert_users.py).
--   psql -d <your_db> -f schema.sql

CREATE TABLE IF NOT EXISTS users (
    id            SERIAL PRIMARY KEY,
    tr_id_no      TEXT NOT NULL,          -- bcrypt hash of the national ID number (never stored in plain text)
    first_name    TEXT NOT NULL,
    last_name     TEXT NOT NULL,
    email         TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,          -- bcrypt hash
    role          TEXT NOT NULL           -- free text, e.g. 'admin' or 'staff'
);
