-- The table parking_gate uses. SqlStore creates it automatically; this file is for creating it by hand
-- (for example when the app's database user may not run DDL). Written for PostgreSQL; for MySQL use
-- `INT AUTO_INCREMENT PRIMARY KEY` and `DATETIME` in place of SERIAL and TIMESTAMPTZ.

CREATE TABLE IF NOT EXISTS visits (
    id               SERIAL PRIMARY KEY,
    plate            VARCHAR(16)  NOT NULL,
    entered_at       TIMESTAMPTZ  NOT NULL,
    entry_confidence DOUBLE PRECISION,
    entry_camera     VARCHAR(64),
    exited_at        TIMESTAMPTZ,              -- NULL while the car is inside
    exit_confidence  DOUBLE PRECISION,
    exit_camera      VARCHAR(64)
);

CREATE INDEX IF NOT EXISTS ix_visits_plate ON visits (plate);
