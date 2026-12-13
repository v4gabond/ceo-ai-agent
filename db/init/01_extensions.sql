-- pgvector + pgcrypto
-- Extensions for CEO AI Agent state, audit, and semantic context store

BEGIN;

CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;

COMMIT;
