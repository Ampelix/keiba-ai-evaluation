CREATE TABLE IF NOT EXISTS source_documents (
  document_id TEXT PRIMARY KEY,
  source_url TEXT NOT NULL,
  source_domain TEXT NOT NULL,
  title TEXT NOT NULL,
  published_at TEXT,
  fetched_at TEXT NOT NULL,
  source_type TEXT NOT NULL,
  content_hash TEXT NOT NULL,
  summary TEXT NOT NULL,
  raw_stored INTEGER NOT NULL,
  license_note TEXT
);

CREATE TABLE IF NOT EXISTS document_observations (
  observation_id TEXT PRIMARY KEY,
  document_id TEXT NOT NULL,
  race_id TEXT,
  horse_id TEXT,
  observation_type TEXT NOT NULL,
  observation_text TEXT NOT NULL,
  confidence REAL NOT NULL,
  time_validity TEXT NOT NULL,
  evidence_short TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS embeddings (
  embedding_id TEXT PRIMARY KEY,
  target_type TEXT NOT NULL,
  target_id TEXT NOT NULL,
  model_name TEXT NOT NULL,
  embedding_vector TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS preference_pairs (
  pair_id TEXT PRIMARY KEY,
  race_id TEXT NOT NULL,
  question_type TEXT NOT NULL,
  horse_a_id TEXT NOT NULL,
  horse_b_id TEXT NOT NULL,
  preferred TEXT NOT NULL,
  labeler TEXT NOT NULL,
  confidence REAL NOT NULL,
  memo TEXT NOT NULL,
  created_at TEXT NOT NULL
);
