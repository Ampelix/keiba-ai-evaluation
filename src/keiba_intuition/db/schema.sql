CREATE TABLE IF NOT EXISTS source_documents (
  document_id TEXT PRIMARY KEY,
  source_url TEXT NOT NULL UNIQUE,
  source_domain TEXT NOT NULL,
  title TEXT NOT NULL,
  published_at TEXT,
  fetched_at TEXT NOT NULL,
  content_hash TEXT NOT NULL,
  summary TEXT NOT NULL,
  raw_saved INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'fetched',
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_source_documents_domain ON source_documents(source_domain);
CREATE INDEX IF NOT EXISTS idx_source_documents_hash ON source_documents(content_hash);

CREATE TABLE IF NOT EXISTS observations (
  observation_id TEXT PRIMARY KEY,
  document_id TEXT NOT NULL,
  race_id TEXT,
  horse_id TEXT,
  observation_type TEXT NOT NULL,
  observation_text TEXT NOT NULL,
  confidence REAL NOT NULL,
  source_url TEXT NOT NULL,
  time_validity TEXT,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_observations_document ON observations(document_id);
CREATE INDEX IF NOT EXISTS idx_observations_race_horse ON observations(race_id, horse_id);

CREATE TABLE IF NOT EXISTS situation_cases (
  case_id TEXT PRIMARY KEY,
  race_id TEXT NOT NULL,
  horse_id TEXT NOT NULL,
  race_date TEXT NOT NULL,
  case_json TEXT NOT NULL,
  result_json TEXT,
  created_at TEXT NOT NULL,
  UNIQUE(race_id, horse_id)
);

CREATE INDEX IF NOT EXISTS idx_situation_cases_race ON situation_cases(race_id);

CREATE TABLE IF NOT EXISTS case_reasoning (
  reasoning_id TEXT PRIMARY KEY,
  target_race_id TEXT NOT NULL,
  target_horse_id TEXT NOT NULL,
  similar_cases_json TEXT NOT NULL,
  reasoning_json TEXT NOT NULL,
  scores_json TEXT NOT NULL,
  created_at TEXT NOT NULL,
  UNIQUE(target_race_id, target_horse_id)
);

CREATE INDEX IF NOT EXISTS idx_case_reasoning_target ON case_reasoning(target_race_id, target_horse_id);

CREATE TABLE IF NOT EXISTS race_digests (
  race_id TEXT PRIMARY KEY,
  digest_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_race_digests_created ON race_digests(created_at);

CREATE TABLE IF NOT EXISTS horse_digests (
  horse_id TEXT PRIMARY KEY,
  digest_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_horse_digests_created ON horse_digests(created_at);

CREATE TABLE IF NOT EXISTS corpus_reasoning (
  reasoning_key TEXT PRIMARY KEY,
  scope_type TEXT NOT NULL,
  scope_id TEXT NOT NULL,
  reasoning_json TEXT NOT NULL,
  created_at TEXT NOT NULL,
  UNIQUE(scope_type, scope_id)
);

CREATE INDEX IF NOT EXISTS idx_corpus_reasoning_scope ON corpus_reasoning(scope_type, scope_id);

CREATE TABLE IF NOT EXISTS social_accounts (
  account_id TEXT PRIMARY KEY,
  platform TEXT NOT NULL,
  handle TEXT NOT NULL,
  display_name TEXT,
  trust_tier TEXT NOT NULL DEFAULT 'medium',
  source_weight REAL NOT NULL DEFAULT 0.5,
  notes TEXT,
  created_at TEXT NOT NULL,
  UNIQUE(platform, handle)
);

CREATE INDEX IF NOT EXISTS idx_social_accounts_platform ON social_accounts(platform, handle);

CREATE TABLE IF NOT EXISTS social_posts (
  post_id TEXT PRIMARY KEY,
  account_id TEXT,
  platform TEXT NOT NULL,
  post_url TEXT NOT NULL UNIQUE,
  content_hash TEXT NOT NULL,
  posted_at TEXT,
  race_id TEXT,
  horse_id TEXT,
  source_text TEXT NOT NULL,
  summary TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'imported',
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_social_posts_race_horse ON social_posts(race_id, horse_id);
CREATE INDEX IF NOT EXISTS idx_social_posts_account ON social_posts(account_id, posted_at);

CREATE TABLE IF NOT EXISTS preference_pairs (
  pair_id TEXT PRIMARY KEY,
  race_id TEXT NOT NULL,
  question_type TEXT NOT NULL,
  horse_a_id TEXT NOT NULL,
  horse_b_id TEXT NOT NULL,
  selected_horse_id TEXT NOT NULL,
  reason_short TEXT NOT NULL,
  confidence REAL NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS postmortems (
  postmortem_id TEXT PRIMARY KEY,
  race_id TEXT NOT NULL,
  horse_id TEXT,
  judgement_quality TEXT NOT NULL,
  missed_factor TEXT NOT NULL,
  lesson TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
  job_id TEXT PRIMARY KEY,
  job_type TEXT NOT NULL,
  target_type TEXT NOT NULL,
  target_id TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  status TEXT NOT NULL,
  attempt_count INTEGER NOT NULL DEFAULT 0,
  last_error TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs(status, created_at);
CREATE INDEX IF NOT EXISTS idx_jobs_type_target ON jobs(job_type, target_type, target_id);

CREATE TABLE IF NOT EXISTS crawl_frontier (
  frontier_id TEXT PRIMARY KEY,
  source_url TEXT NOT NULL UNIQUE,
  source_domain TEXT NOT NULL,
  source_type TEXT NOT NULL,
  priority_score REAL NOT NULL DEFAULT 0.5,
  allowed INTEGER NOT NULL DEFAULT 1,
  status TEXT NOT NULL DEFAULT 'pending',
  discovered_at TEXT NOT NULL,
  next_fetch_after TEXT,
  last_fetched_at TEXT,
  last_content_hash TEXT,
  fetch_attempt_count INTEGER NOT NULL DEFAULT 0,
  last_error TEXT
);

CREATE INDEX IF NOT EXISTS idx_crawl_frontier_status ON crawl_frontier(status, next_fetch_after);

CREATE TABLE IF NOT EXISTS llm_runs (
  llm_run_id TEXT PRIMARY KEY,
  job_id TEXT,
  model_name TEXT NOT NULL,
  prompt_hash TEXT NOT NULL,
  prompt_text TEXT NOT NULL,
  response_text TEXT NOT NULL,
  parsed_json TEXT,
  status TEXT NOT NULL,
  error TEXT,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_llm_runs_job ON llm_runs(job_id);

CREATE TABLE IF NOT EXISTS embeddings (
  embedding_id TEXT PRIMARY KEY,
  target_type TEXT NOT NULL,
  target_id TEXT NOT NULL,
  model_name TEXT NOT NULL,
  embedding_json TEXT NOT NULL,
  metadata_json TEXT,
  created_at TEXT NOT NULL,
  UNIQUE(target_type, target_id, model_name)
);

CREATE INDEX IF NOT EXISTS idx_embeddings_target ON embeddings(target_type, model_name);
