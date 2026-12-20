-- RexDBG initial schema
-- Applied once per workspace. Enable foreign keys for every connection.

PRAGMA foreign_keys=ON;
PRAGMA journal_mode=WAL;
PRAGMA busy_timeout=5000;

CREATE TABLE models(
    id TEXT PRIMARY KEY,
    parent TEXT REFERENCES models(id),
    manifest TEXT NOT NULL,
    tensor_hash TEXT NOT NULL,
    relpath TEXT UNIQUE NOT NULL
);

CREATE TABLE runs(
    id TEXT PRIMARY KEY,
    model TEXT NOT NULL REFERENCES models(id),
    request TEXT NOT NULL,
    state TEXT NOT NULL,
    last_seq INTEGER NOT NULL DEFAULT 0,
    created TEXT NOT NULL,
    result TEXT,
    error TEXT
);

CREATE TABLE events(
    run TEXT NOT NULL REFERENCES runs(id),
    seq INTEGER NOT NULL,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY(run, seq)
);

CREATE TABLE snapshots(
    id TEXT PRIMARY KEY,
    run TEXT NOT NULL REFERENCES runs(id),
    seq INTEGER NOT NULL,
    relpath TEXT UNIQUE NOT NULL,
    bytes INTEGER NOT NULL CHECK(bytes >= 0),
    digest TEXT NOT NULL,
    FOREIGN KEY(run, seq) REFERENCES events(run, seq)
);

CREATE TABLE branches(
    id TEXT PRIMARY KEY,
    parent TEXT NOT NULL REFERENCES models(id),
    reference TEXT NOT NULL REFERENCES models(id),
    spec TEXT NOT NULL,
    result TEXT REFERENCES models(id),
    state TEXT NOT NULL,
    diff TEXT
);

CREATE TABLE evaluations(
    id TEXT PRIMARY KEY,
    spec TEXT NOT NULL,
    state TEXT NOT NULL,
    summary TEXT
);

CREATE TABLE outcomes(
    evaluation TEXT NOT NULL REFERENCES evaluations(id),
    condition TEXT NOT NULL,
    item TEXT NOT NULL,
    predicted INTEGER,
    expected INTEGER NOT NULL,
    error TEXT,
    PRIMARY KEY(evaluation, condition, item)
);

CREATE TABLE commands(
    id TEXT PRIMARY KEY,
    run TEXT NOT NULL REFERENCES runs(id),
    request TEXT NOT NULL,
    response TEXT NOT NULL
);

CREATE INDEX run_history ON runs(model, created);
CREATE INDEX events_run_seq ON events(run, seq);
CREATE INDEX snapshots_run_seq ON snapshots(run, seq);
CREATE INDEX branches_parent ON branches(parent);
CREATE INDEX evaluations_spec ON evaluations(spec);

PRAGMA user_version=1;