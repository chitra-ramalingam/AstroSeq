"""Independent local, append-only reviewer history; no canonical data writes."""
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

ASSESSMENTS = ('candidate-like', 'EB/variable', 'noise/artifact', 'unresolved')


class ReviewStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.executescript('''
            CREATE TABLE IF NOT EXISTS assessments (
              id INTEGER PRIMARY KEY, submission_id TEXT UNIQUE NOT NULL,
              epic TEXT NOT NULL, run_id TEXT NOT NULL, model_version TEXT NOT NULL,
              model_id TEXT NOT NULL, policy_version TEXT NOT NULL, policy_id TEXT NOT NULL,
              assessment TEXT NOT NULL, notes TEXT NOT NULL, evidence_references TEXT NOT NULL,
              reviewer TEXT NOT NULL, created_utc TEXT NOT NULL,
              previous_id INTEGER REFERENCES assessments(id));
            CREATE INDEX IF NOT EXISTS host_run ON assessments(epic, run_id, id);
            CREATE TRIGGER IF NOT EXISTS no_update BEFORE UPDATE ON assessments
              BEGIN SELECT RAISE(ABORT, 'Assessment history is append-only'); END;
            CREATE TRIGGER IF NOT EXISTS no_delete BEFORE DELETE ON assessments
              BEGIN SELECT RAISE(ABORT, 'Assessment history is append-only'); END;
            ''')

    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        return db

    def history(self, epic, run_id):
        with closing(self.connect()) as db:
            return [dict(r) for r in db.execute('SELECT * FROM assessments WHERE epic=? AND run_id=? ORDER BY id DESC', (epic, run_id))]

    def completed(self, run_id):
        with closing(self.connect()) as db:
            return {r[0] for r in db.execute('SELECT DISTINCT epic FROM assessments WHERE run_id=?', (run_id,))}

    def append(self, *, submission_id, epic, run_id, model_version, model_id, policy_version,
               policy_id, assessment, notes, evidence_references, reviewer, expected_previous):
        if assessment not in ASSESSMENTS or not reviewer.strip() or not submission_id.strip() or not epic.startswith('EPIC_'):
            raise ValueError('Choose a supported assessment and provide a reviewer identifier.')
        payload = (epic, run_id, model_version, model_id, policy_version, policy_id, assessment,
                   notes.strip(), evidence_references.strip(), reviewer.strip())
        with closing(self.connect()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            existing = db.execute('SELECT * FROM assessments WHERE submission_id=?', (submission_id,)).fetchone()
            if existing:
                keys = ('epic', 'run_id', 'model_version', 'model_id', 'policy_version', 'policy_id', 'assessment', 'notes', 'evidence_references', 'reviewer')
                if tuple(existing[k] for k in keys) != payload:
                    raise ValueError('Submission identifier already belongs to a different assessment. Reopen the host.')
                return existing['id']
            previous = db.execute('SELECT id FROM assessments WHERE epic=? AND run_id=? ORDER BY id DESC LIMIT 1', (epic, run_id)).fetchone()
            previous = previous[0] if previous else None
            if previous != expected_previous:
                raise ValueError('History changed in another session. Reopen this host before submitting.')
            cursor = db.execute('''INSERT INTO assessments
                (submission_id,epic,run_id,model_version,model_id,policy_version,policy_id,assessment,notes,evidence_references,reviewer,created_utc,previous_id)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                (submission_id, *payload, datetime.now(timezone.utc).isoformat(), previous))
            return cursor.lastrowid
