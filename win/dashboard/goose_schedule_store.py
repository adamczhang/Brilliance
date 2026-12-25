"""Durable native schedule definitions and bounded occurrence history."""

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from goose_cron import Cron
from goose_scheduled_run import PREVIEW_LIMIT, import_recipes
from user_data import checked_path, store_json


def iso(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat() if timestamp is not None else None


def next_due(cron, now):
    return Cron(cron).next_after(datetime.fromtimestamp(now, timezone.utc)).timestamp()


def legacy_rows(owner):
    root = owner.paths.root
    _, jobs = owner._json("data", "schedule.json", fallback=[])
    _, consents = owner._json("brilliance-consent.json", fallback={})
    _, resume = owner._json("brilliance-resume.json", fallback=[])
    if (not isinstance(jobs, list) or not isinstance(consents, dict) or not isinstance(resume, list)
            or any(not isinstance(ident, str) for ident in resume)):
        raise ValueError("Invalid legacy schedule store.")
    rows = []
    for job in jobs:
        ident = job["id"]
        owner.validate_id(ident)
        path = checked_path(root, "data", "scheduled_recipes", ident + ".yaml")
        consent = consents[ident]
        if (Path(job["source"]) != path or job.get("parameters") or job.get("recipe_base_dir") is not None
                or path.stat().st_size > 1024 * 1024 or type(job["paused"]) is not bool):
            raise ValueError("Invalid legacy recipe.")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != consent["sha256"]:
            raise ValueError("Recipe approval changed.")
        owner._validate_consent(consent)
        rows.append(dict(id=ident, cron=job["cron"], consent=consent, yaml=raw.decode("utf-8"),
                         paused=(job["paused"] and ident not in resume) or not owner._provider_enabled(consent)))
    import_recipes(owner, rows)
    return rows


def pause_legacy(owner):
    # The old app resumes both unpaused jobs and paused jobs in its shutdown
    # journal. Keep the old definitions for rollback, with neither route active.
    path, jobs = owner._json("data", "schedule.json", fallback=[])
    journal, resume = owner._json("brilliance-resume.json", fallback=[])
    if (not isinstance(jobs, list) or any(not isinstance(job, dict) for job in jobs)
            or not isinstance(resume, list)):
        raise ValueError("Invalid legacy schedule store.")
    if any(job.get("paused") is not True for job in jobs):
        store_json(path, [{**job, "paused": True} for job in jobs])
    if resume:
        store_json(journal, [])


def check_sidecars(path):
    for suffix in ("-journal", "-wal", "-shm"):
        checked_path(path.parent, path.name + suffix)


def import_history(owner, db):
    # Read the pinned 1.62 session schema without starting a legacy scheduler.
    path = checked_path(owner.paths.root, "data", "sessions", "sessions.db")
    if not path.is_file():
        return
    check_sidecars(path)
    _, status = owner._json("brilliance-run-status.json", fallback={})
    sessions = status.get("sessions") if isinstance(status, dict) else None
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as old:
        old.execute("PRAGMA trusted_schema=OFF")
        for ident, in db.execute("SELECT id FROM schedules"):
            for sid, created, tokens in old.execute(
                    "SELECT id, strftime('%s', created_at), accumulated_total_tokens FROM sessions "
                    "WHERE schedule_id=? AND strftime('%s', created_at) IS NOT NULL "
                    "ORDER BY created_at DESC LIMIT 30", (ident,)):
                if not isinstance(sid, str) or not sid:
                    continue
                parts = []
                for role, content in old.execute(
                        "SELECT role, content_json FROM messages WHERE session_id=? ORDER BY id LIMIT 128", (sid,)):
                    if not isinstance(role, str) or not isinstance(content, (str, bytes)):
                        continue
                    try:
                        blocks = json.loads(content)
                    except (ValueError, RecursionError):
                        continue
                    for block in blocks if isinstance(blocks, list) else ():
                        if (isinstance(block, dict) and block.get("type") == "text"
                                and isinstance(block.get("text"), str)):
                            parts.append(role.title() + "\n\n" + block["text"][:PREVIEW_LIMIT])
                record = sessions.get(sid) if isinstance(sessions, dict) else None
                state = (record["state"] if isinstance(record, dict) and record.get("schedule_id") == ident
                         and isinstance(record.get("state"), str) else "unknown")
                skip = owner.relay.skip_for_session(sid) if owner.relay else None
                if skip:
                    state = "skipped"
                db.execute("INSERT INTO runs(id,job,started,state,tokens,preview) VALUES (?,?,?,?,?,?)",
                           (sid, ident, int(created), state, tokens, "\n".join(parts)[:PREVIEW_LIMIT]))


def insert(db, now, ident, cron, recipe, consent, paused=False, *, legacy=False):
    raw = json.dumps(recipe, ensure_ascii=False, allow_nan=False)
    approval = {**consent, "snapshot": hashlib.sha256(raw.encode()).hexdigest()}
    try:
        due = next_due(cron, now)
    except ValueError:
        if not legacy:
            raise
        # Keep unusual Croner extensions visible for editing. Never reinterpret
        # a previously approved calendar as a more frequent schedule.
        paused, due = True, None
    db.execute("INSERT INTO schedules VALUES (?,?,?,?,?,?)",
               (ident, cron, paused, None if paused else due, raw, json.dumps(approval)))


def open_store(owner, now):
    path = checked_path(owner.paths.root, "schedules.sqlite3")
    check_sidecars(path)
    db = sqlite3.connect(path, check_same_thread=False)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        with db:
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                db.execute("""CREATE TABLE schedules(
                    id TEXT PRIMARY KEY COLLATE NOCASE, cron TEXT NOT NULL, paused INTEGER NOT NULL,
                    due REAL, recipe TEXT NOT NULL, consent TEXT NOT NULL)""")
                db.execute("""CREATE TABLE runs(
                    id TEXT PRIMARY KEY, job TEXT NOT NULL REFERENCES schedules(id) ON DELETE CASCADE,
                    started REAL NOT NULL, state TEXT NOT NULL, seconds REAL, tokens INTEGER,
                    message TEXT, preview TEXT, manual INTEGER NOT NULL DEFAULT 0)""")
                db.execute("CREATE INDEX history ON runs(job,started DESC)")
                for row in legacy_rows(owner):
                    insert(db, now, row.pop("id"), legacy=True, **row)
                import_history(owner, db)
                db.execute("PRAGMA user_version=1")
            elif version not in (1, 2):
                raise ValueError("Unrecognized scheduler version.")
            db.execute("UPDATE runs SET state='interrupted' WHERE state='running'")
            for row in db.execute("SELECT id,consent,cron FROM schedules").fetchall():
                owner.validate_id(row["id"])
                if not owner._provider_enabled(json.loads(row["consent"])):
                    db.execute("UPDATE schedules SET paused=1,due=NULL WHERE id=?", (row["id"],))
        # Commit the imported intent first. On a failed file replacement, v1
        # retries this idempotent step before any native runs or edits can start.
        if version < 2:
            pause_legacy(owner)
            db.execute("PRAGMA user_version=2")
        return db
    except BaseException:
        db.close()
        raise


def history(db, ident, limit):
    return [dict(sessionId=row["id"], createdAt=iso(row["started"]), state=row["state"],
                 seconds=row["seconds"], tokens=row["tokens"], message=row["message"])
            for row in db.execute("SELECT id,started,state,seconds,tokens,message FROM runs "
                                  "WHERE job=? ORDER BY started DESC,rowid DESC LIMIT ?", (ident, limit))]


def manual_status(db, ident):
    row = db.execute("SELECT id,state,started,message FROM runs WHERE job=? AND manual=1 "
                     "ORDER BY started DESC,rowid DESC LIMIT 1", (ident,)).fetchone()
    if row:
        return {"state": row["state"], "session_id": row["id"], "created": iso(row["started"]),
                "message": row["message"]}


def record(db, run, message=None, *, manual=False):
    db.execute("INSERT INTO runs(id,job,started,state,message,manual) VALUES (?,?,?,?,?,?)",
               (run.id, run.job, run.started, "skipped" if message else "running", message, manual))
    db.execute("DELETE FROM runs WHERE job=? AND state!='running' AND id NOT IN "
               "(SELECT id FROM runs WHERE job=? ORDER BY started DESC,rowid DESC LIMIT 30)", (run.job, run.job))
