"""SQLite 持久化层: 登录会话 / 审核记录 / 已发布内容（Day 6）。

- 默认数据库: data/app.db（可用环境变量 CAMPUS_DB 覆盖；测试传 ":memory:" 或临时路径）
- 启动自动建表（CREATE TABLE IF NOT EXISTS），无需手工迁移
- 单进程内多线程共享一个连接，所有读写经 RLock 串行化；WAL 模式提升并发读性能
- 审核记录保存 evidence_span=[start,end]，与原文 text 一起落库，界面/报告随时可回溯
"""
import os
import secrets
import sqlite3
import threading
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    token      TEXT PRIMARY KEY,
    user_id    TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_records (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at       TEXT NOT NULL,
    user_id          TEXT,
    text             TEXT NOT NULL,
    label            TEXT NOT NULL,
    confidence       REAL NOT NULL,
    evidence         TEXT NOT NULL,
    evidence_start   INTEGER NOT NULL,
    evidence_end     INTEGER NOT NULL,
    evidence_keyword TEXT,
    source           TEXT NOT NULL,
    degraded         INTEGER NOT NULL,
    attempts         INTEGER NOT NULL,
    published        INTEGER NOT NULL,
    degrade_reason   TEXT
);
CREATE TABLE IF NOT EXISTS posts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    user_id    TEXT,
    text       TEXT NOT NULL,
    audit_id   INTEGER NOT NULL,
    FOREIGN KEY (audit_id) REFERENCES audit_records(id)
);
CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_records(id DESC);
CREATE INDEX IF NOT EXISTS idx_posts_created ON posts(id DESC);
CREATE INDEX IF NOT EXISTS idx_posts_user ON posts(user_id, id DESC);
"""


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _audit_dict(row):
    return {
        "record_id": row["id"],
        "created_at": row["created_at"],
        "user_id": row["user_id"],
        "text": row["text"],
        "label": row["label"],
        "confidence": float(row["confidence"]),
        "evidence": row["evidence"],
        "evidence_span": [int(row["evidence_start"]), int(row["evidence_end"])],
        "evidence_keyword": row["evidence_keyword"],
        "source": row["source"],
        "degraded": bool(row["degraded"]),
        "attempts": int(row["attempts"]),
        "published": bool(row["published"]),
        "degrade_reason": row["degrade_reason"],
    }


def _post_dict(row):
    return {
        "post_id": row["id"],
        "created_at": row["created_at"],
        "user_id": row["user_id"],
        "text": row["text"],
        "audit_id": row["audit_id"],
        "label": row["label"],
        "confidence": float(row["confidence"]),
        "evidence": row["evidence"],
        "evidence_span": [int(row["evidence_start"]), int(row["evidence_end"])],
        "evidence_keyword": row["evidence_keyword"],
        "source": row["source"],
        "degraded": bool(row["degraded"]),
    }


_POST_SELECT = ("SELECT p.*, a.label, a.confidence, a.evidence, a.evidence_start, "
                "a.evidence_end, a.evidence_keyword, a.source, a.degraded "
                "FROM posts p JOIN audit_records a ON a.id = p.audit_id")


class Store:
    """SQLite 持久化门面。连接惰性创建，close() 可重复调用。"""

    def __init__(self, path=":memory:"):
        self.path = path
        if path != ":memory:":
            parent = os.path.dirname(os.path.abspath(path))
            os.makedirs(parent, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        # 并发写冲突时等待而非立刻报 database is locked（毫秒）
        self.conn.execute("PRAGMA busy_timeout=5000")
        if path != ":memory:":
            self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    # ---------- 会话 ----------
    def create_session(self, user_id):
        token = secrets.token_hex(16)
        with self._lock:
            self.conn.execute(
                "INSERT INTO sessions(token, user_id, created_at) VALUES (?,?,?)",
                (token, user_id, _now()))
            self.conn.commit()
        return token

    def get_session(self, token):
        if not token:
            return None
        with self._lock:
            row = self.conn.execute(
                "SELECT user_id FROM sessions WHERE token=?", (token,)).fetchone()
        return row["user_id"] if row else None

    def delete_session(self, token):
        with self._lock:
            cur = self.conn.execute("DELETE FROM sessions WHERE token=?", (token,))
            self.conn.commit()
        return cur.rowcount > 0

    # ---------- 审核记录 ----------
    @staticmethod
    def _audit_values(user_id, text, audit, published):
        span = audit.get("evidence_span") or [0, 0]
        start, end = int(span[0]), int(span[1])
        return {
            "created_at": _now(),
            "user_id": user_id,
            "text": text,
            "label": audit["label"],
            "confidence": float(audit.get("confidence", 0.0)),
            "evidence": audit.get("evidence", ""),
            "evidence_start": start,
            "evidence_end": end,
            "evidence_keyword": audit.get("evidence_keyword"),
            "source": audit.get("source", "unknown"),
            "degraded": int(bool(audit.get("degraded", False))),
            "attempts": int(audit.get("attempts", 1)),
            "published": int(bool(published)),
            "degrade_reason": audit.get("degrade_reason"),
        }

    def _insert_audit_row(self, row):
        cols = ",".join(row)
        ph = ",".join("?" * len(row))
        cur = self.conn.execute(
            f"INSERT INTO audit_records({cols}) VALUES ({ph})", tuple(row.values()))
        saved = self.conn.execute(
            "SELECT * FROM audit_records WHERE id=?", (cur.lastrowid,)).fetchone()
        return _audit_dict(saved)

    def add_audit(self, user_id, text, audit, published):
        """保存一条审核结果, 返回完整记录（含 record_id 与 evidence_span）。"""
        values = self._audit_values(user_id, text, audit, published)
        with self._lock:
            rec = self._insert_audit_row(values)
            self.conn.commit()
        return rec

    def record_publish(self, user_id, text, audit, published):
        """单事务写入审核结果; published=True 时同时写入 posts。

        返回 (audit_record, post_or_None), 保证「发布成功」与 posts 行一致。
        """
        values = self._audit_values(user_id, text, audit, published)
        with self._lock:
            try:
                rec = self._insert_audit_row(values)
                post = None
                if published:
                    cur = self.conn.execute(
                        "INSERT INTO posts(created_at, user_id, text, audit_id) VALUES (?,?,?,?)",
                        (values["created_at"], user_id, text, rec["record_id"]))
                    row = self.conn.execute(
                        _POST_SELECT + " WHERE p.id=?", (cur.lastrowid,)).fetchone()
                    post = _post_dict(row)
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise
        return rec, post

    def get_audit(self, record_id):
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM audit_records WHERE id=?", (int(record_id),)).fetchone()
        return _audit_dict(row) if row else None

    def list_audits(self, limit=20, label=None):
        """按时间倒序（最新在前）返回审核记录; label 可筛选 normal/ad/abuse/privacy。"""
        limit = max(1, int(limit))
        sql = "SELECT * FROM audit_records"
        args = []
        if label:
            sql += " WHERE label=?"
            args.append(label)
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self.conn.execute(sql, args).fetchall()
        return [_audit_dict(r) for r in rows]

    # ---------- 已发布内容 ----------
    def add_post(self, user_id, text, audit_id):
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO posts(created_at, user_id, text, audit_id) VALUES (?,?,?,?)",
                (_now(), user_id, text, int(audit_id)))
            self.conn.commit()
            row = self.conn.execute(
                _POST_SELECT + " WHERE p.id=?", (cur.lastrowid,)).fetchone()
        return _post_dict(row)

    def list_posts(self, limit=20, user_id=None):
        """按时间倒序返回已发布内容（附带审核证据字段）。"""
        limit = max(1, int(limit))
        sql, args = _POST_SELECT, []
        if user_id:
            sql += " WHERE p.user_id=?"
            args.append(user_id)
        sql += " ORDER BY p.id DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self.conn.execute(sql, args).fetchall()
        return [_post_dict(r) for r in rows]

    # ---------- 统计与维护 ----------
    def stats(self):
        with self._lock:
            one = lambda q: int(self.conn.execute(q).fetchone()[0])  # noqa: E731
            return {
                "audit_total": one("SELECT COUNT(*) FROM audit_records"),
                "posts_total": one("SELECT COUNT(*) FROM posts"),
                "blocked_total": one("SELECT COUNT(*) FROM audit_records WHERE published=0"),
                "degraded_total": one("SELECT COUNT(*) FROM audit_records WHERE degraded=1"),
                "sessions": one("SELECT COUNT(*) FROM sessions"),
            }

    def close(self):
        with self._lock:
            if self.conn is not None:
                self.conn.close()
                self.conn = None
