"""Durable accounting shared by every DeepSeek HTTP attempt."""
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
from math import ceil
from pathlib import Path
import sqlite3
from time import time


class BudgetError(RuntimeError):
    pass


@dataclass(frozen=True)
class Policy:
    max_attempts: int
    max_usd: Decimal
    input_usd_per_million: Decimal
    output_usd_per_million: Decimal

    def __post_init__(self):
        if type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError("Нужен положительный лимит попыток")
        for value in (self.max_usd, self.input_usd_per_million, self.output_usd_per_million):
            if not isinstance(value, Decimal) or not value.is_finite() or not 0 < value <= 100000:
                raise ValueError("Укажите положительный лимит USD и проверенные тарифы")
        if int(self.max_usd * 10**9) < 1:
            raise ValueError("Лимит меньше единицы учёта")

    @classmethod
    def from_file(cls, path):
        fields = ("max_attempts", "max_usd", "input_usd_per_million", "output_usd_per_million")
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_float=Decimal)
            if type(data) is not dict or set(data) != set(fields):
                raise ValueError
            return cls(data[fields[0]], *(Decimal(data[field]) for field in fields[1:]))
        except (ValueError, TypeError, InvalidOperation):
            raise ValueError("Некорректный файл бюджета DeepSeek") from None

    def cost(self, input_tokens, output_tokens):
        """Round estimated USD up to integer billionths, assuming all input misses cache."""
        if any(type(n) is not int or n < 0 for n in (input_tokens, output_tokens)):
            raise ValueError("Некорректное количество токенов")
        return ceil((input_tokens * self.input_usd_per_million
                     + output_tokens * self.output_usd_per_million) * 1000)

    @property
    def fingerprint(self):
        return json.dumps([self.max_attempts, *map(str, (self.max_usd.normalize(),
                           self.input_usd_per_million.normalize(), self.output_usd_per_million.normalize()))])


class Ledger:
    def __init__(self, path, policy):
        self.path = Path(path).resolve()
        self.policy = policy

    @contextmanager
    def transaction(self, *, read_only=False):
        target = self.path.as_uri() + "?mode=ro" if read_only else self.path
        db = sqlite3.connect(target, uri=read_only, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("BEGIN" if read_only else "BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def configure(self, db):
        db.execute("CREATE TABLE IF NOT EXISTS policy (id INTEGER PRIMARY KEY CHECK(id=1), value TEXT NOT NULL)")
        db.execute("""CREATE TABLE IF NOT EXISTS attempt (
            id INTEGER PRIMARY KEY, job TEXT NOT NULL, state TEXT NOT NULL,
            started REAL NOT NULL, ended REAL, reserved INTEGER NOT NULL,
            cost INTEGER, input_tokens INTEGER, output_tokens INTEGER, code TEXT, result TEXT,
            group_name TEXT NOT NULL DEFAULT '', role TEXT NOT NULL DEFAULT 'generator'
        )""")
        columns = {row["name"] for row in db.execute("PRAGMA table_info(attempt)")}
        if "group_name" not in columns:
            db.execute("ALTER TABLE attempt ADD COLUMN group_name TEXT NOT NULL DEFAULT ''")
            db.execute("ALTER TABLE attempt ADD COLUMN role TEXT NOT NULL DEFAULT 'generator'")
        db.execute("INSERT OR IGNORE INTO policy VALUES (1, ?)", (self.policy.fingerprint,))
        self.check_policy(db)
        db.execute("""CREATE TABLE IF NOT EXISTS timeout_resolution (
            attempt_id INTEGER PRIMARY KEY REFERENCES attempt(id),
            accepted_at REAL, estimate INTEGER,
            reconciled_at REAL, input_tokens INTEGER, output_tokens INTEGER, cost INTEGER,
            CHECK ((accepted_at IS NULL AND estimate IS NULL)
                   OR (accepted_at IS NOT NULL AND estimate IS NOT NULL AND estimate >= 0)),
            CHECK ((reconciled_at IS NULL AND input_tokens IS NULL AND output_tokens IS NULL AND cost IS NULL)
                   OR (reconciled_at IS NOT NULL AND input_tokens IS NOT NULL
                       AND output_tokens IS NOT NULL AND cost IS NOT NULL)),
            CHECK (accepted_at IS NOT NULL OR reconciled_at IS NOT NULL)
        )""")

    def check_policy(self, db):
        row = db.execute("SELECT value FROM policy WHERE id=1").fetchone()
        if row is None or row[0] != self.policy.fingerprint:
            raise BudgetError("Журнал закреплён за другими лимитами и тарифами")

    def migrate(self):
        with self.transaction() as db:
            self.configure(db)

    @staticmethod
    def accounting(db):
        """One effective charge per HTTP attempt, including holds."""
        has_resolutions = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='timeout_resolution'"
        ).fetchone()
        if has_resolutions:
            resolution = """LEFT JOIN timeout_resolution AS r ON r.attempt_id = a.id"""
        else:
            resolution = """LEFT JOIN (SELECT NULL AS attempt_id, NULL AS accepted_at,
                NULL AS estimate, NULL AS reconciled_at, NULL AS input_tokens,
                NULL AS output_tokens, NULL AS cost) AS r ON 0"""
        columns = {row["name"] for row in db.execute("PRAGMA table_info(attempt)")}
        group_role = ("a.group_name, a.role" if "group_name" in columns
                      else "'' AS group_name, 'generator' AS role")
        return f"""WITH accounting AS (
            SELECT a.id, a.state, a.code, a.reserved, {group_role},
                   coalesce(r.input_tokens, a.input_tokens) AS input_tokens,
                   coalesce(r.output_tokens, a.output_tokens) AS output_tokens,
                   coalesce(r.cost, a.cost) AS known_cost,
                   r.estimate, r.accepted_at, r.reconciled_at,
                   CASE
                     WHEN a.state = 'overrun' OR a.state = 'started' THEN 1
                     WHEN a.state = 'unknown' AND r.attempt_id IS NULL THEN 1
                     ELSE 0
                   END AS blocking,
                   CASE
                     WHEN r.reconciled_at IS NOT NULL THEN 'confirmed'
                     WHEN r.accepted_at IS NOT NULL THEN 'accepted_estimate'
                     WHEN a.state IN ('started', 'unknown') THEN 'unresolved'
                     WHEN a.input_tokens IS NOT NULL THEN 'confirmed'
                     ELSE 'no_usage'
                   END AS expense_state,
                   coalesce(r.cost, r.estimate, a.cost, a.reserved) AS accounted_cost
            FROM attempt AS a {resolution}
        ) """

    def accept_estimate(self, attempt, *, confirmed=False):
        if confirmed is not True:
            raise BudgetError("Требуется явное подтверждение оценочного расхода")
        with self.transaction() as db:
            self.configure(db)
            row = db.execute("""SELECT a.state, a.code, a.reserved, r.accepted_at, r.reconciled_at
                                FROM attempt AS a LEFT JOIN timeout_resolution AS r ON r.attempt_id=a.id
                                WHERE a.id=?""", (attempt,)).fetchone()
            if not row or (row["state"], row["code"]) != ("unknown", "timeout"):
                raise BudgetError("Оценку можно принять только для неизвестного списания после таймаута")
            if row["reconciled_at"] is not None:
                raise BudgetError("Для попытки уже подтверждён usage")
            if row["accepted_at"] is None:
                db.execute("""INSERT INTO timeout_resolution(attempt_id, accepted_at, estimate)
                              VALUES (?,?,?)""", (attempt, time(), row["reserved"]))

    def amend(self, new_policy):
        if (new_policy.input_usd_per_million != self.policy.input_usd_per_million
                or new_policy.output_usd_per_million != self.policy.output_usd_per_million):
            raise BudgetError("Тарифы журнала закреплены. Нужна отдельная сверка при их изменении")
        with self.transaction() as db:
            self.configure(db)
            accounting = self.accounting(db)
            if db.execute(accounting + "SELECT 1 FROM accounting WHERE blocking LIMIT 1").fetchone():
                raise BudgetError("Сначала сверяйте незавершённые попытки и расхождения usage")
            total, spent = db.execute(
                accounting + "SELECT count(*), coalesce(sum(accounted_cost),0) FROM accounting"
            ).fetchone()
            if new_policy.max_attempts < total or int(new_policy.max_usd * 10**9) < spent:
                raise BudgetError("Новый лимит меньше учтённых расходов")
            db.execute("UPDATE policy SET value=? WHERE id=1", (new_policy.fingerprint,))

    def reconcile(self, attempt, usage):
        if len(usage) != 2 or any(type(n) is not int or not 0 <= n <= 10_000_000 for n in usage):
            raise ValueError("Некорректный подтверждённый usage")
        with self.transaction() as db:
            self.configure(db)
            row = db.execute("SELECT state,code FROM attempt WHERE id=?", (attempt,)).fetchone()
            if not row or row["state"] not in ("started", "unknown", "overrun"):
                raise BudgetError("Попытка не требует сверки")
            if (row["state"], row["code"]) == ("unknown", "timeout"):
                saved = db.execute("""SELECT input_tokens,output_tokens FROM timeout_resolution
                                      WHERE attempt_id=? AND reconciled_at IS NOT NULL""", (attempt,)).fetchone()
                if saved is not None:
                    if tuple(saved) != tuple(usage):
                        raise BudgetError("Для попытки уже подтверждён другой usage")
                    return
                db.execute("""INSERT INTO timeout_resolution
                              (attempt_id,reconciled_at,input_tokens,output_tokens,cost) VALUES (?,?,?,?,?)
                              ON CONFLICT(attempt_id) DO UPDATE SET reconciled_at=excluded.reconciled_at,
                              input_tokens=excluded.input_tokens, output_tokens=excluded.output_tokens,
                              cost=excluded.cost""", (attempt, time(), *usage, self.policy.cost(*usage)))
                return
            db.execute("""UPDATE attempt SET state='error', ended=?, cost=?, input_tokens=?,
                          output_tokens=?, code='provider_reconciled', result=NULL WHERE id=?""",
                       (time(), self.policy.cost(*usage), *usage, attempt))

    def pending(self):
        with self.transaction() as db:
            self.configure(db)
            return self.pending_rows(db, self.accounting(db))

    @staticmethod
    def pending_rows(db, accounting):
        return [dict(row) for row in db.execute(accounting + """
            SELECT id,state,code,reserved,input_tokens,output_tokens,role,expense_state
            FROM accounting WHERE blocking ORDER BY id""")]

    def reserve(self, job, estimate, max_tokens, *, group="", role="generator"):
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("Нужен положительный лимит выхода")
        cost = self.policy.cost(estimate, max_tokens)
        with self.transaction() as db:
            self.configure(db)
            cached = db.execute("SELECT result FROM attempt WHERE job=? AND state='succeeded'",
                                (job,)).fetchone()
            if cached:
                return None, json.loads(cached["result"])
            accounting = self.accounting(db)
            if db.execute(accounting + "SELECT 1 FROM accounting WHERE blocking AND state!='overrun' LIMIT 1").fetchone():
                raise BudgetError("Есть незавершённая попытка или неизвестное списание. Новые вызовы остановлены.")
            if db.execute("SELECT 1 FROM attempt WHERE state='overrun' LIMIT 1").fetchone():
                raise BudgetError("Фактический usage превысил предварительный резерв. Вызовы остановлены.")
            total, spent = db.execute(
                accounting + "SELECT count(*), coalesce(sum(accounted_cost),0) FROM accounting"
            ).fetchone()
            if total >= self.policy.max_attempts:
                raise BudgetError("Исчерпан лимит внешних попыток")
            if spent + cost > int(self.policy.max_usd * 10**9):
                raise BudgetError("Следующая попытка превышает оценочный лимит USD")
            row = db.execute("""INSERT INTO attempt(job,state,started,reserved,group_name,role)
                              VALUES (?,'started',?,?,?,?)""", (job, time(), cost, group, role))
            return row.lastrowid, None

    def finish(self, attempt, state, code, *, usage=None, result=None):
        input_tokens, output_tokens = usage if usage else (None, None)
        cost = self.policy.cost(*usage) if usage else (None if state == "unknown" else 0)
        with self.transaction() as db:
            row = db.execute("SELECT state,reserved FROM attempt WHERE id=?", (attempt,)).fetchone()
            if not row or row["state"] != "started":
                raise BudgetError("Невозможно завершить попытку с текущим состоянием")
            if cost is not None and cost > row["reserved"]:
                state = "overrun"
            db.execute("""UPDATE attempt SET state=?, ended=?, cost=?, input_tokens=?, output_tokens=?,
                          code=?, result=? WHERE id=?""",
                       (state, time(), cost, input_tokens, output_tokens, code,
                        json.dumps(result, ensure_ascii=False) if result is not None else None, attempt))
        if state == "overrun":
            raise BudgetError("Фактический usage превысил предварительный резерв")

    def summary(self, group=None):
        with self.transaction() as db:
            self.configure(db)
            return self.summary_rows(db, self.accounting(db), group)

    @staticmethod
    def summary_rows(db, accounting, group=None):
        return [dict(row) for row in db.execute(accounting + """
            SELECT state, role, expense_state, count(*) AS attempts, sum(input_tokens) AS input_tokens,
                   sum(output_tokens) AS output_tokens, sum(known_cost) AS estimated_usd_nanounits,
                   sum(reserved) AS reserved_usd_nanounits, sum(accounted_cost) AS accounted_usd_nanounits
              FROM accounting WHERE (? IS NULL OR group_name=?)
              GROUP BY state,role,expense_state ORDER BY state,role,expense_state""", (group, group))]

    def status(self):
        """Inspect the old or current schema in one read-only snapshot."""
        with self.transaction(read_only=True) as db:
            self.check_policy(db)
            accounting = self.accounting(db)
            totals = db.execute(accounting + """
                SELECT count(*) AS attempts, coalesce(sum(known_cost),0) AS confirmed_nanounits,
                       coalesce(sum(CASE WHEN expense_state='accepted_estimate' THEN estimate END),0)
                           AS accepted_estimate_nanounits,
                       coalesce(sum(CASE WHEN expense_state='unresolved' THEN accounted_cost END),0)
                           AS unresolved_reserved_nanounits,
                       coalesce(sum(accounted_cost),0) AS accounted_nanounits FROM accounting""").fetchone()
            limit = int(self.policy.max_usd * 10**9)
            migration_applied = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='timeout_resolution'"
            ).fetchone() is not None
            resolutions = [dict(row) for row in db.execute(accounting + """
                SELECT id, role, state, code, expense_state, reserved,
                       estimate, accepted_at, reconciled_at, input_tokens, output_tokens, known_cost
                FROM accounting WHERE accepted_at IS NOT NULL OR reconciled_at IS NOT NULL ORDER BY id""")]
            return dict(
                migration_applied=migration_applied, summary=self.summary_rows(db, accounting),
                pending=self.pending_rows(db, accounting), timeout_resolutions=resolutions,
                budget=dict(totals) | dict(limit_nanounits=limit,
                                          remaining_nanounits=max(0, limit - totals["accounted_nanounits"]),
                                          remaining_attempts=max(0, self.policy.max_attempts - totals["attempts"])))
