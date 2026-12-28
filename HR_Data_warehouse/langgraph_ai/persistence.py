"""PostgreSQL persistence for analyst conversations and dataset mappings."""
from __future__ import annotations
import json, os, uuid
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / '.env', override=False)
except ImportError:
    pass

_MIGRATION_DIR = Path(__file__).resolve().parents[1] / 'snowflake_hr_app' / 'sql' / 'postgres'
_SCHEMA_LOCK = RLock()
_SCHEMA_INITIALIZED = False

def _connect():
    """Open the existing configured PostgreSQL connection without exposing its DSN."""
    import psycopg2
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        host=os.getenv("POSTGRES_HOST", "localhost")
        port=os.getenv("POSTGRES_PORT", "5432")
        db=os.getenv("POSTGRES_DB", "")
        user=os.getenv("POSTGRES_USER", "")
        password=os.getenv("POSTGRES_PASSWORD", "")
        if not all((db,user,password)):
            raise RuntimeError("PostgreSQL chat persistence is not configured.")
        dsn=f"host={host} port={port} dbname={db} user={user} password={password}"
    return psycopg2.connect(dsn, connect_timeout=3)

def _apply_schema(conn):
    """Apply only the additive, idempotent AI Analyst migration in public."""
    with conn.cursor() as cur:
        for migration_path in sorted(_MIGRATION_DIR.glob("*.sql")):
            cur.execute(migration_path.read_text(encoding="utf-8"))
    conn.commit()

def initialize_schema():
    """Create/repair the AI tables before any repository query, once per process."""
    global _SCHEMA_INITIALIZED
    if _SCHEMA_INITIALIZED:
        return
    with _SCHEMA_LOCK:
        if _SCHEMA_INITIALIZED:
            return
        conn = _connect()
        try:
            _apply_schema(conn)
            _SCHEMA_INITIALIZED = True
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

@contextmanager
def connection():
    # Fail promptly when optional mapping persistence is offline; analysis
    # callers can then safely continue using the live selected-batch schema.
    initialize_schema()
    conn=_connect()
    try:
        with conn.cursor() as cur:
            cur.execute("SET search_path TO public")
        yield conn
    finally:
        conn.close()

def save_turn(conversation_id, batch_id, question, answer, result=None, user_id=None):
    with connection() as db, db.cursor() as cur:
        if user_id:
            cur.execute("SELECT 1 FROM ai_user_batches WHERE batch_id=%s AND user_id=%s", (batch_id, user_id))
            if not cur.fetchone(): raise PermissionError("The selected dataset does not belong to this account.")
        cur.execute("INSERT INTO ai_conversations(conversation_id,batch_id,user_id) VALUES (%s,%s,%s) ON CONFLICT(conversation_id) DO NOTHING",(conversation_id,batch_id,user_id))
        cur.execute("SELECT batch_id,user_id FROM ai_conversations WHERE conversation_id=%s FOR UPDATE",(conversation_id,))
        existing = cur.fetchone()
        if not existing or str(existing[0]) != str(batch_id): raise ValueError("Conversation is bound to a different dataset batch.")
        if user_id and str(existing[1]) != str(user_id): raise PermissionError("Conversation does not belong to this account.")
        cur.execute("UPDATE ai_conversations SET title=CASE WHEN title='New conversation' THEN LEFT(%s,100) ELSE title END,updated_at=now() WHERE conversation_id=%s",(question,conversation_id))
        cur.execute("INSERT INTO ai_messages(conversation_id,role,content,evidence,status) VALUES (%s,'user',%s,NULL,'received'),(%s,'assistant',%s,%s,%s)",(conversation_id,question,conversation_id,answer,json.dumps(result,default=str) if result else None,(result or {}).get('status','completed')))
        db.commit()

def create_conversation(batch_id, title='New conversation', user_id=None):
    cid=str(uuid.uuid4())
    with connection() as db, db.cursor() as cur:
        if user_id:
            cur.execute("SELECT 1 FROM ai_user_batches WHERE batch_id=%s AND user_id=%s",(batch_id,user_id))
            if not cur.fetchone(): raise PermissionError("The selected dataset does not belong to this account.")
        cur.execute('INSERT INTO ai_conversations(conversation_id,batch_id,title,user_id) VALUES (%s,%s,%s,%s)',(cid,batch_id,title,user_id)); db.commit()
    return cid

def get_conversation(cid, user_id=None):
    with connection() as db, db.cursor() as cur:
        query='SELECT conversation_id,batch_id,title,created_at,updated_at FROM ai_conversations WHERE conversation_id=%s'
        params=(cid,)
        if user_id:
            query += ' AND user_id=%s'; params=(cid,user_id)
        cur.execute(query,params); row=cur.fetchone()
        if not row:return None
        cur.execute('SELECT role,content,evidence,status,created_at FROM ai_messages WHERE conversation_id=%s ORDER BY message_id',(cid,))
        messages=[dict(role=r[0],content=r[1],evidence=r[2],status=r[3],created_at=r[4].isoformat()) for r in cur.fetchall()]
        return dict(conversation_id=str(row[0]),batch_id=str(row[1]),title=row[2],created_at=row[3].isoformat(),updated_at=row[4].isoformat(),messages=messages)

def list_conversations(user_id=None):
    with connection() as db, db.cursor() as cur:
        if user_id:
            cur.execute('SELECT conversation_id,batch_id,title,created_at,updated_at FROM ai_conversations WHERE user_id=%s ORDER BY updated_at DESC',(user_id,))
        else:
            cur.execute('SELECT conversation_id,batch_id,title,created_at,updated_at FROM ai_conversations ORDER BY updated_at DESC')
        return [dict(conversation_id=str(r[0]),batch_id=str(r[1]),title=r[2],created_at=r[3].isoformat(),updated_at=r[4].isoformat()) for r in cur.fetchall()]

def rename_conversation(cid,title,user_id=None):
    with connection() as db, db.cursor() as cur:
        query='UPDATE ai_conversations SET title=%s,updated_at=now() WHERE conversation_id=%s'
        params=(title[:100],cid)
        if user_id:
            query += ' AND user_id=%s'; params=(title[:100],cid,user_id)
        cur.execute(query,params); db.commit(); return cur.rowcount==1

def delete_conversation(cid,user_id=None):
    with connection() as db, db.cursor() as cur:
        query='DELETE FROM ai_conversations WHERE conversation_id=%s'; params=(cid,)
        if user_id:
            query += ' AND user_id=%s'; params=(cid,user_id)
        cur.execute(query,params); db.commit(); return cur.rowcount==1

def clear_all_conversations(user_id=None):
    with connection() as db, db.cursor() as cur:
        if user_id:
            cur.execute('DELETE FROM ai_conversations WHERE user_id=%s',(user_id,))
        else:
            cur.execute('DELETE FROM ai_conversations')
        db.commit()


def create_evaluation_session(user_id, batch_id, cases):
    """Create a user-owned evaluation and its pending cases atomically."""
    session_id = str(uuid.uuid4())
    prepared = [(str(uuid.uuid4()), str(case['category']), str(case['question']),
                 json.dumps(case.get('expected_answer'), default=str) if case.get('expected_answer') is not None else None,
                 str(case.get('expected_source') or 'not_provided')) for case in cases]
    with connection() as db, db.cursor() as cur:
        cur.execute("SELECT 1 FROM ai_user_batches WHERE batch_id=%s AND user_id=%s", (batch_id, user_id))
        if not cur.fetchone():
            raise PermissionError("The selected dataset does not belong to this account.")
        cur.execute("""INSERT INTO ai_test_sessions(session_id,user_id,batch_id,total_questions,session_status)
            VALUES (%s,%s,%s,%s,'RUNNING')""", (session_id, user_id, batch_id, len(prepared)))
        cur.executemany("""INSERT INTO ai_test_results(test_id,session_id,test_category,question,
            expected_answer,expected_source,execution_status,accuracy_status)
            VALUES (%s,%s,%s,%s,%s::jsonb,%s,'PENDING','NOT_EVALUATED')""",
            [(test_id, session_id, category, question, expected, source)
             for test_id, category, question, expected, source in prepared])
        db.commit()
    return session_id


def list_pending_evaluation_results(session_id, user_id):
    with connection() as db, db.cursor() as cur:
        cur.execute("""SELECT R.test_id,R.test_category,R.question,R.expected_answer,R.expected_source
            FROM ai_test_results R JOIN ai_test_sessions S ON S.session_id=R.session_id
            WHERE R.session_id=%s AND S.user_id=%s AND R.execution_status='PENDING'
            ORDER BY R.created_at,R.test_id""", (session_id, user_id))
        return [dict(test_id=str(row[0]), category=row[1], question=row[2],
                     expected_answer=row[3], expected_source=row[4]) for row in cur.fetchall()]


def update_evaluation_result(session_id, test_id, user_id, *, expected_source=None,
                             actual_answer=None, started_at=None, completed_at=None,
                             response_time_ms=None, execution_status='ERROR',
                             accuracy_status='NOT_EVALUATED', score=0,
                             evaluation_reason=None, error_message=None, trace_id=None):
    if execution_status not in {'PENDING','RUNNING','SUCCESS','FAILED','ERROR'}:
        raise ValueError('Invalid evaluation execution status.')
    if accuracy_status not in {'PASS','PARTIAL','FAIL','NOT_EVALUATED'}:
        raise ValueError('Invalid evaluation accuracy status.')
    encoded_actual = json.dumps(actual_answer, default=str) if actual_answer is not None else None
    with connection() as db, db.cursor() as cur:
        cur.execute("""UPDATE ai_test_results R SET actual_answer=%s::jsonb,started_at=%s,
            completed_at=%s,response_time_ms=%s,execution_status=%s,accuracy_status=%s,
            score=%s,evaluation_reason=%s,error_message=%s,trace_id=%s
            FROM ai_test_sessions S WHERE R.test_id=%s AND R.session_id=%s
            AND S.session_id=R.session_id AND S.user_id=%s""",
            (encoded_actual, started_at, completed_at, response_time_ms, execution_status,
             accuracy_status, score, evaluation_reason, error_message, trace_id,
             test_id, session_id, user_id))
        updated = cur.rowcount == 1
        db.commit()
        return updated


def finish_evaluation_session(session_id, user_id, session_status='SUCCESS'):
    if session_status not in {'SUCCESS','PARTIAL','FAILED','ERROR'}:
        raise ValueError('Invalid evaluation session status.')
    with connection() as db, db.cursor() as cur:
        cur.execute("""UPDATE ai_test_sessions S SET completed_at=now(),session_status=%s,
            passed_questions=(SELECT COUNT(*) FROM ai_test_results R WHERE R.session_id=S.session_id AND R.accuracy_status='PASS'),
            partial_questions=(SELECT COUNT(*) FROM ai_test_results R WHERE R.session_id=S.session_id AND R.accuracy_status='PARTIAL'),
            failed_questions=(SELECT COUNT(*) FROM ai_test_results R WHERE R.session_id=S.session_id AND R.accuracy_status='FAIL'),
            total_score=(SELECT COALESCE(SUM(R.score),0) FROM ai_test_results R WHERE R.session_id=S.session_id),
            max_score=(SELECT COALESCE(SUM(R.max_score),0) FROM ai_test_results R WHERE R.session_id=S.session_id AND R.accuracy_status <> 'NOT_EVALUATED'),
            accuracy_percentage=(SELECT ROUND(100.0*COUNT(*) FILTER (WHERE R.accuracy_status='PASS')/
                NULLIF(COUNT(*) FILTER (WHERE R.accuracy_status <> 'NOT_EVALUATED'),0),2)
                FROM ai_test_results R WHERE R.session_id=S.session_id),
            average_response_time_ms=(SELECT ROUND(AVG(R.response_time_ms)) FROM ai_test_results R WHERE R.session_id=S.session_id)
            WHERE S.session_id=%s AND S.user_id=%s""", (session_status, session_id, user_id))
        updated = cur.rowcount == 1
        db.commit()
        return updated


def _evaluation_result_dict(row):
    return dict(test_id=str(row[0]), session_id=str(row[1]), category=row[2], question=row[3],
                expected_answer=row[4], expected_source=row[5], actual_answer=row[6],
                started_at=row[7].isoformat() if row[7] else None,
                completed_at=row[8].isoformat() if row[8] else None,
                response_time_ms=row[9], execution_status=row[10], accuracy_status=row[11],
                score=float(row[12] or 0), max_score=float(row[13] or 0),
                evaluation_reason=row[14], error_message=row[15],
                trace_id=str(row[16]) if row[16] else None,
                created_at=row[17].isoformat() if row[17] else None)


def list_evaluation_sessions(user_id, limit=50):
    with connection() as db, db.cursor() as cur:
        cur.execute("""SELECT session_id,batch_id,started_at,completed_at,total_questions,
            passed_questions,partial_questions,failed_questions,total_score,max_score,
            accuracy_percentage,average_response_time_ms,session_status,created_at
            FROM ai_test_sessions WHERE user_id=%s ORDER BY started_at DESC LIMIT %s""",
            (user_id, max(1, min(int(limit), 100))))
        return [dict(session_id=str(r[0]),batch_id=str(r[1]),started_at=r[2].isoformat(),
                     completed_at=r[3].isoformat() if r[3] else None,total_questions=r[4],
                     passed_questions=r[5],partial_questions=r[6],failed_questions=r[7],
                     total_score=float(r[8] or 0),max_score=float(r[9] or 0),
                     accuracy_percentage=float(r[10]) if r[10] is not None else None,
                     average_response_time_ms=r[11],session_status=r[12],created_at=r[13].isoformat())
                for r in cur.fetchall()]


def get_evaluation_session(session_id, user_id):
    with connection() as db, db.cursor() as cur:
        cur.execute("""SELECT session_id,batch_id,started_at,completed_at,total_questions,
            passed_questions,partial_questions,failed_questions,total_score,max_score,
            accuracy_percentage,average_response_time_ms,session_status,created_at
            FROM ai_test_sessions WHERE session_id=%s AND user_id=%s""", (session_id, user_id))
        row = cur.fetchone()
        if not row:
            return None
        session = dict(session_id=str(row[0]),batch_id=str(row[1]),started_at=row[2].isoformat(),
                       completed_at=row[3].isoformat() if row[3] else None,total_questions=row[4],
                       passed_questions=row[5],partial_questions=row[6],failed_questions=row[7],
                       total_score=float(row[8] or 0),max_score=float(row[9] or 0),
                       accuracy_percentage=float(row[10]) if row[10] is not None else None,
                       average_response_time_ms=row[11],session_status=row[12],created_at=row[13].isoformat())
        cur.execute("""SELECT test_id,session_id,test_category,question,expected_answer,expected_source,
            actual_answer,started_at,completed_at,response_time_ms,execution_status,accuracy_status,
            score,max_score,evaluation_reason,error_message,trace_id,created_at
            FROM ai_test_results WHERE session_id=%s ORDER BY created_at,test_id""", (session_id,))
        session['results'] = [_evaluation_result_dict(result) for result in cur.fetchall()]
        return session

def _chat_job_dict(row):
    if not row:
        return None
    return {
        "request_id": str(row[0]), "fingerprint": row[1],
        "batch_id": str(row[2]) if row[2] is not None else None,
        "conversation_id": row[3], "status": row[4], "stage": row[5],
        "result": row[6], "error": row[7],
    }

def create_chat_job(request_id, fingerprint, batch_id, conversation_id=None, user_id=None):
    """Atomically create or retrieve a shared job record; return (job, created)."""
    with connection() as db, db.cursor() as cur:
        cur.execute("""DELETE FROM ai_analyst_jobs
            WHERE status IN ('completed','failed') AND updated_at < now() - interval '24 hours'""")
        cur.execute("""INSERT INTO ai_analyst_jobs
            (request_id,fingerprint,batch_id,conversation_id,user_id,status,stage)
            VALUES (%s,%s,%s,%s,%s,'queued','Understanding your question…')
            ON CONFLICT(request_id) DO NOTHING""",
            (request_id, fingerprint, batch_id, conversation_id, user_id))
        created = cur.rowcount == 1
        select_sql="""SELECT request_id,fingerprint,batch_id,conversation_id,status,stage,result,error
            FROM ai_analyst_jobs WHERE request_id=%s"""
        select_params=(request_id,)
        if user_id:
            select_sql += " AND user_id=%s"; select_params=(request_id,user_id)
        cur.execute(select_sql, select_params)
        job = _chat_job_dict(cur.fetchone())
        if not job:
            raise RuntimeError("The analyst job could not be read after it was created.")
        if job["fingerprint"] != fingerprint:
            raise ValueError("request_id was already used for a different analyst question.")
        db.commit()
        return job, created

def get_chat_job(request_id, user_id=None):
    with connection() as db, db.cursor() as cur:
        query="""SELECT request_id,fingerprint,batch_id,conversation_id,status,stage,result,error
            FROM ai_analyst_jobs WHERE request_id=%s"""
        params=(request_id,)
        if user_id:
            query += " AND user_id=%s"; params=(request_id,user_id)
        cur.execute(query,params)
        return _chat_job_dict(cur.fetchone())

def update_chat_job(request_id, *, status, stage, result=None, error=None, user_id=None):
    if status not in {"queued", "running", "completed", "failed"}:
        raise ValueError("Invalid analyst job status.")
    encoded_result = json.dumps(result, default=str) if result is not None else None
    encoded_error = json.dumps(error, default=str) if error is not None else None
    with connection() as db, db.cursor() as cur:
        query="""UPDATE ai_analyst_jobs SET status=%s,stage=%s,result=%s::jsonb,
            error=%s::jsonb,updated_at=now() WHERE request_id=%s"""
        params=(status, stage, encoded_result, encoded_error, request_id)
        if user_id:
            query += " AND user_id=%s"; params += (user_id,)
        cur.execute(query,params)
        updated = cur.rowcount == 1
        db.commit()
        return updated

def count_active_chat_jobs(user_id=None):
    with connection() as db, db.cursor() as cur:
        if user_id:
            cur.execute("SELECT COUNT(*) FROM ai_analyst_jobs WHERE user_id=%s AND status IN ('queued','running')",(user_id,))
        else:
            cur.execute("SELECT COUNT(*) FROM ai_analyst_jobs WHERE status IN ('queued','running')")
        row = cur.fetchone()
        return int(row[0] or 0) if row else 0

def save_mappings(batch_id, mappings, actual_schema):
    """Persist only mappings whose physical columns exist in this batch schema."""
    allowed={str(c.get('name','')).casefold() for c in actual_schema if isinstance(c,dict)}
    clean=[]
    for mapping in mappings:
        column=str(mapping.get('column_name','')).casefold()
        if column not in allowed: raise ValueError('Semantic mapping references a column outside this batch schema.')
        clean.append((batch_id,column,str(mapping['semantic_name']),json.dumps(mapping.get('aliases',[])),json.dumps(mapping.get('profile',{}),default=str)))
    with connection() as db, db.cursor() as cur:
        cur.executemany('''INSERT INTO ai_dataset_column_mappings(user_id,batch_id,column_name,semantic_name,aliases,profile)
            SELECT B.user_id,%s,%s,%s,%s::jsonb,%s::jsonb FROM ai_user_batches B WHERE B.batch_id=%s
            ON CONFLICT(batch_id,column_name,semantic_name) DO UPDATE SET user_id=EXCLUDED.user_id,
            aliases=EXCLUDED.aliases,profile=EXCLUDED.profile''',
            [(batch,column,semantic,aliases,profile,batch) for batch,column,semantic,aliases,profile in clean])
        db.commit()

def load_mappings(batch_id, actual_schema):
    allowed={str(c.get('name','')).casefold() for c in actual_schema if isinstance(c,dict)}
    with connection() as db, db.cursor() as cur:
        cur.execute('''SELECT M.column_name,M.semantic_name,M.aliases,M.profile
            FROM ai_dataset_column_mappings M JOIN ai_user_batches B ON B.batch_id=M.batch_id
             AND B.user_id=M.user_id WHERE M.batch_id=%s ORDER BY M.column_name,M.semantic_name''',(batch_id,))
        rows=cur.fetchall()
    return [dict(column_name=r[0],semantic_name=r[1],aliases=r[2],profile=r[3]) for r in rows if r[0].casefold() in allowed]


def assign_batch_owner(batch_id, user_id):
    with connection() as db, db.cursor() as cur:
        cur.execute("INSERT INTO ai_user_batches(batch_id,user_id) VALUES (%s,%s) ON CONFLICT(batch_id) DO NOTHING",(batch_id,user_id))
        cur.execute("SELECT user_id FROM ai_user_batches WHERE batch_id=%s",(batch_id,))
        row=cur.fetchone()
        if not row or str(row[0]) != str(user_id):
            db.rollback()
            raise PermissionError("This upload batch is already assigned to another account.")
        db.commit()


def owns_batch(batch_id, user_id):
    with connection() as db, db.cursor() as cur:
        cur.execute("SELECT 1 FROM ai_user_batches WHERE batch_id=%s AND user_id=%s",(batch_id,user_id))
        return cur.fetchone() is not None


def list_user_batch_ids(user_id):
    with connection() as db, db.cursor() as cur:
        cur.execute("SELECT batch_id FROM ai_user_batches WHERE user_id=%s ORDER BY created_at DESC",(user_id,))
        return [str(row[0]) for row in cur.fetchall()]


def claim_legacy_data(user_id, email, batch_ids):
    """One-time explicit claim; disabled unless the owner email is configured."""
    import os
    expected = str(os.getenv("HR_LEGACY_OWNER_EMAIL", "")).strip().lower()
    if not expected or str(email).strip().lower() != expected:
        raise PermissionError("Legacy-data ownership has not been configured for this account.")
    with connection() as db, db.cursor() as cur:
        cur.execute("INSERT INTO ai_legacy_ownership_claim(singleton,user_id) VALUES (TRUE,%s)", (user_id,))
        cur.executemany("INSERT INTO ai_user_batches(batch_id,user_id) VALUES (%s,%s) ON CONFLICT(batch_id) DO NOTHING",
                        [(batch_id,user_id) for batch_id in batch_ids])
        cur.execute("""UPDATE ai_conversations C SET user_id=%s WHERE user_id IS NULL
            AND EXISTS (SELECT 1 FROM ai_user_batches B WHERE B.batch_id=C.batch_id AND B.user_id=%s)""", (user_id,user_id))
        conversations = cur.rowcount
        cur.execute("""UPDATE ai_analyst_jobs J SET user_id=%s WHERE user_id IS NULL
            AND J.batch_id IS NOT NULL AND EXISTS (SELECT 1 FROM ai_user_batches B WHERE B.batch_id=J.batch_id AND B.user_id=%s)""", (user_id,user_id))
        jobs = cur.rowcount
        cur.execute("""UPDATE ai_dataset_column_mappings M SET user_id=%s WHERE user_id IS NULL
            AND EXISTS (SELECT 1 FROM ai_user_batches B WHERE B.batch_id=M.batch_id AND B.user_id=%s)""", (user_id,user_id))
        mappings = cur.rowcount
        db.commit()
    return {"batches": len(batch_ids), "conversations": conversations, "jobs": jobs, "mappings": mappings}
