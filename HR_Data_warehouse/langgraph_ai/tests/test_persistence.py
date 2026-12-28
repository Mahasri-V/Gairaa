"""SQL-level repository tests with an isolated DB-API cursor fake."""
import json
from datetime import datetime, timezone, timedelta
from uuid import uuid4
import pytest
from langgraph_ai import persistence as repo

class DB:
    def __init__(self): self.conversations={}; self.messages=[]; self.mappings=[]; self.jobs={}; self.batch_owners={}; self.commits=0; self.rollbacks=0
    def cursor(self): return Cur(self)
    def commit(self): self.commits+=1
    def rollback(self): self.rollbacks+=1
    def close(self): pass
class Cur:
    def __init__(self,db): self.db=db; self.rows=[]; self.rowcount=0
    def __enter__(self): return self
    def __exit__(self,*a): return False
    def execute(self,sql,p=()):
        s=' '.join(sql.lower().split()); self.rows=[]; self.rowcount=0
        if s.startswith('delete from ai_analyst_jobs'):
            self.rowcount=0
        elif 'insert into ai_analyst_jobs' in s:
            rid,fingerprint,batch,cid,user=p
            if str(rid) not in self.db.jobs:
                self.db.jobs[str(rid)]=[str(rid),fingerprint,str(batch) if batch else None,cid,user,'queued',
                                        'Understanding your question…',None,None,datetime.now(timezone.utc),datetime.now(timezone.utc)]
                self.rowcount=1
        elif s.startswith('select request_id,fingerprint,batch_id,conversation_id,status,stage,result,error'):
            row=self.db.jobs.get(str(p[0]));
            if row and 'and user_id=%s' in s and str(row[4])!=str(p[1]): row=None
            self.rows=[tuple(row[:4]+row[5:9])] if row else []
        elif s.startswith('update ai_analyst_jobs set'):
            status,stage,result,error,rid,*_user=p; row=self.db.jobs.get(str(rid)); self.rowcount=bool(row)
            if row:
                row[5:9]=[status,stage,json.loads(result) if result else None,json.loads(error) if error else None]
                row[10]=datetime.now(timezone.utc)
        elif s.startswith('select count(*) from ai_analyst_jobs'):
            self.rows=[(sum(job[5] in {'queued','running'} for job in self.db.jobs.values()),)]
        elif 'insert into ai_conversations' in s:
            cid,batch,*tail=p; title=tail[0] if len(tail)>1 else 'New conversation'; user=tail[-1] if tail else None
            self.db.conversations.setdefault(str(cid),[str(cid),str(batch),title,user,datetime.now(timezone.utc),datetime.now(timezone.utc)]); self.rowcount=1
        elif s.startswith('select batch_id,user_id from ai_conversations'):
            row=self.db.conversations.get(str(p[0])); self.rows=[(row[1],row[3])] if row else []
        elif s.startswith('select 1 from ai_user_batches'):
            self.rows=[(1,)] if self.db.batch_owners.get(str(p[0]))==str(p[1]) else []
        elif s.startswith('insert into ai_user_batches'):
            batch,user=p
            self.db.batch_owners.setdefault(str(batch),str(user)); self.rowcount=1
        elif s.startswith('select user_id from ai_user_batches'):
            owner=self.db.batch_owners.get(str(p[0])); self.rows=[(owner,)] if owner else []
        elif s.startswith('select batch_id from ai_user_batches'):
            self.rows=[(batch,) for batch,user in self.db.batch_owners.items() if user==str(p[0])]
        elif s.startswith('update ai_conversations set title=case'):
            row=self.db.conversations[str(p[1])]; row[2]=p[0][:100]; row[5]=datetime.now(timezone.utc); self.rowcount=1
        elif s.startswith('insert into ai_messages'):
            cid,q,_,a,evidence,status=p; now=datetime.now(timezone.utc); self.db.messages += [[cid,'user',q,None,'received',now],[cid,'assistant',a,json.loads(evidence) if evidence else None,status,now+timedelta(microseconds=1)]]
        elif s.startswith('select conversation_id,batch_id,title'):
            if 'where conversation_id' in s:
                row=self.db.conversations.get(str(p[0]));
                if row and 'and user_id=%s' in s and str(row[3])!=str(p[1]): row=None
                self.rows=[tuple(row[:3]+row[4:6])] if row else []
            elif 'where user_id=%s' in s:
                self.rows=[tuple(r[:3]+r[4:6]) for r in self.db.conversations.values() if str(r[3])==str(p[0])]
            else: self.rows=[tuple(r[:3]+r[4:6]) for r in self.db.conversations.values()]
        elif s.startswith('select role,content,evidence,status,created_at'):
            self.rows=[tuple(r[1:]) for r in self.db.messages if r[0]==str(p[0])]
        elif s.startswith('update ai_conversations set title=%s'):
            row=self.db.conversations.get(str(p[1])); self.rowcount=bool(row)
            if row: row[2]=p[0]; row[5]=datetime.now(timezone.utc)
        elif s.startswith('delete from ai_conversations where'):
            self.rowcount=bool(self.db.conversations.pop(str(p[0]),None)); self.db.messages=[m for m in self.db.messages if m[0]!=str(p[0])]
        elif s.startswith('delete from ai_conversations'):
            self.db.conversations.clear(); self.db.messages.clear()
        elif 'insert into ai_dataset_column_mappings' in s:
            if p[5] in self.db.batch_owners:
                self.db.mappings.append([p[5],p[1],p[2],json.loads(p[3]),json.loads(p[4]),self.db.batch_owners[p[5]]])
        elif s.startswith('select m.column_name,m.semantic_name,m.aliases,m.profile'):
            self.rows=[(x[1],x[2],x[3],x[4]) for x in self.db.mappings if x[0]==p[0] and self.db.batch_owners.get(x[0])==x[5]]
        else: raise AssertionError(f'Unhandled repository SQL: {sql}')
    def executemany(self,sql,rows):
        for row in rows:self.execute(sql,row)
    def fetchone(self): return self.rows.pop(0) if self.rows else None
    def fetchall(self): return self.rows

@pytest.fixture
def db(monkeypatch):
    database=DB(); monkeypatch.setattr(repo,'connection',lambda: _context(database)); return database
from contextlib import contextmanager
@contextmanager
def _context(db): yield db

def test_repository_crud_order_status_and_batch(db):
    batch=str(uuid4()); cid=repo.create_conversation(batch); repo.save_turn(cid,batch,'first question','answer one')
    repo.save_turn(cid,batch,'second question','failed answer',{'status':'failed'})
    item=repo.get_conversation(cid)
    assert item['batch_id']==batch and [m['role'] for m in item['messages']]==['user','assistant']*2
    assert [m['content'] for m in item['messages']]==['first question','answer one','second question','failed answer']
    assert item['messages'][3]['status']=='failed' and item['messages'][0]['created_at'] <= item['messages'][1]['created_at']
    assert repo.list_conversations()[0]['conversation_id']==cid
    assert repo.rename_conversation(cid,'renamed') and repo.get_conversation(cid)['title']=='renamed'
    with pytest.raises(ValueError): repo.save_turn(cid,str(uuid4()),'cross batch','bad')
    assert repo.delete_conversation(cid) and repo.get_conversation(cid) is None

def test_clear_all_and_batch_schema_mapping(db):
    a,b=str(uuid4()),str(uuid4()); ca=repo.create_conversation(a); cb=repo.create_conversation(b)
    schema=[{'name':'monthly_income','stored_types':['NUMBER']}]
    db.batch_owners[a]='user-a'
    repo.save_mappings(a,[{'column_name':'Monthly_Income','semantic_name':'salary','aliases':['pay']}],schema)
    assert repo.load_mappings(a,schema)[0]['semantic_name']=='salary'
    assert repo.load_mappings(b,schema)==[]
    with pytest.raises(ValueError): repo.save_mappings(a,[{'column_name':'department','semantic_name':'team'}],schema)
    repo.clear_all_conversations(); assert repo.list_conversations()==[]

def test_connection_and_sql_errors_propagate(monkeypatch):
    def broken(): raise OSError('db offline')
    monkeypatch.setattr(repo,'connection',broken)
    with pytest.raises(OSError): repo.list_conversations()


def test_user_scoped_conversation_and_batch_ownership(db):
    batch_a,batch_b=str(uuid4()),str(uuid4()); user_a,user_b=str(uuid4()),str(uuid4())
    repo.assign_batch_owner(batch_a,user_a); repo.assign_batch_owner(batch_b,user_b)
    cid_a=repo.create_conversation(batch_a,user_id=user_a)
    cid_b=repo.create_conversation(batch_b,user_id=user_b)
    repo.save_turn(cid_a,batch_a,'A question','A answer',user_id=user_a)
    repo.save_turn(cid_b,batch_b,'B question','B answer',user_id=user_b)
    assert repo.get_conversation(cid_a,user_a)['batch_id']==batch_a
    assert repo.get_conversation(cid_a,user_b) is None
    assert [item['conversation_id'] for item in repo.list_conversations(user_a)]==[cid_a]
    with pytest.raises(PermissionError,match='does not belong'):
        repo.create_conversation(batch_a,user_id=user_b)
    with pytest.raises(PermissionError,match='does not belong'):
        repo.save_turn(cid_a,batch_a,'Cross account','forbidden',user_id=user_b)


def test_chat_job_status_is_persistent_shared_and_idempotent(db, monkeypatch):
    request_id=str(uuid4()); batch_id=str(uuid4())
    created,was_created=repo.create_chat_job(request_id,'fingerprint-a',batch_id,'conversation-a')
    assert was_created and created['status']=='queued' and created['batch_id']==batch_id
    duplicate,was_created=repo.create_chat_job(request_id,'fingerprint-a',batch_id,'conversation-a')
    assert not was_created and duplicate['request_id']==request_id
    assert repo.count_active_chat_jobs()==1
    assert repo.update_chat_job(request_id,status='running',stage='Querying Snowflake…')
    result={'answer':'department counts','rows':[{'department':'Engineering','count':4}]}
    assert repo.update_chat_job(request_id,status='completed',stage='Preparing chart',result=result)
    # A fresh repository call reads the same backing database state.
    assert repo.get_chat_job(request_id)['result']==result
    assert repo.get_chat_job(request_id)['status']=='completed'
    assert repo.count_active_chat_jobs()==0
    with pytest.raises(ValueError,match='different analyst question'):
        repo.create_chat_job(request_id,'fingerprint-b',batch_id,'conversation-a')


def test_chat_job_failure_status_is_persisted(db):
    request_id=str(uuid4())
    repo.create_chat_job(request_id,'fingerprint',None,None)
    error={'code':'ANALYSIS_FAILED','message':'warehouse unavailable'}
    assert repo.update_chat_job(request_id,status='failed',stage='The request failed.',error=error)
    restored=repo.get_chat_job(request_id)
    assert restored['status']=='failed' and restored['error']==error


class MigrationDatabase:
    """Small DB-API fake that records DDL order and preserves seeded rows."""
    def __init__(self, tables=(), conversations=()):
        self.tables=set(tables)
        self.conversations=list(conversations)
        self.applied=[]
        self.rollbacks=0
        self.commits=0
        self.closed=False
    def cursor(self): return MigrationCursor(self)
    def commit(self): self.commits+=1
    def rollback(self): self.rollbacks+=1
    def close(self): self.closed=True


class MigrationCursor:
    def __init__(self, database): self.database=database; self.rows=[]
    def __enter__(self): return self
    def __exit__(self,*args): return False
    def execute(self, sql, params=()):
        normalized=' '.join(sql.split())
        self.database.applied.append(normalized)
        for table in ('ai_conversations','ai_messages','ai_dataset_column_mappings','ai_analyst_jobs',
                      'ai_users','ai_auth_sessions','ai_user_batches','ai_legacy_ownership_claim'):
            if f'CREATE TABLE IF NOT EXISTS public.{table}' in normalized:
                self.database.tables.add(f'public.{table}')
        if normalized.lower().startswith('select conversation_id,batch_id,title'):
            self.rows=list(self.database.conversations)
        elif normalized.lower().startswith('set search_path') or normalized.lower().startswith('select pg_advisory'):
            self.rows=[]
        elif normalized.upper().startswith('BEGIN') or normalized.upper().startswith('COMMIT'):
            self.rows=[]
        elif normalized.upper().startswith('CREATE') or normalized.upper().startswith('ALTER'):
            self.rows=[]
        else:
            raise AssertionError(f'Unexpected initialization/repository SQL: {sql}')
    def fetchall(self): return self.rows
    def fetchone(self): return self.rows.pop(0) if self.rows else None


def test_missing_ai_tables_are_initialized_idempotently_and_existing_records_survive(monkeypatch):
    existing_record=('preserved-conversation','preserved-batch','old title',
                     datetime.now(timezone.utc),datetime.now(timezone.utc))
    database=MigrationDatabase(tables={'public.ai_conversations'},conversations=[existing_record])
    monkeypatch.setattr(repo,'_connect',lambda:database)
    monkeypatch.setattr(repo,'_SCHEMA_INITIALIZED',False)

    repo.initialize_schema()

    assert database.tables == {
        'public.ai_conversations','public.ai_messages','public.ai_dataset_column_mappings','public.ai_analyst_jobs',
        'public.ai_users','public.ai_auth_sessions','public.ai_user_batches','public.ai_legacy_ownership_claim',
    }
    assert database.conversations == [existing_record]
    assert database.commits == 1 and database.rollbacks == 0
    assert any('CREATE TABLE IF NOT EXISTS public.ai_conversations' in sql for sql in database.applied)
    assert any('CREATE TABLE IF NOT EXISTS public.ai_messages' in sql for sql in database.applied)
    assert any('CREATE TABLE IF NOT EXISTS public.ai_dataset_column_mappings' in sql for sql in database.applied)

    # Simulate a fresh backend process executing the same migration again.
    monkeypatch.setattr(repo,'_SCHEMA_INITIALIZED',False)
    repo.initialize_schema()
    assert database.tables == {
        'public.ai_conversations','public.ai_messages','public.ai_dataset_column_mappings','public.ai_analyst_jobs',
        'public.ai_users','public.ai_auth_sessions','public.ai_user_batches','public.ai_legacy_ownership_claim',
    }
    assert database.conversations == [existing_record]
    assert database.commits == 2


def test_repository_initializes_schema_before_first_history_query(monkeypatch):
    database=MigrationDatabase()
    monkeypatch.setattr(repo,'_connect',lambda:database)
    monkeypatch.setattr(repo,'_SCHEMA_INITIALIZED',False)

    assert repo.list_conversations() == []

    migration_index=next(i for i,sql in enumerate(database.applied)
                         if 'CREATE TABLE IF NOT EXISTS public.ai_conversations' in sql)
    history_index=next(i for i,sql in enumerate(database.applied)
                       if sql.lower().startswith('select conversation_id,batch_id,title'))
    assert migration_index < history_index
    assert 'SET search_path TO public' in database.applied[history_index-1]


def test_schema_initialization_failure_rolls_back_and_can_be_retried(monkeypatch):
    class BrokenMigrationDatabase(MigrationDatabase):
        def cursor(self): return BrokenMigrationCursor(self)
    class BrokenMigrationCursor(MigrationCursor):
        def execute(self,sql,params=()):
            if 'CREATE TABLE IF NOT EXISTS public.ai_messages' in sql:
                raise OSError('migration failed')
            return super().execute(sql,params)

    database=BrokenMigrationDatabase()
    monkeypatch.setattr(repo,'_connect',lambda:database)
    monkeypatch.setattr(repo,'_SCHEMA_INITIALIZED',False)

    with pytest.raises(OSError,match='migration failed'):
        repo.initialize_schema()

    assert database.rollbacks == 1
    assert repo._SCHEMA_INITIALIZED is False
