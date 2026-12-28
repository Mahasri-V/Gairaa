from uuid import uuid4
import sqlite3
import time
from threading import Event, Lock
from fastapi import FastAPI
from fastapi.testclient import TestClient

from langgraph_ai import api
from langgraph_ai.api import ChatRequest, ChatResponse


class FakeAgent:
    def ask(self, batch_id, question, conversation_id=None, history=None):
        self.history=history or []
        return {"answer": "Evidence-backed answer", "conversation_id": conversation_id or "opaque-id",
                "batch_id": batch_id, "analysis_type": "missing_values",
                "supporting_data": {"missing_values": 2}, "error_code": None,
                "model_status": "not_configured"}
    def dataset_context(self, batch_id): return {"batch_id": batch_id, "status": "SUCCEEDED"}
    def suggested_questions(self, batch_id): return {"batch_id": batch_id, "suggested_questions": ["Summary?"]}
    def clear_conversation(self, conversation_id): return conversation_id == "opaque-id"

class FakeRepository:
    def __init__(self): self.items={}; self.chat_jobs={}
    def owns_batch(self,batch,user): return user=='test-user'
    def get_conversation(self,cid,user_id=None): return self.items.get(cid)
    def save_turn(self,cid,batch,q,a,result,user_id=None):
        item=self.items.setdefault(cid,{"conversation_id":cid,"batch_id":batch,"title":q[:100],"messages":[]})
        if item['batch_id']!=batch: raise ValueError('batch mismatch')
        item['messages'] += [{"role":"user","content":q,"status":"received"},{"role":"assistant","content":a,"status":result['status']}]
    def delete_conversation(self,cid,user_id=None): return self.items.pop(cid,None) is not None
    def clear_all_conversations(self,user_id=None): self.items.clear()
    def get_chat_job(self, request_id,user_id=None): return self.chat_jobs.get(str(request_id))
    def count_active_chat_jobs(self,user_id=None): return sum(job['status'] in {'queued','running'} for job in self.chat_jobs.values())
    def create_chat_job(self, request_id, fingerprint, batch_id, conversation_id=None,user_id=None):
        key=str(request_id)
        if key in self.chat_jobs:
            old=self.chat_jobs[key]
            if old['fingerprint']!=fingerprint: raise ValueError('request_id was already used for a different analyst question.')
            return old,False
        job={'request_id':key,'fingerprint':fingerprint,'batch_id':batch_id,'conversation_id':conversation_id,
             'status':'queued','stage':'Understanding your question…','result':None,'error':None}
        self.chat_jobs[key]=job
        return job,True
    def update_chat_job(self, request_id, *, status, stage, result=None, error=None,user_id=None):
        job=self.chat_jobs.get(str(request_id))
        if not job:return False
        job.update(status=status,stage=stage,result=result,error=error)
        return True


def test_chat_request_and_response_contract(monkeypatch):
    batch = uuid4()
    monkeypatch.setattr(api, "get_agent", lambda: FakeAgent())
    repo=FakeRepository(); monkeypatch.setattr(api,"get_repository",lambda:repo)
    request = ChatRequest(batch_id=batch, question="How many missing values?")
    response = api.chat(request)
    assert isinstance(response, ChatResponse)
    assert response.batch_id == str(batch)
    assert response.supporting_data == {"missing_values": 2}
    assert len(repo.items[response.conversation_id]['messages'])==2


def test_dataset_context_and_suggestions_are_batch_specific(monkeypatch):
    monkeypatch.setattr(api, "get_agent", lambda: FakeAgent())
    batch = uuid4()
    assert api.dataset_context(batch)["batch_id"] == str(batch)
    assert api.suggested_questions(batch)["batch_id"] == str(batch)


def test_clear_conversation_requires_a_known_id(monkeypatch):
    monkeypatch.setattr(api, "get_agent", lambda: FakeAgent())
    repo=FakeRepository(); repo.items['opaque-id']={"batch_id":"x"}; monkeypatch.setattr(api,"get_repository",lambda:repo)
    assert api.clear_conversation("opaque-id").status_code == 204

def test_database_failure_is_reported(monkeypatch):
    monkeypatch.setattr(api,"get_agent",lambda:FakeAgent())
    class Broken:
        def get_conversation(self,_): raise OSError('offline')
    monkeypatch.setattr(api,"get_repository",lambda:Broken())
    from fastapi import HTTPException
    try: api.chat(ChatRequest(batch_id=uuid4(),question='test'))
    except HTTPException as exc: assert exc.status_code==503
    else: assert False


def test_api_reports_save_failure_without_claiming_answer_was_persisted(monkeypatch):
    from fastapi import HTTPException
    monkeypatch.setattr(api, 'get_agent', lambda: FakeAgent())

    class SaveFailure(FakeRepository):
        def save_turn(self, *_args, **_kwargs):
            raise OSError('postgres write failed')

    monkeypatch.setattr(api, 'get_repository', lambda: SaveFailure())
    try:
        api.chat(ChatRequest(batch_id=uuid4(), question='Count employees'))
    except HTTPException as exc:
        assert exc.status_code == 503
        assert exc.detail['code'] == 'CHAT_PERSISTENCE_UNAVAILABLE'
        assert 'not saved' in exc.detail['message']
    else:
        assert False, 'an unsaved answer must not be reported as a successful chat response'


def test_api_separates_analysis_failure_from_postgres_failure(monkeypatch):
    from fastapi import HTTPException

    class FailingAgent(FakeAgent):
        def ask(self, *_args, **_kwargs):
            raise TimeoutError('analysis timed out')

    monkeypatch.setattr(api, 'get_agent', lambda: FailingAgent())
    monkeypatch.setattr(api, 'get_repository', lambda: FakeRepository())
    try:
        api.chat(ChatRequest(batch_id=uuid4(), question='Compare groups'))
    except HTTPException as exc:
        assert exc.status_code == 503
        assert exc.detail['code'] == 'ANALYST_PROCESSING_FAILED'
    else:
        assert False, 'analysis failure must reach the API caller'

def test_fresh_api_instance_restores_transcript_and_enforces_batch(monkeypatch,tmp_path):
    """Exercise the real chat handler across repository instances sharing a disk store."""
    path=tmp_path/'history.sqlite'
    class FileRepository:
        def __init__(self):
            self.db=sqlite3.connect(path)
            self.db.execute('CREATE TABLE IF NOT EXISTS conversations(id TEXT PRIMARY KEY,batch TEXT,title TEXT)')
            self.db.execute('CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY AUTOINCREMENT,cid TEXT,role TEXT,content TEXT,status TEXT)')
            self.db.commit()
        def get_conversation(self,cid):
            row=self.db.execute('SELECT id,batch,title FROM conversations WHERE id=?',(cid,)).fetchone()
            if not row:return None
            msgs=self.db.execute('SELECT role,content,status FROM messages WHERE cid=? ORDER BY id',(cid,)).fetchall()
            return {'conversation_id':row[0],'batch_id':row[1],'title':row[2],'messages':[{'role':m[0],'content':m[1],'status':m[2]} for m in msgs]}
        def save_turn(self,cid,batch,q,a,evidence):
            self.db.execute('INSERT OR IGNORE INTO conversations VALUES(?,?,?)',(cid,batch,q[:100]))
            old=self.db.execute('SELECT batch FROM conversations WHERE id=?',(cid,)).fetchone()[0]
            if old!=batch: raise ValueError('batch mismatch')
            self.db.executemany('INSERT INTO messages(cid,role,content,status) VALUES(?,?,?,?)',[(cid,'user',q,'received'),(cid,'assistant',a,evidence['status'])]);self.db.commit()
        def close(self):self.db.close()
    batch_a='batch_A'; batch_b='batch_B'; cid='persisted-conversation'
    repo1=FileRepository(); repo1.db.execute('INSERT INTO conversations VALUES(?,?,?)',(cid,batch_a,'original'))
    repo1.save_turn(cid,batch_a,'Question 1','Answer 1',{'status':'completed'})
    repo1.save_turn(cid,batch_a,'Question 2','Answer 2',{'status':'completed'}); repo1.close()
    captured={}
    class Agent:
        def ask(self,batch,question,conversation_id=None,history=None):
            captured.update(batch=batch,question=question,conversation_id=conversation_id,history=history)
            return {'answer':'Answer 3','conversation_id':cid,'batch_id':batch,'analysis_type':'summary','supporting_data':None,'error_code':None,'model_status':'planned'}
    monkeypatch.setattr(api,'get_repository',lambda:FileRepository())
    monkeypatch.setattr(api,'get_agent',lambda:Agent())
    reopened=FileRepository().get_conversation(cid)
    assert [m['content'] for m in reopened['messages']]==['Question 1','Answer 1','Question 2','Answer 2']
    response=api.chat(ChatRequest(batch_id=None,question='Follow up',conversation_id=cid))
    assert response.batch_id==batch_a and captured['batch']==batch_a
    assert [(m['role'],m['content']) for m in captured['history']]==[('user','Question 1'),('assistant','Answer 1'),('user','Question 2'),('assistant','Answer 2')]
    from fastapi import HTTPException
    try: api.chat(ChatRequest(batch_id=uuid4(),question='Wrong batch',conversation_id=cid))
    except HTTPException as exc: assert exc.status_code==409
    else: assert False
    class UnavailableBatchAgent(Agent):
        def ask(self,*args,**kwargs):
            return {'answer':'The original dataset is unavailable.','conversation_id':cid,'batch_id':batch_a,'analysis_type':'error','supporting_data':None,'error_code':'DATASET_NOT_FOUND','model_status':'not_used'}
    monkeypatch.setattr(api,'get_agent',lambda:UnavailableBatchAgent())
    unavailable=api.chat(ChatRequest(batch_id=None,question='Follow up',conversation_id=cid))
    assert unavailable.error_code=='DATASET_NOT_FOUND' and 'unavailable' in unavailable.answer.lower()


def _wait_for_job(request_id, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = api.get_chat_job(request_id)
        if job.status in {'completed', 'failed'}:
            return job
        time.sleep(0.01)
    raise AssertionError(f'analyst job {request_id} did not finish within {timeout} seconds')


def test_async_chat_job_polls_same_execution_without_duplicate_work(monkeypatch):
    started = Event()
    release = Event()
    calls = []
    call_lock = Lock()

    def execute(request, _job_progress=None):
        with call_lock:
            calls.append(request.question)
        if _job_progress:
            _job_progress('Querying Snowflake…')
        started.set()
        assert release.wait(2)
        return ChatResponse(answer='verified result', conversation_id='c1', batch_id=str(request.batch_id),
                            analysis_type='summary', supporting_data={'rows': [{'n': 1}]})

    monkeypatch.setattr(api, '_execute_chat', execute)
    repository=FakeRepository()
    monkeypatch.setattr(api, 'get_repository', lambda: repository)
    request = ChatRequest(batch_id=uuid4(), question='How many records?', request_id=uuid4())
    try:
        first = api.submit_chat_job(request)
        assert first.status in {'queued', 'running'}
        assert started.wait(1)
        second = api.submit_chat_job(request)
        assert second.request_id == first.request_id
        assert second.status == 'running'
        assert calls == ['How many records?']
    finally:
        release.set()
    completed = _wait_for_job(request.request_id)
    assert completed.status == 'completed'
    assert completed.result.answer == 'verified result'
    assert completed.result.supporting_data == {'rows': [{'n': 1}]}
    assert calls == ['How many records?']


def test_async_chat_job_rejects_reused_id_with_different_payload(monkeypatch):
    monkeypatch.setattr(api, '_execute_chat', lambda request, _job_progress=None: ChatResponse(
        answer='ok', conversation_id='c', batch_id=str(request.batch_id), analysis_type='summary'))
    repository=FakeRepository()
    monkeypatch.setattr(api, 'get_repository', lambda: repository)
    request_id = uuid4()
    first = ChatRequest(batch_id=uuid4(), question='First question', request_id=request_id)
    api.submit_chat_job(first)
    try:
        api.submit_chat_job(ChatRequest(batch_id=first.batch_id, question='Different question', request_id=request_id))
    except Exception as exc:
        assert getattr(exc, 'status_code', None) == 409
    else:
        assert False, 'reusing a request ID for a different question must be rejected'
    assert _wait_for_job(request_id).status == 'completed'


def test_async_chat_job_reports_worker_failure_to_poller(monkeypatch):
    from fastapi import HTTPException
    monkeypatch.setattr(api, '_execute_chat', lambda *_args, **_kwargs: (_ for _ in ()).throw(HTTPException(503, 'Snowflake unavailable')))
    repository=FakeRepository()
    monkeypatch.setattr(api, 'get_repository', lambda: repository)
    request = ChatRequest(batch_id=uuid4(), question='Count records', request_id=uuid4())
    api.submit_chat_job(request)
    failed = _wait_for_job(request.request_id)
    assert failed.status == 'failed'
    assert failed.error == 'Snowflake unavailable'


def test_registered_http_job_routes_submit_and_poll_with_shared_repository(monkeypatch):
    repository=FakeRepository()
    monkeypatch.setattr(api,'get_repository',lambda:repository)
    monkeypatch.setattr(api,'_execute_chat',lambda request,_job_progress=None,user_id=None: ChatResponse(
        answer='Department table',conversation_id='conversation-1',batch_id=str(request.batch_id),
        analysis_type='dynamic_analysis',supporting_data={'rows':[{'department':'Sales','employees':3}],
        'columns':['department','employees'],'chart_type':'bar'}))
    app=FastAPI()
    @app.middleware('http')
    async def test_authenticated_request(request, call_next):
        request.state.user={'user_id':'test-user','email':'test@example.org'}
        return await call_next(request)
    monkeypatch.setattr(api.persistence,'owns_batch',lambda batch,user: user=='test-user')
    app.include_router(api.router)
    client=TestClient(app)
    batch_id=str(uuid4()); request_id=str(uuid4())
    submitted=client.post('/api/ai/chat/jobs',json={
        'batch_id':batch_id,'question':'How many employees are working in each department?',
        'request_id':request_id,
    })
    assert submitted.status_code==202,submitted.text
    assert submitted.json()['request_id']==request_id
    final=_wait_for_job(request_id)
    assert final.status=='completed'
    polled=client.get(f'/api/ai/chat/jobs/{request_id}')
    assert polled.status_code==200,polled.text
    payload=polled.json()
    assert payload['result']['batch_id']==batch_id
    assert payload['result']['supporting_data']['rows']==[{'department':'Sales','employees':3}]
    assert payload['result']['supporting_data']['chart_type']=='bar'


def test_job_poll_not_found_is_only_for_unknown_job_id(monkeypatch):
    repository=FakeRepository()
    monkeypatch.setattr(api,'get_repository',lambda:repository)
    app=FastAPI()
    @app.middleware('http')
    async def test_authenticated_request(request, call_next):
        request.state.user={'user_id':'test-user','email':'test@example.org'}
        return await call_next(request)
    app.include_router(api.router);client=TestClient(app)
    response=client.get(f'/api/ai/chat/jobs/{uuid4()}')
    assert response.status_code==404
    assert response.json()['detail']=='Analyst request was not found or has expired.'
