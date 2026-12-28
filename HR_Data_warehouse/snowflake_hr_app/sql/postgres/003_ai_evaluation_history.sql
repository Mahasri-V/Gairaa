BEGIN;
SELECT pg_advisory_xact_lock(7142031901);

CREATE TABLE IF NOT EXISTS public.ai_test_sessions (
    session_id UUID PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES public.ai_users(user_id) ON DELETE CASCADE,
    batch_id UUID NOT NULL,
    started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ,
    total_questions INTEGER NOT NULL DEFAULT 0 CHECK (total_questions >= 0),
    passed_questions INTEGER NOT NULL DEFAULT 0 CHECK (passed_questions >= 0),
    partial_questions INTEGER NOT NULL DEFAULT 0 CHECK (partial_questions >= 0),
    failed_questions INTEGER NOT NULL DEFAULT 0 CHECK (failed_questions >= 0),
    total_score NUMERIC(10,2) NOT NULL DEFAULT 0,
    max_score NUMERIC(10,2) NOT NULL DEFAULT 0,
    accuracy_percentage NUMERIC(6,2),
    average_response_time_ms INTEGER,
    session_status TEXT NOT NULL DEFAULT 'PENDING'
        CHECK (session_status IN ('PENDING','RUNNING','SUCCESS','PARTIAL','FAILED','ERROR')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ai_test_sessions_user_started_idx
    ON public.ai_test_sessions(user_id, started_at DESC);
CREATE INDEX IF NOT EXISTS ai_test_sessions_batch_idx
    ON public.ai_test_sessions(user_id, batch_id, started_at DESC);

CREATE TABLE IF NOT EXISTS public.ai_test_results (
    test_id UUID PRIMARY KEY,
    session_id UUID NOT NULL REFERENCES public.ai_test_sessions(session_id) ON DELETE CASCADE,
    test_category TEXT NOT NULL,
    question TEXT NOT NULL,
    expected_answer JSONB,
    expected_source TEXT NOT NULL DEFAULT 'not_provided'
        CHECK (expected_source IN ('source_verified','synthetic','manual','not_provided')),
    actual_answer JSONB,
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    response_time_ms INTEGER,
    execution_status TEXT NOT NULL DEFAULT 'PENDING'
        CHECK (execution_status IN ('PENDING','RUNNING','SUCCESS','FAILED','ERROR')),
    accuracy_status TEXT NOT NULL DEFAULT 'NOT_EVALUATED'
        CHECK (accuracy_status IN ('PASS','PARTIAL','FAIL','NOT_EVALUATED')),
    score NUMERIC(5,2) NOT NULL DEFAULT 0,
    max_score NUMERIC(5,2) NOT NULL DEFAULT 10,
    evaluation_reason TEXT,
    error_message TEXT,
    trace_id UUID,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ai_test_results_session_idx
    ON public.ai_test_results(session_id, created_at, test_id);

COMMIT;
