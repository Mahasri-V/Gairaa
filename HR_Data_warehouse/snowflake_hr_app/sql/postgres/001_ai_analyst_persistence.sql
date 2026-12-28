BEGIN;

-- Serialize concurrent FastAPI workers and manual migration runs.
SELECT pg_advisory_xact_lock(7142031901);

CREATE TABLE IF NOT EXISTS public.ai_conversations (
    conversation_id UUID PRIMARY KEY,
    batch_id UUID NOT NULL,
    title TEXT NOT NULL DEFAULT 'New conversation',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ai_conversations_updated_idx
    ON public.ai_conversations(updated_at DESC);

CREATE TABLE IF NOT EXISTS public.ai_messages (
    message_id BIGSERIAL PRIMARY KEY,
    conversation_id UUID NOT NULL
        REFERENCES public.ai_conversations(conversation_id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    evidence JSONB,
    status TEXT NOT NULL DEFAULT 'completed',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Earlier installed versions may have ai_messages without status.
ALTER TABLE public.ai_messages
    ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'completed';

CREATE INDEX IF NOT EXISTS ai_messages_order_idx
    ON public.ai_messages(conversation_id, message_id);

CREATE TABLE IF NOT EXISTS public.ai_dataset_column_mappings (
    batch_id UUID NOT NULL,
    column_name TEXT NOT NULL,
    semantic_name TEXT NOT NULL,
    aliases JSONB NOT NULL DEFAULT '[]'::jsonb,
    profile JSONB NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (batch_id, column_name, semantic_name)
);

-- Chat job status is shared by FastAPI workers, so POST and polling requests
-- do not depend on landing in the same Python process.
CREATE TABLE IF NOT EXISTS public.ai_analyst_jobs (
    request_id UUID PRIMARY KEY,
    fingerprint TEXT NOT NULL,
    batch_id UUID,
    conversation_id TEXT,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'completed', 'failed')),
    stage TEXT NOT NULL,
    result JSONB,
    error JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ai_analyst_jobs_updated_idx
    ON public.ai_analyst_jobs(updated_at);

COMMIT;
