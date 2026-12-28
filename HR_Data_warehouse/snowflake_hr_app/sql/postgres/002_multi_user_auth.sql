BEGIN;
SELECT pg_advisory_xact_lock(7142031901);

CREATE TABLE IF NOT EXISTS public.ai_users (
    user_id UUID PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS public.ai_auth_sessions (
    session_hash TEXT PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES public.ai_users(user_id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS ai_auth_sessions_user_idx ON public.ai_auth_sessions(user_id);
CREATE INDEX IF NOT EXISTS ai_auth_sessions_expiry_idx ON public.ai_auth_sessions(expires_at);

CREATE TABLE IF NOT EXISTS public.ai_user_batches (
    batch_id UUID PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES public.ai_users(user_id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ai_user_batches_user_idx ON public.ai_user_batches(user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS public.ai_legacy_ownership_claim (
    singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (singleton),
    user_id UUID NOT NULL REFERENCES public.ai_users(user_id),
    claimed_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER TABLE public.ai_conversations
    ADD COLUMN IF NOT EXISTS user_id UUID REFERENCES public.ai_users(user_id) ON DELETE CASCADE;
CREATE INDEX IF NOT EXISTS ai_conversations_user_updated_idx
    ON public.ai_conversations(user_id, updated_at DESC);

ALTER TABLE public.ai_analyst_jobs
    ADD COLUMN IF NOT EXISTS user_id UUID REFERENCES public.ai_users(user_id) ON DELETE CASCADE;
CREATE INDEX IF NOT EXISTS ai_analyst_jobs_user_updated_idx
    ON public.ai_analyst_jobs(user_id, updated_at DESC);

ALTER TABLE public.ai_dataset_column_mappings
    ADD COLUMN IF NOT EXISTS user_id UUID REFERENCES public.ai_users(user_id) ON DELETE CASCADE;
CREATE INDEX IF NOT EXISTS ai_dataset_mappings_user_batch_idx
    ON public.ai_dataset_column_mappings(user_id, batch_id);

COMMIT;
