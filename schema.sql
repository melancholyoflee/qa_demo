create extension if not exists vector with schema extensions;

create table if not exists public.qa_items (
  no integer primary key,
  question text not null,
  answer text not null,
  embedding vector(384) not null,
  created_at timestamptz not null default now()
);

create index if not exists qa_items_embedding_hnsw
on public.qa_items
using hnsw (embedding vector_cosine_ops);

create or replace function public.match_qa(
  query_embedding vector(384),
  match_count int default 3,
  match_threshold float default 0.0
)
returns table (
  no integer,
  question text,
  answer text,
  similarity float
)
language sql
stable
as $$
  select
    qa_items.no,
    qa_items.question,
    qa_items.answer,
    1 - (qa_items.embedding <=> query_embedding) as similarity
  from public.qa_items
  where 1 - (qa_items.embedding <=> query_embedding) >= match_threshold
  order by qa_items.embedding <=> query_embedding
  limit match_count;
$$;

grant usage on schema public to anon, authenticated;
grant select on public.qa_items to anon, authenticated;
grant execute on function public.match_qa(vector, int, float) to anon, authenticated;
