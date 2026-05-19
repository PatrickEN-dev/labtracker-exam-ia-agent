# CLAUDE.md

Guia para o Claude trabalhar produtivamente neste repositório. Lê isto antes de editar — economiza idas e voltas.

---

## Visão geral

**LabTracker — Agente de Ranking de Provas Médicas.** Recebe uma planilha `.xlsx` de temas, cruza com 27 bancos de provas no Postgres, e devolve um Excel com ranking colorido por incidência, ordenado pelo currículo Manchester.

- **API:** FastAPI (`uvicorn src.main:app`)
- **CLI:** `python -m src.cli` (mesmos services da API)
- **DB:** Postgres + `pgvector` + FTS em português (Supabase Session Pooler em produção)
- **Embeddings:** `local` (sentence-transformers) ou `openai` (text-embedding-3-large com `dimensions` truncadas para 768)
- **LLM Judge opcional:** GPT (modelo configurável) revisa matches de baixa confiança

---

## Comandos essenciais

```powershell
# Setup
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env   # depois edite

# Migrations
python -m src.cli migrate

# Servidor de desenvolvimento (logs INFO/DEBUG via .env)
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload

# Testes (não precisa de Postgres — usa mocks)
.venv\Scripts\python.exe -m pytest tests/ -q
.venv\Scripts\python.exe -m pytest tests/test_services.py -q   # um arquivo
.venv\Scripts\python.exe -m pytest tests/ -k reconcile -q      # filtro

# CLI
python -m src.cli reconcile --input planilha.xlsx --output ranking.xlsx
python -m src.cli reconcile --input planilha.xlsx --use-llm
python -m src.cli ingest-stats --file AMRIGS.pdf --institution AMRIGS
python -m src.cli ingest-pdf   --file prova.pdf  --institution FAMERP --year 2024

# Endpoints chave (via curl no Windows)
curl http://localhost:8000/health
curl -F "file=@questoes.xlsx" http://localhost:8000/reconcile -o resultado.xlsx
curl -F "file=@questoes.xlsx" "http://localhost:8000/reconcile?use_llm=true" -o resultado.xlsx
curl -X POST http://localhost:8000/reembed   # depois de trocar EMBEDDINGS_PROVIDER
```

> **Não** use `python -m pytest` direto — use `.venv/Scripts/python.exe -m pytest` para garantir o venv.

---

## Arquitetura

Quatro camadas, dependência sempre apontando para baixo:

```
┌─────────────────────────────────────────────────────────────┐
│ Entrypoints                                                 │
│   src/main.py              → ASGI app (uvicorn)             │
│   src/cli.py               → CLI argparse                   │
└─────────────────────────────────────────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ API (FastAPI)                                               │
│   src/api/app_factory.py   → create_app() — wiring          │
│   src/api/dependencies.py  → Depends() providers + lru_cache│
│   src/api/middleware.py    → RequestLoggingMiddleware       │
│   src/api/exception_handlers.py                             │
│   src/api/upload.py        → save_upload helper             │
│   src/api/routers/         → health / ingest / reconcile /  │
│                              embeddings (um router por arq.)│
└─────────────────────────────────────────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ Services (regra de negócio)                                 │
│   EmbeddingService       — fill/regen embeddings, detecta   │
│                            mudança de modelo automaticamente│
│   IngestService          — PDF → parse → upsert → embed     │
│   ReconcileService       — Excel → pipeline → Excel         │
│   create_llm_judge()     — factory do LLMJudge              │
└─────────────────────────────────────────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ Domain / Pipeline                                           │
│   src/aggregator/                                           │
│     models.py       — ReconciledRow, MatchInfo, constantes  │
│     matchers.py     — exato → FTS → semântico               │
│     consolidate.py  — reconcile_row / reconcile_all /       │
│                       reverse_coverage (ThreadPoolExecutor) │
│     llm_refinement.py — apply_llm_judge                     │
│   src/normalize/normalizer.py — siglas/sinônimos médicos    │
│   src/retriever/hybrid_retriever.py — pgvector+FTS via SQL  │
└─────────────────────────────────────────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ Infra                                                       │
│   src/db/connection.py     — ConnectionManager (psycopg+lock)│
│   src/db/repositories/                                      │
│     questions.py     — upsert/embed/hybrid_search           │
│     theme_stats.py   — exato/FTS/semantic + caches sessão   │
│     ingest_log.py    — dedup + signature de modelo          │
│   src/db/client.py        — DBClient facade (composição)    │
│   src/embeddings/embedder.py — Local / OpenAI + cache       │
│   src/llm/judge.py        — prompt + parsing JSON           │
│   src/ingest/             — excel_reader / pdf_parser       │
│   src/exporters/excel_writer.py — Excel com cores/Manchester│
│   src/utils/manchester_order.py — semana do currículo       │
│   src/utils/logging.py    — logger único do projeto         │
│   src/config.py           — Settings @lru_cache             │
└─────────────────────────────────────────────────────────────┘
```

### Dois pipelines, escolhidos por `use_llm`

**`use_llm=false` (fast cascade)** — `src/aggregator/consolidate.reconcile_all`. Cada linha passa pela cascata `equivalência → exato → FTS → semântico`, pega o primeiro hit, faz retry se score < 0.70. Pode emitir `MATCH_NONE` quando nada bate. Rápido, mas exige revisão humana de linhas frias.

**`use_llm=true` (precision pipeline)** — `src/aggregator/precision.precision_reconcile_all`. Filosofia: **zero revisão manual**.
  - Cada linha gera 15–40 candidatos via 4 famílias de estratégias rodando em paralelo (exato, subtema-enum, FTS, semântico × N embeddings)
  - Cada candidato é pontuado em 8 sinais (semântico, FTS-calibrado, Jaccard, char-similarity, length, equivalência, especialidade médica, exact-source bonus + convergence)
  - Composite score combina todos com pesos calibrados; ranking estável
  - LLM verifica **todas** as linhas que não são exato-com-score-alto (não só as frias)
  - Quando LLM rejeita tudo: top-ranked vira `MATCH_FALLBACK` ("🔵 Aproximado") com notes explicando — **nunca** sai `MATCH_NONE` se o catálogo tem qualquer candidato
  - `consolidate.reconcile_all` delega automaticamente quando `llm_judge` é passado

### Pipeline `/reconcile` por linha (fast cascade)

1. **Lê** Excel (`ingest/excel_reader.py`) — aceita colunas `tema`/`subtema`/`equivalencia` em PT/EN.
2. **Normaliza** texto: remove acentos, expande siglas (`HAS → hipertensão arterial sistêmica`).
3. **Pré-aquece embeddings**: o `ReconcileService` reúne todas as queries únicas do batch e chama `embedder.embed_batch` UMA vez — depois o cache do embedder serve todos os matchers.
4. **Instala o catálogo em memória**: `db.theme_stats` é trocado pelo `ThemeStatsCatalog` durante o reconcile — todas as buscas viram lookup O(1) ou matmul NumPy, sem ida ao Postgres.
5. **Busca híbrida** (`retriever/hybrid_retriever.py`) — pgvector + FTS combinados via função SQL `hybrid_search` na tabela `questions` (continua no DB; é o único call que sobra).
6. **Resolve tema** (`matchers.resolve_tema`), cascata **equivalência → exato → FTS → semântico**:
   - Equivalência primeiro: se aponta para um tema real no banco, aceita como exato (1.0) — o usuário sabe seu domínio.
   - FTS calibra o score pelo `ts_rank_cd` real via logística (não mais `0.70 - i*0.10`).
   - Semântico usa variantes reais (tema normalizado, equivalência, tema raw) — sem o "word-prefix slicing" antigo que produzia queries com 1 palavra.
7. **Resolve subtema** (`matchers.find_stat_with_subtema`): mesma cascata. **Sem cross-level**: se input tem subtema, só aceita subtema-level no banco; vice-versa.
8. **Conta questões** por instituição: pré-computado no catálogo (zero DB calls).
9. **Retry** linhas com `score < MIN_ACCEPTABLE_SCORE` (0.70). Tenta primeiro **exato na equivalência** — upgrade grátis quando o usuário acertou o palpite.
10. **LLM Judge** (opcional, `use_llm=true`): linhas com `score < llm_judge_threshold` recebem busca independente + julgamento por LLM. Batches paralelos (até 4) com até 10 itens cada; 8 candidatos por item (não 15) para sinal mais focado.
11. **Cobertura reversa**: para cada tema do banco, verifica se a planilha cobre.
12. **Ordena** pelo currículo Manchester (`Manchesters.xlsx`) → escreve Excel colorido.

---

## Convenções importantes

### Não atravesse camadas
- Routers **não** importam de `src/db/`, `src/aggregator/`, `src/ingest/` diretamente — vão pelo service.
- Services **não** sabem que existe FastAPI/HTTP. Devolvem dataclasses (`IngestResult`, `ReconcileOutput`).
- Em testes use `app.dependency_overrides[get_reconcile_service] = lambda: stub`. **Não** faça `monkeypatch` em símbolos de `src.main`.

### Configuração
- Tudo passa por `get_settings()` (`@lru_cache` — uma instância por processo).
- Para variar settings num teste, use `monkeypatch.setattr("modulo.get_settings", lambda: fake)` ou `src.config.reload_settings()` após mexer em `os.environ`.
- Nunca leia `os.getenv(...)` diretamente nos handlers.

### Embeddings — modelo é um contrato
- `Settings.embedding_signature == "<provider>:<model>:<dim>"`. Persistido em `ingest_log` com hash sentinela `__embedding_model__`.
- Se mudou (ex: `local → openai`), o `EmbeddingService.ensure_theme_stats_embeddings()` detecta no startup do `/reconcile` ou `/ingest/*` e dispara re-embed completo automaticamente.
- O endpoint `POST /reembed` é o gatilho manual.

### Banco
- Conexão única por processo, autocommit. Reads concorrentes são serializados por `ConnectionManager._lock` (RLock).
- Reposiórios mantêm caches por sessão (`get_exact`, `find_best_fts`, `semantic_search`, `get_questions_by_institution`, etc.). `db.clear_cache()` zera.
- A função SQL `hybrid_search(vector, text, top_k, alpha, beta)` é a **única** porta para busca de questões. Não escreva SQL ad-hoc em service/aggregator.
- Para theme_stats use SEMPRE o `ThemeStatsCatalog` (instalado via `db.use_theme_stats(catalog)`). Ele tem as mesmas APIs do `ThemeStatsRepository` + aliases para os métodos do facade (`get_theme_stat`, `find_best_theme_stat`, etc.). Roda 10–50× mais rápido que ir ao DB porque embeddings ficam numa matriz NumPy em RAM.

### Hot path do `/reconcile`
- O catálogo é construído sob demanda em `EmbeddingService.get_catalog()`, cacheado e invalidado automaticamente após qualquer `ingest`/`reembed`.
- O `ReconcileService` faz:
  1. `ensure_theme_stats_embeddings()` — garante que todo row de theme_stats tem vetor com o modelo atual
  2. `get_catalog()` — constrói/recupera o catálogo
  3. `_prewarm_embeddings(rows)` — embed batch ÚNICO de todas as queries que vamos precisar
  4. `with db.use_theme_stats(catalog):` — instala o catálogo no facade pelo tempo da reconcile
  5. Roda `reconcile_all` + `reverse_coverage` — todas as buscas vão à memória

### Concorrência
- `reconcile_all` usa `ThreadPoolExecutor(max_workers=min(8, cpu+2))`. Embedder e DB são thread-safe via lock interno; cada worker compartilha as mesmas instâncias.
- Override via `RECONCILE_WORKERS` no `.env` (0 = default automático).

### Logging
- Use **sempre** `from src.utils.logging import logger`. Nada de `print()`.
- Nível controlado por `LOG_LEVEL` no `.env`. **Não** chame `logging.basicConfig` em outros módulos — o `configure_logging()` em `src/utils/logging.py` é a única configuração.

### Nomes de instituições
- Lista canônica em `src/aggregator/models.INSTITUTIONS` (27 nomes, ordem = colunas do Excel).
- Aliases em `INSTITUTION_ALIASES` mapeiam variantes do banco para a forma canônica. Adicione aqui antes de "consertar" um zero em coluna.

### Cores
- 5 níveis em `normalize/normalizer.COLOR_THRESHOLDS`. Use `classify_color(num_questions) → (nome, hex)` em vez de comparar inteiros à mão.

### Cross-level é proibido
- Input tema-only ⇄ DB tema-only. Input com subtema ⇄ DB com subtema. Quando essa regra parecer barrar um bom match, ajuste o **dado** ou a busca semântica — não relaxe a regra.

---

## O que NÃO fazer

- **Não** chamar `db._lock` ou `db.conn.execute()` em código novo fora de `src/db/`. Use o método do reposiório certo. O `_lock` ainda existe no facade só para manter o legado funcionando.
- **Não** duplicar lógica entre `cli.py` e `routers/`. Tudo que ambos precisam vive em `src/services/`.
- **Não** criar instâncias novas de `Settings()` ou `DBClient()` em código de runtime — use `get_settings()` / `get_db()`.
- **Não** comitar `.xlsx` gerados (`tables/ranking_output_*.xlsx`) — só os de teste em `tests/`.
- **Não** mexer no Excel exportado a partir de fora de `exporters/excel_writer.py`. Mudanças de coluna passam por `COLUMNS` + `COLUMN_HEADERS`.
- **Não** adicionar dependência sem refletir em `requirements.txt` **e** `pyproject.toml`.
- **Não** rodar `pip install` no Python global. Sempre dentro do `.venv`.

---

## Por que essas otimizações? (em ordem de impacto)

1. **`ThemeStatsCatalog` em memória** — antes: cada linha fazia ~10 round-trips DB para theme_stats (cached após primeira). Agora: zero. Para 100 linhas tipicamente economiza 8–15s só de I/O.
2. **Pré-batch de embeddings** — antes: cada linha embedava sua query (BaseEmbedder cache ajudava só queries idênticas). Agora: `ReconcileService` reúne todas as queries únicas e chama `embed_batch` uma vez. Em OpenAI isso reduz N chamadas HTTP a 1 chamada com até 100 inputs.
3. **Equivalência como sinal primário** — antes: tentada por último no FTS com score 0.50. Agora: primeira coisa testada, score 1.0 quando casa. Melhora drasticamente acurácia em linhas onde o usuário fornece o palpite certo.
4. **Score FTS calibrado** — antes: `0.70 - i * 0.10` (posição na lista). Agora: logística sobre `ts_rank_cd` real. Hits fortes do FTS pontuam 0.9+, fracos ficam no floor 0.55.
5. **Sem word-prefix slicing** — antes: `_semantic_resolve_tema` gerava queries tipo só "inicial" (último token), poluindo a busca. Agora: 3 variantes semânticas reais (norm_tema, equivalência, tema_raw).
6. **LLM Judge paralelo + focado** — antes: batches de 5 sequenciais, 15 candidatos cada. Agora: até 10 itens por batch × 4 batches em paralelo, 8 candidatos focados (boosted por `score_boost` no `_search_alternative_candidates`).
7. **Retry tenta equivalência exata primeiro** — antes: ia direto para semantic+FTS. Agora: `get_theme_stat` na equivalência é a primeira tentativa — upgrade grátis quando o usuário fornece a chave.

## Decisões de design (pega-ratos)

- **Por que o facade `DBClient`?** Para não quebrar callers antigos (`db.upsert_questions`, `db._lock`, etc.). Código novo deve falar com `db.questions`, `db.theme_stats`, `db.ingest_log`.
- **Por que `get_db()` sem `.connect()` ansioso?** Para que validação de request falhe sem tentar conectar ao Postgres. O `psycopg.connect()` real acontece na primeira `db.questions.upsert(...)`.
- **Por que `@lru_cache` em `get_db`/`get_embedder`?** Embedder local carrega ~80MB; reabrir conexão a cada request é caro. Para testes use `app.dependency_overrides` (FastAPI ignora o cache) ou `reset_singletons()`.
- **Por que `_clean_suggested_match` em `src/llm/judge.py`?** O prompt mostra ao LLM rótulos tipo `[MATCH ATUAL]` e `(N questoes)`; o LLM às vezes copia o rótulo inteiro. Antes de procurar no banco, removemos só prefixos/sufixos conhecidos — preservando parênteses que aparecem em nomes reais (`Choque (exceto choque séptico)`).
- **Por que `hybrid_alpha=0.7 / beta=0.3` default?** Calibrado em dados FAMERP — dá peso maior à similaridade vetorial mas mantém o FTS desempatando temas com vocabulário muito específico.
- **Por que `RetrieverTopK=10` e `SIMILARITY_THRESHOLD=0.50` no `.env` recomendado, mas `5`/`0.4` no README?** O README está desatualizado; os defaults atuais em `config.py` são mais conservadores. Se for revisar, atualize os dois.

---

## Estrutura completa

```
ia-labtracker-exam-agent/
├── src/
│   ├── main.py                      # ASGI entrypoint (só `app = create_app()`)
│   ├── cli.py                       # CLI argparse
│   ├── config.py                    # Settings + get_settings() @lru_cache
│   ├── api/
│   │   ├── app_factory.py           # create_app(): wiring de tudo
│   │   ├── dependencies.py          # get_db / get_embedder / get_*_service
│   │   ├── middleware.py            # RequestLoggingMiddleware
│   │   ├── exception_handlers.py    # 422 handler com log detalhado
│   │   ├── upload.py                # save_upload(file, suffix) compartilhado
│   │   └── routers/
│   │       ├── health.py
│   │       ├── ingest.py            # /ingest/pdf, /ingest/stats
│   │       ├── reconcile.py         # /reconcile
│   │       └── embeddings.py        # /reembed
│   ├── services/
│   │   ├── embedding_service.py     # ensure / reembed (auto-detecta troca)
│   │   ├── ingest_service.py        # PDF → upsert → embed (dedup por hash)
│   │   ├── reconcile_service.py     # workflow completo
│   │   └── llm_judge_factory.py     # create_llm_judge()
│   ├── aggregator/
│   │   ├── models.py                # ReconciledRow, MatchInfo, INSTITUTIONS
│   │   ├── matchers.py              # resolve_tema, find_stat_with_subtema
│   │   ├── consolidate.py           # reconcile_all, reverse_coverage
│   │   └── llm_refinement.py        # apply_llm_judge
│   ├── db/
│   │   ├── connection.py            # ConnectionManager (psycopg + RLock)
│   │   ├── client.py                # DBClient facade
│   │   └── repositories/
│   │       ├── questions.py
│   │       ├── theme_stats.py
│   │       └── ingest_log.py
│   ├── embeddings/embedder.py       # Local / OpenAI + cache por texto
│   ├── llm/judge.py                 # LLMJudge + prompt + parsing
│   ├── ingest/
│   │   ├── excel_reader.py
│   │   └── pdf_parser.py            # extract_questions, extract_theme_stats
│   ├── retriever/hybrid_retriever.py
│   ├── normalize/normalizer.py      # siglas/sinônimos + classify_color
│   ├── exporters/excel_writer.py    # Excel com cores + ordem Manchester
│   └── utils/
│       ├── logging.py               # logger único (`exam_reconciler`)
│       └── manchester_order.py      # lookup por (tema, subtema)
├── sql/                             # migrations em ordem alfabética
│   ├── 000_init_tables.sql
│   ├── 001_hybrid_search_function.sql
│   ├── 002_theme_stats_table.sql
│   ├── 004_theme_stats_embedding.sql
│   ├── 005_restore_cor_hex.sql
│   └── 006_theme_stats_all_view.sql
├── tests/
│   ├── test_main.py                 # endpoints com dependency_overrides
│   ├── test_services.py             # EmbeddingService/IngestService/Reconcile
│   ├── test_db_repositories.py      # repos com mock_conn
│   ├── test_aggregator.py           # reconcile_row, reconcile_all
│   ├── test_normalizer.py           # siglas, cores, especialidades
│   └── test_retriever.py
├── tables/                          # saídas geradas (gitignore)
├── Manchesters.xlsx                 # currículo (não tocar sem alinhar)
├── Dockerfile / docker-compose.yml
├── requirements.txt / pyproject.toml
└── .env.example
```

---

## Variáveis de ambiente

| Variável | Default | Observação |
|---|---|---|
| `DATABASE_URL` | `postgresql://...localhost.../exam_reconciler` | Em produção: Supabase Session Pooler |
| `EMBEDDINGS_PROVIDER` | `openai` | `local` baixa `all-MiniLM-L6-v2` (~80MB) |
| `EMBEDDING_MODEL` | `text-embedding-3-large` | Modelo do provider escolhido |
| `EMBEDDING_DIM` | `768` | OpenAI truncado via `dimensions`; local: 384 |
| `OPENAI_API_KEY` | _vazio_ | Obrigatório se `openai` ou `LLM_JUDGE_ENABLED` |
| `HYBRID_ALPHA` / `HYBRID_BETA` | `0.7` / `0.3` | Peso vetor / FTS na busca híbrida |
| `SIMILARITY_THRESHOLD` | `0.50` | Score mínimo para aceitar candidato |
| `RETRIEVER_TOP_K` | `10` | Candidatos da busca híbrida |
| `LLM_JUDGE_ENABLED` | `false` | Liga `use_llm=true` por default |
| `LLM_JUDGE_MODEL` | `gpt-5-mini-2025-08-07` | Modelos `o1`/`o3`/`gpt-5-mini` não aceitam `temperature` (tratado em `LLMJudge`) |
| `LLM_JUDGE_THRESHOLD` | `0.95` | Score abaixo disso vai ao LLM |
| `LLM_JUDGE_BASE_URL` | _vazio_ | Para proxies / providers OpenAI-compat |
| `LOG_LEVEL` | `INFO` | DEBUG mostra cada candidato e score |
| `API_HOST` / `API_PORT` | `0.0.0.0` / `8000` | |
| `MAX_UPLOAD_MB` | `20` | Limite por upload |
| `RECONCILE_WORKERS` | `0` | 0 = `min(8, cpu+2)` |

---

## Testes — padrões úteis

```python
# Endpoint com service substituído
from src.api.dependencies import get_reconcile_service

class _Stub:
    def reconcile_workbook(self, *a, **kw):
        return ReconcileOutput(output_path=path, rows=[], reverse_rows=[])

app.dependency_overrides[get_reconcile_service] = lambda: _Stub()
try:
    resp = client.post("/reconcile", files=files)
finally:
    app.dependency_overrides.pop(get_reconcile_service, None)
```

```python
# Repositório sem Postgres
from unittest.mock import MagicMock

mock_conn = MagicMock()
mock_conn.conn.execute.return_value.fetchone.return_value = {"tema": "T"}
mock_conn.lock.return_value.__enter__ = lambda s: s
mock_conn.lock.return_value.__exit__ = lambda *a: False
repo = ThemeStatsRepository(mock_conn)
```

Os 80 testes atuais não tocam DB nem rede — sempre rode `pytest -q` antes de commitar.

---

## Onde mexer para tarefas comuns

| Tarefa | Arquivo |
|---|---|
| Adicionar nova instituição | `aggregator/models.py` → `INSTITUTIONS` + `INSTITUTION_ALIASES` se o nome no banco diverge |
| Trocar regra de cor | `normalize/normalizer.py` → `COLOR_THRESHOLDS` |
| Adicionar sigla médica | `normalize/normalizer.py` → `MEDICAL_ABBREVIATIONS` |
| Ajustar pesos da busca | `.env` (`HYBRID_ALPHA`/`BETA`) — não mexa no SQL sem entender `hybrid_search` |
| Adicionar coluna ao Excel | `exporters/excel_writer.py` → `COLUMNS` + `COLUMN_HEADERS` + lógica de estilo se for colorida |
| Mudar prompt do LLM Judge | `llm/judge.py` → `SYSTEM_PROMPT` (tem exemplos por categoria, mantenha o formato JSON) |
| Trocar modelo LLM | `.env` (`LLM_JUDGE_MODEL`). Modelos sem `temperature` precisam ir em `LLMJudge._NO_TEMPERATURE_MODELS` |
| Novo endpoint HTTP | Criar `src/api/routers/X.py` → registrar em `app_factory.create_app()` |
| Novo comando CLI | Adicionar `cmd_*` + entrada em `COMMANDS` em `src/cli.py` |
| Nova migration | Próximo número em `sql/NNN_*.sql` (executadas em ordem alfabética por `ConnectionManager.run_migrations`) |

---

## Pegadinhas conhecidas

- **`/reembed` é caro.** Recalcula tudo. Rode só depois de trocar provider/modelo. O auto-detect já cobre o caso comum.
- **OpenAI fora de ordem.** `_embed_batch_uncached` em `OpenAIEmbedder` reordena por `d.index` — não remova esse `sorted`.
- **Manchester sem arquivo.** Se `Manchesters.xlsx` sumir, `manchester_order` devolve `(SEMANA_UNKNOWN, POS_UNKNOWN)` e as linhas vão pro fim, sem semana — não quebra, mas a saída fica ruim. Erro silencioso, atenção.
- **Subtema NaN.** `pandas` converte célula vazia em `float('nan')`. Sempre verifique `str(x).strip().lower() not in ("nan", "none", "")` antes de tratar como string.
- **`hybrid_search` pode falhar se a função SQL não existir.** Rode `python -m src.cli migrate`.
- **`SIRIO` vs `SÍRIO`.** Lista canônica usa `SIRIO` (sem acento). Se a coluna aparecer zerada, é provavelmente acento no banco — bota em `INSTITUTION_ALIASES`.
