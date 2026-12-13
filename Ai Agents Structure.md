ceo-ai-agent/
├── docker-compose.yml
├── .env.example
├── .gitignore
├── caddy/
│   └── Caddyfile
├── db/
│   ├── init/
│   │   ├── 01_extensions.sql
│   │   └── 02_audit_and_approvals.sql
│   └── reporting/                   # Run manually on the reporting DB, not the app DB
│       └── reporting_views_and_grants.sql
├── orchestrator/
│   ├── Dockerfile
│   ├── pyproject.toml
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── graph.py
│   │   ├── policies.py
│   │   ├── morning_brief.py
│   │   ├── db_repo.py
│   │   ├── llm.py
│   │   └── schemas.py
│   └── tests/                       # Run pytest from inside orchestrator/
│       ├── conftest.py
│       ├── test_graph_hitl.py
│       └── test_security_and_workflows.py
├── workers/
│   ├── analytics_forecast/
│   │   ├── Dockerfile
│   │   ├── pyproject.toml
│   │   ├── app/
│   │   │   ├── __init__.py
│   │   │   ├── server.py
│   │   │   ├── sql_validator.py
│   │   │   ├── analytics.py
│   │   │   └── forecast.py
│   │   └── tests/                   # Run pytest from inside workers/analytics_forecast/
│   │       ├── conftest.py
│   │       ├── test_sql_validator.py
│   │       └── test_forecast.py
│   └── comms_ops/
│       ├── Dockerfile
│       ├── pyproject.toml
│       ├── app/
│       │   ├── __init__.py
│       │   ├── server.py
│       │   ├── email_client.py
│       │   ├── calendar_client.py
│       │   └── google_auth.py
│       └── tests/                   # Run pytest from inside workers/comms_ops/
│           ├── conftest.py
│           └── test_comms_worker.py
├── frontend/
│   ├── Dockerfile
│   ├── .dockerignore
│   ├── nginx.conf
│   ├── package.json
│   ├── package-lock.json
│   ├── tsconfig.json
│   ├── vite.config.ts
│   ├── index.html
│   └── src/
│       ├── main.tsx
│       └── App.tsx
└── secrets/                         # Mounted read-only; ignored by .gitignore
    └── workspace_oauth.json
