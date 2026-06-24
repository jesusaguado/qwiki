# qwiki: document base indexing tool for semantic query

`qwiki` is a terminal-based tool for querying a document base for semantic
matches.

The CLI is self-documenting, run `qwiki` for exploring it.

## Dependencies

- **Python 3.8+** and **pipx** — to install qwiki
- **Ollama** — local embedding model server: https://ollama.com/download
- **Docker + Compose plugin** — to run the database via `setup-db.sh`
- A **pgvector-enabled PostgreSQL** instance (provided by `setup-db.sh`)

## Installation

```bash
# 1. Install qwiki
./setup.sh

# 2. Start the database
./setup-db.sh

# 3. Point qwiki at the database (only port differs from qwiki defaults)
qwiki config set db_port 5439
```

### Database

`setup-db.sh` starts a `pgvector/pgvector` container via Docker Compose and
enables the `vector` extension. The database runs on **port 5439** (non-default
to avoid collisions with any local PostgreSQL instance).

Default credentials (defined in `docker-compose.yml`):

| Setting  | Value      |
|----------|------------|
| host     | localhost  |
| port     | 5439       |
| database | postgres   |
| user     | postgres   |
| password | password   |

To customise, edit the `environment` block in `docker-compose.yml` before
running `setup-db.sh`. The port can be changed by editing the host side of the
`ports` mapping (`5439:5432` → `<your-port>:5432`).

To stop and remove the container and its data volume:

```bash
./setup-db.sh --teardown
```

## Features

- **Semantic Search**: Find documents by meaning, not just keywords
- **Line-Level Precision**: Jump to the exact location in files where matches occur. Run with `qwiki query <query> --verbose`.
- **UNIX-Friendly**: Raw output mode for piping to fzf, vim, and other tools. Run with `qwiki query <query> --raw`.
- **Incremental Updates**: Only reindex changed files with `qwiki refresh`
