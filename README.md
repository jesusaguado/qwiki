# qwiki: document base indexing tool for semantic query

`qwiki` is a terminal-based tool for querying a document base for semantic
matches.

The CLI is self-documenting, run `qwiki` for exploring it.

It requires you having a `pg_vector`-enabled Postgres database and a local
Ollama instance.

Current `setup.sh` works only for Arch Linux.

## Features

- **Semantic Search**: Find documents by meaning, not just keywords
- **Line-Level Precision**: Jump to the exact location in files where matches occur
- **UNIX-Friendly**: Raw output mode for piping to fzf, vim, and other tools
- **Incremental Updates**: Only reindex changed files with `qwiki refresh`

### UNIX Piping Workflow

Use `--raw` flag for machine-readable output compatible with standard UNIX tools:
