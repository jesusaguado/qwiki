#!/bin/bash
#
# qwiki database bootstrap
#
# Starts the PostgreSQL+pgvector container defined in docker-compose.yml
# and enables the vector extension.
#
# Usage: ./setup-db.sh [--teardown]
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for arg in "$@"; do
    case "$arg" in
        --teardown)
            echo "Stopping container and removing volume..."
            cd "$SCRIPT_DIR" && docker compose down -v
            echo "Done."
            exit 0 ;;
        --help|-h)
            echo "Usage: $0 [--teardown]"
            exit 0 ;;
        *) echo "Unknown flag: $arg"; exit 1 ;;
    esac
done

if ! docker compose version &>/dev/null 2>&1; then
    echo "ERROR: 'docker compose' not found. Install Docker + Compose plugin first."
    echo "  https://docs.docker.com/get-docker/"
    exit 1
fi

echo "Starting PostgreSQL+pgvector..."
cd "$SCRIPT_DIR" && docker compose up -d

echo "Waiting for PostgreSQL..."
MAX_WAIT=30
WAITED=0
until docker exec vectordb pg_isready -U postgres -q 2>/dev/null; do
    if [[ $WAITED -ge $MAX_WAIT ]]; then
        echo "ERROR: PostgreSQL not ready after ${MAX_WAIT}s. Check: docker logs vectordb"
        exit 1
    fi
    sleep 1
    WAITED=$((WAITED + 1))
done

docker exec -i vectordb psql -U postgres -d postgres <<SQL
CREATE EXTENSION IF NOT EXISTS vector;
SQL

echo ""
echo "Database ready."
echo "  postgresql://postgres:password@localhost:5439/postgres"
echo ""
echo "Configure qwiki:"
echo "  qwiki config set db_host localhost"
echo "  qwiki config set db_port 5439"
echo "  qwiki config set db_name postgres"
echo "  qwiki config set db_user postgres"
echo "  qwiki config set db_password password"
echo ""
echo "To teardown: ./setup-db.sh --teardown"
