import logging
import sys

import click

from qwiki.domain.exceptions import HealthCheckError

# Configure logging
logging.basicConfig(level=logging.WARNING, format="%(message)s")


@click.group()
@click.version_option(version="0.1.0", prog_name="qwiki")
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging")
def main(verbose: bool):
    """qwiki - Personal wiki indexing and semantic search.

    Index your markdown documentation and search it semantically using
    local embeddings (Ollama) and vector search (Postgres).

    Examples:

        # Create initial index
        qwiki create

        # Search for documents
        qwiki query "airflow scheduler"

        # Update index with changes
        qwiki refresh

        # Show index status
        qwiki status

        # Reset everything
        qwiki reset
    """
    if verbose:
        logging.getLogger().setLevel(logging.INFO)


@main.command()
@click.argument("query_text")
@click.option("--top-k", "-k", default=3, type=int, help="Number of results to return")
@click.option("--verbose", "-v", is_flag=True, help="Show detailed results")
def query(query_text: str, top_k: int, verbose: bool):
    """Search the wiki index for matching documents.

    QUERY_TEXT: The search query (semantic search)

    Examples:

        qwiki query "airflow scheduler"

        qwiki query "how to deploy kubernetes" -k 5

        qwiki query "python best practices" --verbose
    """
    try:
        from qwiki.pipelines.query_index import QueryIndexPipeline

        results = QueryIndexPipeline.run(query_text, top_k=top_k)

        if not results:
            click.echo("No results found.")
            return

        click.echo(f"\n🔍 Found {len(results)} matching documents:\n")

        for i, result in enumerate(results, 1):
            if verbose:
                click.echo(f"{i}. {result.filepath}")
                click.echo(f"   📊 Score: {result.score:.4f}")
                click.echo()
            else:
                click.echo(f"  {i}. {result.filename} (score: {result.score:.3f})")

        click.echo()

    except HealthCheckError as e:
        click.echo("\n❌ Health Check Failed:\n", err=True)
        click.echo(f"{e}\n", err=True)
        click.echo("💡 Run 'qwiki health' to diagnose issues.\n", err=True)
        sys.exit(1)
    except FileNotFoundError as e:
        click.echo("\n❌ Error: Index not found", err=True)
        click.echo(f"   {e}\n", err=True)
        click.echo("💡 Run 'qwiki create' to build the index first.\n", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"\n❌ Error: {e}\n", err=True)
        if "--verbose" in sys.argv or "-v" in sys.argv:
            import traceback

            traceback.print_exc()
        sys.exit(1)


@main.command()
@click.option("--force", "-f", is_flag=True, help="Skip confirmation if index exists")
def create(force: bool):
    """Create a new index from scratch.

    Loads all documents from the configured directory and creates
    embeddings for semantic search.

    This will fail if an index already exists unless --force is used.

    Examples:

        qwiki create

        qwiki create --force
    """
    try:
        from qwiki.index.service import IndexService
        from qwiki.pipelines.create_index import CreateIndexPipeline

        # Check if index exists
        if IndexService.exists() and not force:
            click.echo("\n⚠️  Index already exists!", err=True)
            click.echo(
                "   Use 'qwiki reset' to delete it first, or 'qwiki create --force' to recreate.\n",
                err=True,
            )
            sys.exit(1)

        if force and IndexService.exists():
            click.echo("⚠️  Recreating existing index...\n")
            from qwiki.storage.reset import reset_all_storage

            reset_all_storage()

        click.echo("📚 Creating index from documents...")
        CreateIndexPipeline.run()
        click.echo("\n✅ Index created successfully!\n")
        click.echo('💡 Try: qwiki query "your search term"\n')

    except HealthCheckError as e:
        click.echo("\n❌ Health Check Failed:\n", err=True)
        click.echo(f"{e}\n", err=True)
        click.echo("💡 Run 'qwiki health' to diagnose issues.\n", err=True)
        sys.exit(1)
    except ValueError as e:
        click.echo(f"\n❌ Error: {e}\n", err=True)
        click.echo(
            "💡 Use 'qwiki reset' to delete the existing index first.\n", err=True
        )
        sys.exit(1)
    except Exception as e:
        click.echo(f"\n❌ Error: {e}\n", err=True)
        if "--verbose" in sys.argv or "-v" in sys.argv:
            import traceback

            traceback.print_exc()
        sys.exit(1)


@main.command()
def refresh():
    """Incrementally update the index with changed documents.

    Only reindexes documents that have been:
    - Added (new files)
    - Modified (hash changed)
    - Deleted (removed from filesystem)

    Unchanged documents are skipped for efficiency.

    Examples:

        qwiki refresh
    """
    try:
        from qwiki.pipelines.refresh_index import RefreshIndexPipeline

        click.echo("🔄 Refreshing index...")
        result = RefreshIndexPipeline.run()
        click.echo("\n✅ Index refreshed successfully!\n")
        click.echo(f"\t New documents:         {result.new}")
        click.echo(f"\t Re-indexed documents:  {result.refreshed}")
        click.echo(f"\t Deleted documents:     {result.deleted}")
        click.echo(f"\t Skipped documents:     {result.skipped}")

    except HealthCheckError as e:
        click.echo("\n❌ Health Check Failed:\n", err=True)
        click.echo(f"{e}\n", err=True)
        click.echo("💡 Run 'qwiki health' to diagnose issues.\n", err=True)
        sys.exit(1)
    except FileNotFoundError as e:
        click.echo("\n❌ Error: Index not found", err=True)
        click.echo(f"   {e}\n", err=True)
        click.echo("💡 Run 'qwiki create' to build the index first.\n", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"\n❌ Error: {e}\n", err=True)
        if "--verbose" in sys.argv or "-v" in sys.argv:
            import traceback

            traceback.print_exc()
        sys.exit(1)


@main.command()
@click.confirmation_option(
    prompt="⚠️  This will delete all index data (Postgres + local files). Continue?"
)
def reset():
    """Delete all index data (Postgres + local files).

    This is destructive and cannot be undone. You will be prompted
    to confirm unless using --yes.

    Examples:

        qwiki reset

        qwiki reset --yes
    """
    try:
        from qwiki.storage.reset import reset_all_storage

        click.echo("\n🗑️  Resetting all storage...")
        reset_all_storage()
        click.echo("\n✅ All storage reset successfully!\n")
        click.echo("💡 Run 'qwiki create' to rebuild the index.\n")

    except Exception as e:
        click.echo(f"\n❌ Error: {e}\n", err=True)
        if "--verbose" in sys.argv or "-v" in sys.argv:
            import traceback

            traceback.print_exc()
        sys.exit(1)


@main.command()
def status():
    """Show index status and statistics.

    Displays:
    - Whether index exists
    - Number of indexed documents
    - Storage location

    Examples:

        qwiki status
    """
    try:
        from qwiki.config import config
        from qwiki.index.service import IndexService

        click.echo()

        if IndexService.exists():
            indexed_docs = IndexService.get_indexed_documents()

            click.echo("✅ Index Status: Active\n")
            click.echo(f"   📄 Documents indexed: {len(indexed_docs)}")
            click.echo(f"   📂 Storage location: {config.INDEX_DIR}")
            click.echo(f"   📁 Documents directory: {config.DOCS_DIR_PATH}")
            click.echo(f"   🔍 Extension filter: {config.DOCS_EXTENSION}")
            click.echo(
                f"   🗄️  Database: {config.DB_HOST}:{config.DB_PORT}/{config.DB_NAME}"
            )
            click.echo(f"   📊 Embeddings table: data_{config.EMBEDDINGS_TABLE}")
            click.echo()
            click.echo('💡 Try: qwiki query "your search term"')
        else:
            click.echo("❌ Index Status: Not Found\n")
            click.echo("   No index has been created yet.")
            click.echo()
            click.echo("💡 Run 'qwiki create' to build the index.")

        click.echo()

    except Exception as e:
        click.echo(f"\n❌ Error: {e}\n", err=True)
        if "--verbose" in sys.argv or "-v" in sys.argv:
            import traceback

            traceback.print_exc()
        sys.exit(1)


@main.command()
def config():
    """Show current configuration.

    Displays all environment variables and their values.

    Examples:

        qwiki config
    """
    try:
        from qwiki.config import config as cfg

        click.echo("\n📋 Configuration:\n")
        click.echo(f"   DOCUMENTATION_DIRECTORY: {cfg.DOCS_DIR_PATH}")
        click.echo(f"   DOCUMENTATION_EXTENSION: {cfg.DOCS_EXTENSION}")
        click.echo(f"   INDEX_DIR: {cfg.INDEX_DIR}")
        click.echo()
        click.echo(f"   OLLAMA_HOST: {cfg.OLLAMA_HOST}")
        click.echo(f"   OLLAMA_PORT: {cfg.OLLAMA_PORT}")
        click.echo(f"   EMBEDDING_MODEL: {cfg.EMBEDDING_MODEL}")
        click.echo()
        click.echo(f"   POSTGRES_HOST: {cfg.DB_HOST}")
        click.echo(f"   POSTGRES_PORT: {cfg.DB_PORT}")
        click.echo(f"   POSTGRES_DB: {cfg.DB_NAME}")
        click.echo(f"   POSTGRES_USER: {cfg.DB_USER}")
        click.echo(f"   EMBEDDINGS_TABLE: {cfg.EMBEDDINGS_TABLE}")
        click.echo(f"   EMBEDDINGS_DIM: {cfg.EMBEDDINGS_DIM}")
        click.echo()

    except Exception as e:
        click.echo(f"\n❌ Error: {e}\n", err=True)
        if "--verbose" in sys.argv or "-v" in sys.argv:
            import traceback

            traceback.print_exc()
        sys.exit(1)


@main.command()
def health():
    """Check health of all dependencies.

    Verifies:
    - Database connection
    - Embeddings table status
    - Ollama service availability
    - Embedding model availability

    Examples:

        qwiki health
    """
    try:
        from qwiki.config import config
        from qwiki.health import (
            DatabaseHealthCheck,
            OllamaHealthCheck,
        )

        click.echo("\n🏥 Running health checks...\n")

        all_passed = True

        # Check 1: Database Connection
        try:
            click.echo("🔍 Database connection...", nl=False)
            DatabaseHealthCheck.check_connection()
            click.echo(" ✅")
        except HealthCheckError as e:
            click.echo(" ❌\n")
            click.echo(f"{e}\n", err=True)
            all_passed = False

        # Check 2: Database Table
        try:
            click.echo("🔍 Embeddings table...", nl=False)
            table_exists = DatabaseHealthCheck.check_table_exists()
            if table_exists:
                has_data, count = DatabaseHealthCheck.check_table_has_data()
                click.echo(f" ✅ ({count} embeddings)")
            else:
                click.echo(" ⚠️  (table not created yet)")
        except HealthCheckError as e:
            click.echo(" ❌\n")
            click.echo(f"{e}\n", err=True)
            all_passed = False

        # Check 3: Ollama Service
        try:
            click.echo("🔍 Ollama service...", nl=False)
            OllamaHealthCheck.check_service()
            click.echo(" ✅")
        except HealthCheckError as e:
            click.echo(" ❌\n")
            click.echo(f"{e}\n", err=True)
            all_passed = False

        # Check 4: Ollama Model
        try:
            click.echo("🔍 Embedding model...", nl=False)
            OllamaHealthCheck.check_model()
            click.echo(f" ✅ ({config.EMBEDDING_MODEL})")
        except HealthCheckError as e:
            click.echo(" ❌\n")
            click.echo(f"{e}\n", err=True)
            all_passed = False

        # Summary
        click.echo()
        if all_passed:
            click.echo("✅ All health checks passed!\n")
        else:
            click.echo("❌ Some health checks failed. See errors above.\n", err=True)
            sys.exit(1)

    except Exception as e:
        click.echo(f"\n❌ Health check error: {e}\n", err=True)
        if "--verbose" in sys.argv or "-v" in sys.argv:
            import traceback

            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
