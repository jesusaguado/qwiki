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
@click.option("--raw", "-r", is_flag=True, help="Output raw filepath:line format for piping")
def query(query_text: str, top_k: int, verbose: bool, raw: bool):
    """Search the wiki index for matching documents.

    QUERY_TEXT: The search query (semantic search)

    Examples:

        qwiki query "airflow scheduler"

        qwiki query "how to deploy kubernetes" -k 5

        qwiki query "python best practices" --verbose

        qwiki query "search term" --raw | fzf
    """
    try:
        from llama_index.core import Settings
        from qwiki.config import build_ollama_embedding_model, build_node_parser
        from qwiki.pipelines.query_index import QueryIndexPipeline

        # Initialize LlamaIndex Settings
        Settings.embed_model = build_ollama_embedding_model()
        Settings.node_parser = build_node_parser()

        results = QueryIndexPipeline.run(query_text, top_k=top_k)

        if not results:
            if not raw:
                click.echo("No results found.")
            return

        # Raw output mode: simple filepath:line format for UNIX piping
        if raw:
            for result in results:
                click.echo(f"{result.filepath}:{result.line_position}")
            return

        # Default output mode: human-readable
        click.echo(f"\n🔍 Found {len(results)} matching documents:\n")

        for i, result in enumerate(results, 1):
            if verbose:
                click.echo(f"{i}. {result.filepath}")
                click.echo(f"   📊 Score: {result.score:.4f}")
                click.echo(f"   📍 Line: {result.line_position}")
                click.echo(f"   🆔 Node: {result.node_id}")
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
        from llama_index.core import Settings
        from qwiki.config import build_ollama_embedding_model, build_node_parser
        from qwiki.index.service import IndexService
        from qwiki.pipelines.create_index import CreateIndexPipeline

        # Initialize LlamaIndex Settings
        Settings.embed_model = build_ollama_embedding_model()
        Settings.node_parser = build_node_parser()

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

        # Progress callback for file loading
        def show_progress(current: int, total: int, filepath: str) -> None:
            if current == 0:
                click.echo(f"📂 Found {total} markdown file{'s' if total != 1 else ''} to process\n")
            else:
                # Show relative path for cleaner output
                from pathlib import Path
                rel_path = Path(filepath).name  # Just show filename
                click.echo(f"  [{current}/{total}] {rel_path}")

        def show_embedding_start() -> None:
            click.echo("\n⚡ Generating embeddings and building index...")

        def show_chunking_complete(total_nodes: int) -> None:
            click.echo(f"   Chunked documents into {total_nodes} nodes\n")

        # Track last displayed percentage to avoid redundant updates
        last_percentage = [0]  # Use list to allow mutation in nested function

        def show_embedding_progress(current: int, total: int) -> None:
            percentage = int((current / total) * 100)
            # Only update display when percentage changes (reduce terminal spam)
            if percentage != last_percentage[0]:
                last_percentage[0] = percentage
                click.echo(f"   Embedding: {percentage}% ({current}/{total} nodes)")

        click.echo("\n📚 Creating index from documents...\n")
        CreateIndexPipeline.run(
            progress_callback=show_progress,
            embedding_start_callback=show_embedding_start,
            chunking_callback=show_chunking_complete,
            embedding_progress_callback=show_embedding_progress,
        )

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
        from llama_index.core import Settings
        from qwiki.config import build_ollama_embedding_model, build_node_parser
        from qwiki.pipelines.refresh_index import RefreshIndexPipeline

        # Initialize LlamaIndex Settings
        Settings.embed_model = build_ollama_embedding_model()
        Settings.node_parser = build_node_parser()

        def show_chunking_complete(total_nodes: int) -> None:
            if total_nodes > 0:
                click.echo(f"   Chunked documents into {total_nodes} nodes\n")

        # Track last displayed percentage to avoid redundant updates
        last_percentage = [0]

        def show_embedding_progress(current: int, total: int) -> None:
            percentage = int((current / total) * 100)
            if percentage != last_percentage[0]:
                last_percentage[0] = percentage
                click.echo(f"   Embedding: {percentage}% ({current}/{total} nodes)")

        click.echo("🔄 Refreshing index...\n")
        result = RefreshIndexPipeline.run(
            chunking_callback=show_chunking_complete,
            embedding_progress_callback=show_embedding_progress,
        )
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
        from qwiki.config import load_config
        from qwiki.index.service import IndexService

        cfg = load_config()
        click.echo()

        if IndexService.exists():
            indexed_docs = IndexService.get_indexed_documents()

            click.echo("✅ Index Status: Active\n")
            click.echo(f"   📄 Documents indexed: {len(indexed_docs)}")
            click.echo(f"   📂 Storage location: {cfg.index_dir_path}")
            click.echo(f"   📁 Documents directory: {cfg.docs_dir_path}")
            click.echo(f"   🔍 Extension filter: {cfg.docs_extension}")
            click.echo(
                f"   🗄️  Database: {cfg.db_host}:{cfg.db_port}/{cfg.db_name}"
            )
            click.echo(f"   📊 Embeddings table: data_{cfg.embeddings_table}")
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


@main.group()
def config():
    """Manage qwiki configuration.

    Configure embedding models, database connections, and other settings.

    Examples:

        qwiki config show
        qwiki config get embedding-model
        qwiki config set embedding-model nomic-embed-text
    """
    pass


@config.command("show")
def config_show():
    """Show current configuration.

    Displays all configuration values in key:value format.
    Keys match those used by 'config get' and 'config set' commands.

    Examples:

        qwiki config show
    """
    try:
        from qwiki.config import load_config, is_dev_environment, CONFIG_FILE

        cfg = load_config()

        # Build key mapping (reusing same keys as config get/set)
        key_mapping = {
            "embedding-model": cfg.embedding_model,
            "embedding-dimension": cfg.embedding_dimension,
            "ollama-host": cfg.ollama_host,
            "ollama-port": cfg.ollama_port,
            "ollama-url": cfg.ollama_url,
            "db-host": cfg.db_host,
            "db-port": cfg.db_port,
            "db-name": cfg.db_name,
            "db-user": cfg.db_user,
            "docs-directory": cfg.docs_directory or "(not set)",
            "docs-extension": cfg.docs_extension,
            "index-dir": str(cfg.index_dir_path),
        }

        # Print in sorted order for consistency
        click.echo()
        for key in sorted(key_mapping.keys()):
            value = key_mapping[key]
            click.echo(f"{key}: {value}")

        # Configuration source (minimal)
        click.echo()
        is_dev = is_dev_environment()
        if is_dev:
            click.echo("(running in dev mode: .env.local enabled)")
        else:
            if CONFIG_FILE.exists():
                click.echo(f"(config file: {CONFIG_FILE})")
            else:
                click.echo("(using default configuration)")
        click.echo()

    except Exception as e:
        click.echo(f"\n❌ Error: {e}\n", err=True)
        if "--verbose" in sys.argv or "-v" in sys.argv:
            import traceback

            traceback.print_exc()
        sys.exit(1)


@config.command("list")
def config_list():
    """Show current configuration (deprecated, use 'show').

    Displays all configuration values in key:value format.
    This command is deprecated in favor of 'qwiki config show'.

    Examples:

        qwiki config list  (deprecated)
        qwiki config show  (preferred)
    """
    # Delegate to config_show for backward compatibility
    ctx = click.get_current_context()
    ctx.invoke(config_show)


@config.command("get")
@click.argument("key")
def config_get(key: str):
    """Get a configuration value.

    KEY: Configuration key (e.g., embedding-model, ollama-host)

    Examples:

        qwiki config get embedding-model
        qwiki config get ollama-host
    """
    try:
        from qwiki.config import load_config

        cfg = load_config()

        # Map kebab-case CLI keys to config attributes
        key_mapping = {
            "embedding-model": cfg.embedding_model,
            "embedding-dimension": cfg.embedding_dimension,
            "ollama-host": cfg.ollama_host,
            "ollama-port": cfg.ollama_port,
            "ollama-url": cfg.ollama_url,
            "db-host": cfg.db_host,
            "db-port": cfg.db_port,
            "db-name": cfg.db_name,
            "db-user": cfg.db_user,
            "docs-directory": cfg.docs_directory or "(not set)",
            "docs-extension": cfg.docs_extension,
            "index-dir": str(cfg.index_dir_path),
        }

        if key not in key_mapping:
            click.echo(f"\n❌ Unknown config key: {key}\n", err=True)
            click.echo("Available keys:", err=True)
            for k in sorted(key_mapping.keys()):
                click.echo(f"  - {k}", err=True)
            click.echo()
            sys.exit(1)

        click.echo(key_mapping[key])

    except Exception as e:
        click.echo(f"\n❌ Error: {e}\n", err=True)
        if "--verbose" in sys.argv or "-v" in sys.argv:
            import traceback

            traceback.print_exc()
        sys.exit(1)


@config.command("set")
@click.argument("key")
@click.argument("value")
def config_set(key: str, value: str):
    """Set a configuration value.

    KEY: Configuration key (e.g., embedding-model)
    VALUE: New value

    Examples:

        qwiki config set embedding-model nomic-embed-text
        qwiki config set ollama-host localhost
    """
    try:
        from qwiki.config import load_config, save_to_yaml_file, CONFIG_FILE

        # Load current config
        cfg = load_config()

        # Map kebab-case CLI keys to config dict keys
        key_mapping = {
            "embedding-model": "embedding_model",
            "ollama-host": "ollama_host",
            "ollama-port": "ollama_port",
            "db-host": "db_host",
            "db-port": "db_port",
            "db-name": "db_name",
            "db-user": "db_user",
            "db-password": "db_password",
            "docs-directory": "docs_directory",
            "docs-extension": "docs_extension",
            "index-dir": "index_dir",
        }

        if key not in key_mapping:
            click.echo(f"\n❌ Unknown config key: {key}\n", err=True)
            click.echo("Available keys:", err=True)
            for k in sorted(key_mapping.keys()):
                click.echo(f"  - {k}", err=True)
            click.echo()
            sys.exit(1)

        config_key = key_mapping[key]

        # Special handling for embedding model changes
        if key == "embedding-model":
            from qwiki.config import SUPPORTED_MODELS

            if value not in SUPPORTED_MODELS:
                click.echo(f"\n❌ Unsupported embedding model: {value}\n", err=True)
                click.echo("Supported models:", err=True)
                for model_name, info in SUPPORTED_MODELS.items():
                    click.echo(
                        f"  - {model_name} ({info.dimension} dims): {info.description}",
                        err=True,
                    )
                click.echo()
                sys.exit(1)

            old_model = cfg.embedding_model
            old_dim = cfg.embedding_dimension
            new_dim = SUPPORTED_MODELS[value].dimension

            if old_dim != new_dim:
                click.echo("\n⚠️  Warning: Changing embedding model", err=True)
                click.echo(
                    f"   Current: {old_model} ({old_dim} dimensions)", err=True
                )
                click.echo(f"   New:     {value} ({new_dim} dimensions)", err=True)
                click.echo()
                click.echo(
                    "   This requires rebuilding the database and reindexing all documents!",
                    err=True,
                )
                click.echo(
                    "   All existing embeddings will be incompatible.\n", err=True
                )

                if not click.confirm("Do you want to continue?"):
                    click.echo("\n❌ Cancelled.\n")
                    sys.exit(0)

                click.echo("\n⚠️  After changing the model, you must:")
                click.echo("   1. Run: qwiki reset --yes")
                click.echo("   2. Run: qwiki create")
                click.echo()

        # Build config dict from current config
        config_dict = {
            "embedding_model": cfg.embedding_model,
            "ollama_host": cfg.ollama_host,
            "ollama_port": cfg.ollama_port,
            "db_host": cfg.db_host,
            "db_port": cfg.db_port,
            "db_name": cfg.db_name,
            "db_user": cfg.db_user,
            "db_password": cfg.db_password,
            "docs_directory": cfg.docs_directory,
            "docs_extension": cfg.docs_extension,
            "index_dir": cfg.index_dir,
        }

        # Update the value
        config_dict[config_key] = value

        # Save to YAML file
        save_to_yaml_file(config_dict)

        click.echo(f"\n✅ Configuration updated: {key} = {value}")
        click.echo(f"   Saved to: {CONFIG_FILE}\n")

    except Exception as e:
        click.echo(f"\n❌ Error: {e}\n", err=True)
        if "--verbose" in sys.argv or "-v" in sys.argv:
            import traceback

            traceback.print_exc()
        sys.exit(1)


@config.command("models")
def config_models():
    """Show available embedding models.

    Displays all supported embedding models with their characteristics.

    Examples:

        qwiki config models
    """
    try:
        from qwiki.config import SUPPORTED_MODELS, load_config

        cfg = load_config()
        current_model = cfg.embedding_model

        click.echo("\n🔧 Available Embedding Models:\n")

        for model_name, info in SUPPORTED_MODELS.items():
            marker = "✓" if model_name == current_model else " "
            click.echo(f"  [{marker}] {model_name}")
            click.echo(f"      Dimensions:  {info.dimension}")
            click.echo(f"      Context:     {info.context_length} tokens")
            click.echo(f"      RAM Usage:   {info.ram_usage}")
            click.echo(f"      Performance: {info.performance}")
            click.echo(f"      {info.description}")
            click.echo()

        click.echo("💡 To change model: qwiki config set embedding-model <model-name>\n")

    except Exception as e:
        click.echo(f"\n❌ Error: {e}\n", err=True)
        if "--verbose" in sys.argv or "-v" in sys.argv:
            import traceback

            traceback.print_exc()
        sys.exit(1)


@config.command("reset")
@click.confirmation_option(
    prompt="⚠️  This will reset config to defaults. Continue?"
)
def config_reset():
    """Reset configuration to defaults.

    Deletes the config file and reverts to built-in defaults.

    Examples:

        qwiki config reset
    """
    try:
        from qwiki.config import CONFIG_FILE

        if CONFIG_FILE.exists():
            CONFIG_FILE.unlink()
            click.echo("\n✅ Configuration reset to defaults")
            click.echo(f"   Deleted: {CONFIG_FILE}\n")
        else:
            click.echo("\n⚠️  No config file found (already using defaults)\n")

    except Exception as e:
        click.echo(f"\n❌ Error: {e}\n", err=True)
        if "--verbose" in sys.argv or "-v" in sys.argv:
            import traceback

            traceback.print_exc()
        sys.exit(1)


@config.command("import-from-env")
def config_import_from_env():
    """Import configuration from .env.local file.

    Migrates settings from .env.local to config.yaml.

    Examples:

        qwiki config import-from-env
    """
    try:
        from qwiki.config import (
            ENV_FILE_OVERRIDE,
            load_from_env_file,
            save_to_yaml_file,
            CONFIG_FILE,
        )

        if not ENV_FILE_OVERRIDE.exists():
            click.echo(f"\n❌ .env.local file not found at {ENV_FILE_OVERRIDE}\n", err=True)
            sys.exit(1)

        # Load config from .env.local
        config_dict = load_from_env_file()

        if not config_dict:
            click.echo("\n⚠️  No configuration found in .env.local\n", err=True)
            sys.exit(1)

        # Save to YAML
        save_to_yaml_file(config_dict)

        click.echo("\n✅ Configuration imported from .env.local")
        click.echo(f"   Source: {ENV_FILE_OVERRIDE}")
        click.echo(f"   Target: {CONFIG_FILE}")
        click.echo(f"\n   Imported {len(config_dict)} settings\n")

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
        from qwiki.config import load_config
        from qwiki.health import (
            DatabaseHealthCheck,
            OllamaHealthCheck,
        )

        cfg = load_config()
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
            click.echo(f" ✅ ({cfg.embedding_model})")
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
