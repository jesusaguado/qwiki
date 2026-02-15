"""Health checks for database and Ollama dependencies."""

import logging

import requests
from sqlalchemy import create_engine, inspect, text

from qwiki.config import load_config
from qwiki.domain.exceptions import HealthCheckError

logger = logging.getLogger(__name__)


class DatabaseHealthCheck:
    """Health checks for Postgres database."""

    @staticmethod
    def check_connection() -> None:
        """Check if Postgres is accessible.

        Raises:
            HealthCheckError: If database connection fails.
        """
        try:
            cfg = load_config()
            db_url = f"postgresql://{cfg.db_user}:{cfg.db_password}@{cfg.db_host}:{cfg.db_port}/{cfg.db_name}"
            engine = create_engine(db_url, pool_pre_ping=True)

            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))

            logger.debug("✓ Database connection successful")

        except Exception as e:
            cfg = load_config()
            raise HealthCheckError(
                f"Cannot connect to Postgres database.\n"
                f"  Host: {cfg.db_host}:{cfg.db_port}\n"
                f"  Database: {cfg.db_name}\n"
                f"  User: {cfg.db_user}\n\n"
                f"Error: {e}\n\n"
                f"Troubleshooting:\n"
                f"  1. Check if Postgres is running:\n"
                f"     sudo systemctl status postgresql\n"
                f"  2. Start Postgres if needed:\n"
                f"     sudo systemctl start postgresql\n"
                f"  3. Verify connection details in .env.local\n"
                f"  4. Check if user has access:\n"
                f"     psql -U {cfg.db_user} -h {cfg.db_host} -d {cfg.db_name}"
            )

    @staticmethod
    def check_table_exists() -> bool:
        """Check if embeddings table exists.

        Returns:
            True if table exists, False otherwise.

        Raises:
            HealthCheckError: If database connection fails.
        """
        try:
            cfg = load_config()
            db_url = f"postgresql://{cfg.db_user}:{cfg.db_password}@{cfg.db_host}:{cfg.db_port}/{cfg.db_name}"
            engine = create_engine(db_url)

            inspector = inspect(engine)
            table_name = f"data_{cfg.embeddings_table}"
            exists = table_name in inspector.get_table_names()

            if exists:
                logger.debug(f"✓ Table {table_name} exists")
            else:
                logger.debug(f"✗ Table {table_name} does not exist")

            return exists

        except Exception as e:
            raise HealthCheckError(f"Database check failed: {e}")

    @staticmethod
    def check_table_has_data() -> tuple[bool, int]:
        """Check if embeddings table has data.

        Returns:
            Tuple of (has_data, row_count)

        Raises:
            HealthCheckError: If database connection fails or table doesn't exist.
        """
        try:
            cfg = load_config()
            db_url = f"postgresql://{cfg.db_user}:{cfg.db_password}@{cfg.db_host}:{cfg.db_port}/{cfg.db_name}"
            engine = create_engine(db_url)

            table_name = f"data_{cfg.embeddings_table}"

            # Check table exists first
            inspector = inspect(engine)
            if table_name not in inspector.get_table_names():
                return False, 0

            # Count rows
            with engine.connect() as conn:
                result = conn.execute(text(f"SELECT COUNT(*) FROM {table_name}"))
                count = result.scalar()

            logger.debug(f"✓ Table {table_name} has {count} rows")
            return count > 0, count

        except Exception as e:
            raise HealthCheckError(f"Database check failed: {e}")


class OllamaHealthCheck:
    """Health checks for Ollama service and models."""

    @staticmethod
    def check_service() -> None:
        """Check if Ollama service is running.

        Raises:
            HealthCheckError: If Ollama is not accessible.
        """
        cfg = load_config()
        try:
            ollama_url = f"http://{cfg.ollama_host}:{cfg.ollama_port}"
            response = requests.get(f"{ollama_url}/api/tags", timeout=5)

            if response.status_code != 200:
                raise HealthCheckError(
                    f"Ollama returned status code {response.status_code}"
                )

            logger.debug("✓ Ollama service is running")

        except requests.exceptions.ConnectionError:
            raise HealthCheckError(
                f"Cannot connect to Ollama service.\n"
                f"  URL: http://{cfg.ollama_host}:{cfg.ollama_port}\n\n"
                f"Troubleshooting:\n"
                f"  1. Check if Ollama is running:\n"
                f"     systemctl --user status ollama\n"
                f"  2. Start Ollama if needed:\n"
                f"     systemctl --user start ollama\n"
                f"  3. Or run Ollama manually:\n"
                f"     ollama serve\n"
                f"  4. Verify it's accessible:\n"
                f"     curl http://{cfg.ollama_host}:{cfg.ollama_port}/api/tags"
            )
        except requests.exceptions.Timeout:
            raise HealthCheckError(
                f"Ollama service timeout.\n"
                f"  URL: http://{cfg.ollama_host}:{cfg.ollama_port}\n\n"
                f"The service might be starting up or overloaded."
            )
        except Exception as e:
            raise HealthCheckError(f"Ollama service check failed: {e}")

    @staticmethod
    def check_model() -> None:
        """Check if required embedding model is available.

        Raises:
            HealthCheckError: If model is not available.
        """
        cfg = load_config()
        try:
            ollama_url = f"http://{cfg.ollama_host}:{cfg.ollama_port}"
            response = requests.get(f"{ollama_url}/api/tags", timeout=5)
            response.raise_for_status()

            data = response.json()
            available_models = [model["name"] for model in data.get("models", [])]

            # Check if our model is in the list
            model_found = any(
                cfg.embedding_model in model for model in available_models
            )

            if not model_found:
                raise HealthCheckError(
                    f"Required embedding model not found.\n"
                    f"  Required: {cfg.embedding_model}\n"
                    f"  Available: {', '.join(available_models) if available_models else 'none'}\n\n"
                    f"To install the model:\n"
                    f"  ollama pull {cfg.embedding_model}\n\n"
                    f"Or update EMBEDDING_MODEL in .env.local to use an available model."
                )

            logger.debug(f"✓ Model {cfg.embedding_model} is available")

        except HealthCheckError:
            raise
        except Exception as e:
            raise HealthCheckError(f"Model check failed: {e}")


class HealthChecker:
    """Main health checker that runs all checks."""

    @staticmethod
    def check_all(
        require_table: bool = False, require_data: bool = False
    ) -> dict[str, bool]:
        """Run all health checks.

        Args:
            require_table: If True, raise error if table doesn't exist
            require_data: If True, raise error if table has no data

        Returns:
            Dict with check results

        Raises:
            HealthCheckError: If any required check fails
        """
        results = {}

        # Check database connection
        DatabaseHealthCheck.check_connection()
        results["db_connection"] = True

        # Check table exists
        table_exists = DatabaseHealthCheck.check_table_exists()
        results["db_table_exists"] = table_exists

        if require_table and not table_exists:
            cfg = load_config()
            raise HealthCheckError(
                f"Embeddings table does not exist.\n"
                f"  Expected table: data_{cfg.embeddings_table}\n\n"
                f"Run 'qwiki create' to create the index first."
            )

        # Check table has data
        if table_exists:
            has_data, count = DatabaseHealthCheck.check_table_has_data()
            results["db_has_data"] = has_data
            results["db_row_count"] = count

            if require_data and not has_data:
                raise HealthCheckError(
                    "Index is empty (0 documents).\n\n"
                    "Run 'qwiki create' to index your documents."
                )
        else:
            results["db_has_data"] = False
            results["db_row_count"] = 0

        # Check Ollama service
        OllamaHealthCheck.check_service()
        results["ollama_service"] = True

        # Check Ollama model
        OllamaHealthCheck.check_model()
        results["ollama_model"] = True

        return results

    @staticmethod
    def check_for_create() -> None:
        """Health checks required before creating index.

        Raises:
            HealthCheckError: If checks fail
        """
        logger.info("Running health checks...")
        HealthChecker.check_all(require_table=False, require_data=False)
        logger.info("✓ All health checks passed")

    @staticmethod
    def check_for_query() -> None:
        """Health checks required before querying.

        Raises:
            HealthCheckError: If checks fail
        """
        logger.info("Running health checks...")
        HealthChecker.check_all(require_table=True, require_data=True)
        logger.info("✓ All health checks passed")

    @staticmethod
    def check_for_refresh() -> None:
        """Health checks required before refreshing.

        Raises:
            HealthCheckError: If checks fail
        """
        logger.info("Running health checks...")
        HealthChecker.check_all(require_table=True, require_data=False)
        logger.info("✓ All health checks passed")
