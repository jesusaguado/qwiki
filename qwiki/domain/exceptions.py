class NoIndexConfiguredError(Exception):
    pass


class DBReadError(Exception):
    pass


class HealthCheckError(Exception):
    """Raised when a health check fails."""

    pass
