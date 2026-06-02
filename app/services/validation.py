"""SQL syntax validation with SQLGlot (MySQL dialect to match Beaver)."""

from app.logging_config import get_logger

logger = get_logger(__name__)


def validate_sql(sql: str, dialect: str = "mysql") -> tuple[bool, str | None]:
    """
    Parse SQL with SQLGlot. Returns (is_valid, error_message).

    We use MySQL because Beaver gold SQL is in MySQL dialect.
    """
    import sqlglot
    from sqlglot import parse_one
    from sqlglot.errors import ParseError

    cleaned = sql.strip()
    if not cleaned:
        return False, "Empty SQL string"

    try:
        parse_one(cleaned, read=dialect)
        logger.info("sql_validation_passed", extra={"dialect": dialect})
        return True, None
    except ParseError as e:
        msg = str(e)
        logger.warning("sql_validation_failed", extra={"error": msg})
        return False, msg
    except Exception as e:
        msg = f"Unexpected validation error: {e}"
        logger.error("sql_validation_error", extra={"error": msg})
        return False, msg
