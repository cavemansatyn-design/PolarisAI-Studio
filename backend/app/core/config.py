"""Application configuration management."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for Polaris AI Studio backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="POLARIS_",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Polaris AI Studio"
    app_version: str = "0.1.0"
    env: Literal["development", "staging", "production"] = "development"
    debug: bool = True
    api_prefix: str = "/api/v1"

    # Paths (relative to backend root)
    backend_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2])
    datasets_dir: Path = Field(default_factory=lambda: Path("datasets"))
    models_dir: Path = Field(default_factory=lambda: Path("models"))
    experiments_dir: Path = Field(default_factory=lambda: Path("experiments"))
    reports_dir: Path = Field(default_factory=lambda: Path("reports"))
    logs_dir: Path = Field(default_factory=lambda: Path("logs"))
    assets_dir: Path = Field(default_factory=lambda: Path("../assets"))

    # Database
    database_url: str = "sqlite:///./data/polaris.db"

    # CORS
    cors_origins: str = "http://localhost:3000"

    # Auth (scaffold — local-only, optional)
    secret_key: str = "polaris-dev-secret-change-in-production"
    access_token_expire_minutes: int = 60 * 24

    # ML defaults
    default_cv_folds: int = 5
    default_optuna_trials: int = 50
    max_upload_size_mb: int = 100
    random_state: int = 42

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def resolve_path(self, relative: Path) -> Path:
        """Resolve a path relative to backend root."""
        path = self.backend_root / relative
        path.mkdir(parents=True, exist_ok=True)
        return path

    def ensure_directories(self) -> None:
        """Create all required runtime directories."""
        for rel in (
            self.datasets_dir,
            self.models_dir,
            self.experiments_dir,
            self.reports_dir,
            self.logs_dir,
            Path("data"),
        ):
            self.resolve_path(rel)

    @property
    def resolved_database_url(self) -> str:
        """Return a SQLite URL with an absolute path (required on Windows)."""
        url = self.database_url
        if not url.startswith("sqlite"):
            return url

        if url.startswith("sqlite:////") or (len(url) > 10 and url[10] == ":"):
            return url

        db_file = url.removeprefix("sqlite:///").removeprefix("./")
        db_path = self.resolve_path(Path(db_file).parent) / Path(db_file).name
        return f"sqlite:///{db_path.as_posix()}"


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""
    settings = Settings()
    settings.ensure_directories()
    return settings
