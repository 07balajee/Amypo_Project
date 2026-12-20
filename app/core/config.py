"""Central settings object. Loads config.yaml, then applies env var overrides.

Env overrides use double-underscore nesting, e.g. GATEWAY__LOCAL_URL=http://localhost:8081
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlsplit

import yaml
from pydantic import BaseModel, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"


class Thresholds(BaseModel):
    local_min_ram_mb: int = 1500
    local_max_cpu_pct: int = 90
    local_max_queue: int = 4
    remote_min_bw_kbps: int = 64
    remote_max_queue: int = 2


class Weights(BaseModel):
    cost: float = 1.0
    latency: float = 0.15
    quality: float = 5.0


class QualityByComplexity(BaseModel):
    low: int
    medium: int
    high: int


class Quality(BaseModel):
    local: QualityByComplexity = QualityByComplexity(low=3, medium=2, high=1)
    remote: QualityByComplexity = QualityByComplexity(low=3, medium=3, high=3)


class Required(BaseModel):
    low: int = 1
    medium: int = 2
    high: int = 3


class Hysteresis(BaseModel):
    margin_pct: int = 10
    samples: int = 3


class Concurrency(BaseModel):
    local: int = 2
    remote: int = 1


class Timeouts(BaseModel):
    local_max_s: float = 25.0   # CLAUDE.md §7: min(25 s, 2 x max_tokens / local_tps) ...
    local_min_s: float = 10.0   # ... floored: covers prompt processing + a cold (paged-out) model
    remote_min_s: float = 12.0  # floor for short remote queries + cold start
    remote_s: float = 15.0      # ceiling for cloud_api, including the simulated network delay


class RateLimitConfig(BaseModel):
    enabled: bool = True
    requests: int = 120
    window_s: int = 60


class BreakerConfig(BaseModel):
    failures: int = 3           # failures within window_s that open the remote breaker
    window_s: float = 30.0
    cooldown_s: float = 20.0    # open -> half_open


class ComplexityConfig(BaseModel):
    model_path: str = "data/models/complexity.joblib"  # relative to the repo root; built in Docker
    hint_weight: float = 0.6   # p_final = w * onehot(hint) + (1 - w) * p_model (CLAUDE.md §7)


class RouterConfig(BaseModel):
    thresholds: Thresholds = Thresholds()
    weights: Weights = Weights()
    quality: Quality = Quality()
    required: Required = Required()
    hysteresis: Hysteresis = Hysteresis()
    scarcity_k: float = 2.0
    concurrency: Concurrency = Concurrency()
    timeouts: Timeouts = Timeouts()
    quota_unit: str = "requests"   # requests | tokens
    quota_reserve_pct: float = 20.0  # below this share of the daily quota, cloud_api serves high only
    breaker: BreakerConfig = BreakerConfig()
    complexity: ComplexityConfig = ComplexityConfig()
    rate_limit: RateLimitConfig = RateLimitConfig()


class CacheConfig(BaseModel):
    semantic_threshold: float = 0.92
    ttl_hours: int = 24
    max_entries: int = 5000
    index_version: str = "0"   # bumped on reindex (M4); part of every cache key


class RetrievalConfig(BaseModel):
    bm25_k: int = 20
    vec_k: int = 20
    rrf_k: int = 60
    context_k: int = 4
    context_max_tokens: int = 1400
    rerank: bool = False


class ChunkingConfig(BaseModel):
    size_tokens: int = 350
    overlap_tokens: int = 60


class GroundingConfig(BaseModel):
    support_cosine: float = 0.55
    overlap_min: float = 0.6
    abstain_below: float = 0.35


class GenerationConfig(BaseModel):
    max_tokens: int = 256
    router_timeout_s: float = 40.0   # above the router's own 25 s local ceiling + re-plan


class QAConfig(BaseModel):
    retrieval: RetrievalConfig = RetrievalConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    grounding: GroundingConfig = GroundingConfig()
    generation: GenerationConfig = GenerationConfig()
    index_dir: str = "~/.amypo/chroma"   # Chroma persistence; compose mounts a volume here
    # background: serve BM25-only until vectors are ready (never block startup on the embedder);
    # blocking: build before serving (tests, eval).
    index_on_startup: Literal["background", "blocking"] = "background"


class PlacementWeights(BaseModel):
    skills: float = 40
    cgpa: float = 25
    coding: float = 20
    projects: float = 15


class PlacementConfig(BaseModel):
    weights: PlacementWeights = PlacementWeights()


class SimulatorConfig(BaseModel):
    mode: Literal["live", "scenario", "manual"] = "scenario"   # startup mode
    scenario_file: str = "data/synthetic/scenarios/steady.csv"  # its folder = allowed scenarios
    loop: bool = True                 # replay the trace forever (demo); eval pins t_sec instead
    sample_interval_s: float = 1.0
    live_bandwidth_kbps: float = 1000.0  # no live bandwidth probe on an offline box


class GatewayConfig(BaseModel):
    local_url: str = "http://inference:8081"
    local_model: str = ""
    remote_url: str = "http://remote-tier:8082"
    remote_model: str = ""
    remote_api_key: str = ""
    embed_url: str = "http://embedding:8083"
    rerank_url: str = "http://reranker:8084"
    pricing_file: str = "data/synthetic/pricing.yaml"
    use_mock: bool = True
    timeout_s: float = 25.0           # default per-call ceiling; the executor passes tighter ones
    tps_alpha: float = 0.2            # EWMA weight of the newest tokens/s sample (CLAUDE.md §7)
    temperature: float = 0.0          # llama.cpp defaults to 0.8; grounded answers + caching want 0
    # Tokens/s assumed before the first real request; set from docs/footprint.md measurements.
    tps_prior: dict[str, float] = {"local": 30.0, "remote": 15.0}
    embed_query_instruction: str = (
        "Given a question from a student or staff member, retrieve passages from college records "
        "and documents that answer the question"
    )


class DataConfig(BaseModel):
    adapter: str = "synthetic"  # synthetic | amypo (see app/ingest/adapters/)
    synthetic_dir: str = "data/synthetic"


class MySQLConfig(BaseModel):
    # Optional connection string, e.g. mysql://user:pass@host:3306/amypo (DB__MYSQL__URL or
    # `ingest --db-url`). When set it overrides host/port/user/password, and a path overrides
    # amypo_database. Never commit a real one to config.yaml.
    url: str = ""
    host: str = "localhost"
    port: int = 3306
    user: str = "amypo"
    password: str = ""  # set via DB__MYSQL__PASSWORD, never committed in config.yaml
    ops_database: str = "amypo_ops"
    amypo_database: str = "amypo"
    connect_timeout_s: int = 5

    @model_validator(mode="after")
    def _apply_url(self) -> MySQLConfig:
        if not self.url:
            return self
        parts = urlsplit(self.url)
        if parts.scheme not in ("mysql", "mysql+pymysql"):
            raise ValueError(f"db.mysql.url must start with mysql://, got {parts.scheme!r}://")
        self.host = parts.hostname or self.host
        self.port = parts.port or self.port
        if parts.username is not None:
            self.user = unquote(parts.username)
        if parts.password is not None:
            self.password = unquote(parts.password)
        if parts.path.strip("/"):
            self.amypo_database = parts.path.strip("/")
        return self


class SQLiteConfig(BaseModel):
    # Used by the test suite (no server needed). Relative paths resolve against `dir`; `~` expands.
    dir: str = "~/.amypo/db"
    ops_db_path: str = "ops.db"
    amypo_db_path: str = "amypo.db"


class DBConfig(BaseModel):
    backend: Literal["mysql", "sqlite"] = "mysql"
    mysql: MySQLConfig = MySQLConfig()
    sqlite: SQLiteConfig = SQLiteConfig()


class ServicesConfig(BaseModel):
    router_url: str = "http://router:8000"
    qa_url: str = "http://qa:8001"


class ConversationConfig(BaseModel):
    max_recent_turns: int = 6
    max_history_tokens: int = 1200
    max_summary_chars: int = 600


class AuthConfig(BaseModel):
    secret: str = "amypo-offline-rbac-dev-secret"
    token_ttl_s: int = 43200
    enforce_admin_rbac: bool = False
    student_passcode: str = "student123"
    staff_passcode: str = "staff123"


def _yaml_config_source(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_nested_delimiter="__", extra="ignore")

    router: RouterConfig = RouterConfig()
    cache: CacheConfig = CacheConfig()
    qa: QAConfig = QAConfig()
    placement: PlacementConfig = PlacementConfig()
    simulator: SimulatorConfig = SimulatorConfig()
    gateway: GatewayConfig = GatewayConfig()
    data: DataConfig = DataConfig()
    db: DBConfig = DBConfig()
    services: ServicesConfig = ServicesConfig()
    conversation: ConversationConfig = ConversationConfig()
    auth: AuthConfig = AuthConfig()
    strict_contract: bool = False
    version: str = "1.0.0"

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Precedence: init args > env vars > config.yaml > field defaults.
        return (init_settings, env_settings, _YamlSource(settings_cls), file_secret_settings)


class _YamlSource(PydanticBaseSettingsSource):
    def get_field_value(self, field, field_name):  # pragma: no cover - unused, we override __call__
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        return _yaml_config_source(DEFAULT_CONFIG_PATH)


_settings: Settings | None = None


def get_settings(reload: bool = False) -> Settings:
    global _settings
    if _settings is None or reload:
        _settings = Settings()
    return _settings
