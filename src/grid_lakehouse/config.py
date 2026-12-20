from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

#AESO wholesale electricity pool price statutory bounds (CAD/MWh)
AESO_MIN_POOL_PRICE_CAD = 0.00
AESO_MAX_POOL_PRICE_CAD = 999.99
SPIKE_THRESHOLD_CAD_MWH = 200.00

# Realistic physical bounds for Alberta Internal Load (AIL) in MW
MIN_ALBERTA_LOAD_MW = 4_500.0
MAX_ALBERTA_LOAD_MW = 15_500.0

# Weather sanity limits across Alberta stations
MIN_TEMP_C = -55.0
MAX_TEMP_C = 45.0
MAX_WIND_SPEED_KMH = 180.0


@dataclass(frozen=True)
class WeatherStationSpec:
    station_id: str
    station_name: str
    latitude: float
    longitude: float
    elevation_m: int
    grid_role: str
    load_weight: float


ALBERTA_STATIONS: tuple[WeatherStationSpec, ...] = (
    WeatherStationSpec(
        station_id="YYC",
        station_name="Calgary Intl",
        latitude=51.0447,
        longitude=-114.0719,
        elevation_m=1045,
        grid_role="LOAD_CENTER",
        load_weight=0.48,
    ),
    WeatherStationSpec(
        station_id="YEG",
        station_name="Edmonton Centre",
        latitude=53.5461,
        longitude=-113.4938,
        elevation_m=671,
        grid_role="LOAD_CENTER",
        load_weight=0.44,
    ),
    WeatherStationSpec(
        station_id="YPC",
        station_name="Pincher Creek Wind Corridor",
        latitude=49.4860,
        longitude=-113.9482,
        elevation_m=1155,
        grid_role="RENEWABLE_CORRIDOR",
        load_weight=0.08,
    ),
)


@dataclass(frozen=True)
class LakehousePaths:
    root_dir: Path
    raw_dir: Path = field(init=False)
    lakehouse_dir: Path = field(init=False)
    duckdb_path: Path = field(init=False)
    bronze_dir: Path = field(init=False)
    silver_dir: Path = field(init=False)
    gold_dir: Path = field(init=False)
    models_dir: Path = field(init=False)
    reports_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_dir", self.root_dir / "data" / "raw")
        object.__setattr__(self, "lakehouse_dir", self.root_dir / "artifacts" / "lakehouse")
        object.__setattr__(self, "duckdb_path", self.lakehouse_dir / "alberta_grid.duckdb")
        object.__setattr__(self, "bronze_dir", self.lakehouse_dir / "bronze")
        object.__setattr__(self, "silver_dir", self.lakehouse_dir / "silver")
        object.__setattr__(self, "gold_dir", self.lakehouse_dir / "gold")
        object.__setattr__(self, "models_dir", self.root_dir / "artifacts" / "models")
        object.__setattr__(self, "reports_dir", self.root_dir / "artifacts" / "reports")

    def ensure_dirs(self) -> None:
        for d in (
            self.raw_dir,
            self.lakehouse_dir,
            self.bronze_dir,
            self.silver_dir,
            self.gold_dir,
            self.models_dir,
            self.reports_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


def default_paths(root: Path | None = None) -> LakehousePaths:
    base=root if root is not None else Path(__file__).resolve().parents[2]
    paths = LakehousePaths(base)
    paths.ensure_dirs()
    return paths
