from __future__ import annotations

import json
import hashlib
import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from dkenergy_forecast.models.chronos_artifact_identity import (
    validate_chronos_release_identity,
)
from dkenergy_forecast.features.weather_features import (
    EXCLUDED_WEATHER_PARAMETERS,
    WEATHER_CUTOFF_COLUMNS,
    WEATHER_SELECTION_POLICY,
    add_weather_derived_features,
    add_weather_ensemble_features,
    canonical_weather_feature_name,
    join_weather_features,
    weather_value_columns,
)
from dkenergy_forecast.layout import runtime_layout
from dkenergy_forecast.types import (
    PRICE_AVAILABILITY_COLUMN,
    TARGET_CONTRACT_COLUMNS,
    add_copenhagen_calendar,
    add_price_availability,
    add_target_contract,
    ensure_price_availability,
    filter_price_history_available_before,
    normalize_utc_column,
    require_columns,
    to_utc_timestamp,
)


DEFAULT_RUNTIME_LAYOUT = runtime_layout()
DEFAULT_CHRONOS_LORA_ARTIFACT_PATH = DEFAULT_RUNTIME_LAYOUT.chronos_model_artifact
DEFAULT_WEATHER_FEATURES_LONG_PATH = DEFAULT_RUNTIME_LAYOUT.weather_features_long
CHRONOS_LORA_ARTIFACT_SCHEMA_VERSION = 3
WEATHER_HORIZON_COVERAGE_UNIT = "required_weather_covariate_cells"
WEATHER_MISSING_VALUE_POLICY = "no_temporal_fill_then_zero"
DEFAULT_INFORMATION_CUTOFF_LOCAL_TIME = "10:00"
CONTEXT_WEATHER_FILL_POLICY = WEATHER_MISSING_VALUE_POLICY
FUTURE_WEATHER_FILL_POLICY = WEATHER_MISSING_VALUE_POLICY
WEATHER_COVARIATE_MODES = (
    "all",
    "raw",
    "ensemble",
    "ensemble_mean",
    "ensemble_mean_spread",
)
DERIVED_WEATHER_COLUMN_SUFFIXES = (
    "_wind_direction_10m_sin",
    "_wind_direction_10m_cos",
    "_wind10_u",
    "_wind10_v",
    "_wind_shear_100m_minus_10m",
    "_shortwave_x_cloud_cover",
    "_shortwave_x_clear_sky_proxy",
    "_dk1_minus_dk2",
)

CHRONOS2_MODEL_MODULE = "chronos.chronos2.model"

CALENDAR_COVARIATES = [
    "local_hour",
    "local_day_of_week",
    "local_month",
    "is_weekend",
    "is_dst",
    "utc_offset_hours",
]


@dataclass(frozen=True)
class Chronos2LoRAWeatherConfig:
    model_artifact_path: str | Path = DEFAULT_CHRONOS_LORA_ARTIFACT_PATH
    base_model_id: str = "amazon/chronos-2"
    context_length: int = 1024
    prediction_length: int = 36
    quantile_levels: tuple[float, float, float] = (0.10, 0.50, 0.90)
    device_map: str = "cpu"
    torch_dtype: str | None = None
    weather_features_long_path: str | Path = DEFAULT_WEATHER_FEATURES_LONG_PATH
    information_cutoff_local_time: str = DEFAULT_INFORMATION_CUTOFF_LOCAL_TIME
    weather_covariate_mode: Literal[
        "all",
        "raw",
        "ensemble",
        "ensemble_mean",
        "ensemble_mean_spread",
    ] = "ensemble_mean"
    batch_size: int = 128
    cross_learning: bool = False
    add_weather_ensemble_features: bool = True
    add_weather_derived_features: bool = False
    weather_horizon_min_coverage: float = 1.0
    weather_future_fallback_policy: Literal["error", "zero"] = "error"


PRODUCTION_CHRONOS_LORA_WEATHER_CONFIG = Chronos2LoRAWeatherConfig()


@dataclass
class Chronos2ProductionFrames:
    context_df: pd.DataFrame
    future_df: pd.DataFrame
    horizon_metadata: pd.DataFrame
    prediction_length: int
    covariates: list[str]
    weather_coverage_by_series: dict[str, float]


@dataclass
class Chronos2LoRAWeatherDayAhead:
    """Production adapter that loads a trained LoRA artifact and never updates its weights."""

    config: Chronos2LoRAWeatherConfig = PRODUCTION_CHRONOS_LORA_WEATHER_CONFIG
    pipeline: Any | None = None
    model_name: str = "chronos_weather"
    model_version: str | None = None

    def __post_init__(self) -> None:
        if self.config.context_length <= 0:
            raise ValueError("context_length must be positive")
        if self.config.prediction_length <= 0:
            raise ValueError("prediction_length must be positive")
        if self.config.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not 0 < self.config.weather_horizon_min_coverage <= 1:
            raise ValueError("weather_horizon_min_coverage must be in (0, 1]")
        if self.config.weather_future_fallback_policy not in {"error", "zero"}:
            raise ValueError("weather_future_fallback_policy must be 'error' or 'zero'")
        if self.config.weather_covariate_mode not in WEATHER_COVARIATE_MODES:
            raise ValueError(
                f"weather_covariate_mode must be one of {list(WEATHER_COVARIATE_MODES)}"
            )
        if tuple(self.config.quantile_levels) != (0.10, 0.50, 0.90):
            raise ValueError("Chronos2LoRAWeatherDayAhead currently expects q10/q50/q90 quantiles")
        self._history: pd.DataFrame | None = None
        self._artifact_manifest: dict[str, Any] | None = None

    def fit(self, history: pd.DataFrame) -> "Chronos2LoRAWeatherDayAhead":
        self._history = _prepare_weather_history(history)
        return self

    def predict(
        self,
        future: pd.DataFrame,
        history: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        history_frame = _resolve_weather_history(history, self._history)
        future_frame = _prepare_weather_future(future)
        covariates = self.artifact_covariates()
        weather = load_weather_features(self.config.weather_features_long_path)
        frames = build_lora_weather_prediction_frames(
            history_frame,
            future_frame,
            weather=weather,
            covariates=covariates,
            config=self.config,
        )
        pred_df = self._predict_df(frames)
        scored = frames.horizon_metadata.merge(
            pred_df[["unique_id", "ds_utc", "y_pred", "q10", "q50", "q90"]],
            on=["unique_id", "ds_utc"],
            how="left",
        )
        if scored[["y_pred", "q10", "q50", "q90"]].isna().any().any():
            missing = int(scored["y_pred"].isna().sum())
            raise ValueError(f"Chronos LoRA predictions are missing delivery rows: missing={missing}")
        scored["model_name"] = self.model_name
        scored["model_version"] = self.model_version or str(
            self.artifact_manifest().get("release_id", "unknown")
        )
        output_columns = [
            "unique_id",
            "ds_utc",
            "forecast_origin_utc",
            "horizon",
            *[column for column in TARGET_CONTRACT_COLUMNS if column in scored.columns],
            "model_name",
            "model_version",
            "q10",
            "q50",
            "q90",
            "y_pred",
        ]
        return scored[output_columns].sort_values(["unique_id", "ds_utc"]).reset_index(drop=True)

    def artifact_manifest(self) -> dict[str, Any]:
        if self._artifact_manifest is None:
            self._artifact_manifest = load_lora_artifact_manifest(self.config.model_artifact_path)
        return self._artifact_manifest

    def artifact_covariates(self) -> list[str]:
        manifest = self.artifact_manifest()
        validate_artifact_weather_policy(manifest, self.config)
        covariates = manifest.get("covariates")
        if not isinstance(covariates, list) or not covariates or not all(isinstance(item, str) for item in covariates):
            raise ValueError("Chronos LoRA artifact manifest must contain a non-empty string list `covariates`")
        return list(covariates)

    def _pipeline(self) -> Any:
        if self.pipeline is None:
            self.pipeline = load_chronos_lora_pipeline(self.config)
        return self.pipeline

    def _predict_df(self, frames: Chronos2ProductionFrames) -> pd.DataFrame:
        pipeline = self._pipeline()
        if not hasattr(pipeline, "predict_df"):
            raise TypeError("Chronos-2 LoRA production pipeline must provide predict_df(...)")
        raw = pipeline.predict_df(
            frames.context_df,
            future_df=frames.future_df,
            prediction_length=frames.prediction_length,
            quantile_levels=list(self.config.quantile_levels),
            id_column="item_id",
            timestamp_column="timestamp",
            target="target",
            batch_size=self.config.batch_size,
            context_length=self.config.context_length,
            cross_learning=self.config.cross_learning,
            freq="h",
        )
        output = rename_chronos_prediction_columns(raw).rename(columns={"item_id": "unique_id"})
        require_columns(output, ["unique_id", "timestamp", "y_pred", "q10", "q50", "q90"], "Chronos predictions")
        output["ds_utc"] = from_chronos_timestamp(output["timestamp"])
        return output


def build_lora_weather_prediction_frames(
    history: pd.DataFrame,
    future: pd.DataFrame,
    *,
    weather: pd.DataFrame,
    covariates: list[str],
    config: Chronos2LoRAWeatherConfig,
) -> Chronos2ProductionFrames:
    history_frame = _prepare_weather_history(history)
    future_frame = _prepare_weather_future(future)
    origin = _single_forecast_origin(future_frame)
    information_cutoff = _single_information_cutoff(future_frame, origin)
    history_available = filter_price_history_available_before(
        history_frame,
        information_cutoff,
    )
    if history_available.empty:
        raise ValueError(f"No Chronos history rows available before {origin.isoformat()}")

    context = history_available.groupby("unique_id", group_keys=False).tail(config.context_length).copy()
    context_lengths = context.groupby("unique_id")["ds_utc"].size()
    if int(context_lengths.min()) < config.context_length:
        raise ValueError(
            "Insufficient Chronos history available before "
            f"{origin.isoformat()}: minimum rows per series is {int(context_lengths.min())}"
        )

    last_by_id = context.groupby("unique_id")["ds_utc"].max()
    if last_by_id.nunique() != 1:
        raise ValueError(f"Chronos context series do not share a final timestamp before {origin.isoformat()}")
    last_context_ts = last_by_id.iloc[0]

    prediction_timestamps = pd.date_range(
        start=last_context_ts + pd.Timedelta(hours=1),
        end=future_frame["ds_utc"].max(),
        freq="h",
        tz="UTC",
    )
    if prediction_timestamps.empty:
        raise ValueError("Chronos prediction timestamp range is empty")

    ids = future_frame[["unique_id", "area"]].drop_duplicates("unique_id")
    full_future = ids.merge(pd.DataFrame({"ds_utc": prediction_timestamps}), how="cross")
    full_future["forecast_origin_utc"] = origin
    full_future["information_cutoff_utc"] = information_cutoff
    full_future = add_copenhagen_calendar(full_future)

    context_full = context.copy()
    context_full["forecast_origin_utc"] = context_full[PRICE_AVAILABILITY_COLUMN]
    context_full = add_price_availability(
        context_full,
        publication_local_time=config.information_cutoff_local_time,
        column="information_cutoff_utc",
    )
    context_full = add_copenhagen_calendar(context_full)
    context_full = add_weather_covariates(context_full, weather, config=config, expected_covariates=covariates)
    full_future = add_weather_covariates(full_future, weather, config=config, expected_covariates=covariates)

    _require_covariate_columns(context_full, covariates, "Chronos context frame")
    _require_covariate_columns(full_future, covariates, "Chronos future frame")
    require_lora_weather_signal(context_full, covariates, "Chronos context frame")
    weather_coverage = validate_weather_horizon_coverage(
        full_future,
        covariates,
        min_coverage=config.weather_horizon_min_coverage,
        fallback_policy=config.weather_future_fallback_policy,
    )

    context_full = fill_lora_covariates(context_full, covariates, role="context")
    full_future = fill_lora_covariates(full_future, covariates, role="future")
    context_full["item_id"] = context_full["unique_id"]
    context_full["timestamp"] = to_chronos_timestamp(context_full["ds_utc"])
    full_future["item_id"] = full_future["unique_id"]
    full_future["timestamp"] = to_chronos_timestamp(full_future["ds_utc"])

    context_df = context_full[["item_id", "timestamp", "y", *covariates]].rename(columns={"y": "target"})
    future_df = full_future[["item_id", "timestamp", *covariates]]
    horizon_metadata_columns = [
        "unique_id",
        "ds_utc",
        "forecast_origin_utc",
        *(["information_cutoff_utc"] if "information_cutoff_utc" in future_frame else []),
        "horizon",
        *[column for column in TARGET_CONTRACT_COLUMNS if column in future_frame.columns],
    ]
    horizon_metadata = future_frame[horizon_metadata_columns].copy()
    return Chronos2ProductionFrames(
        context_df=context_df.sort_values(["item_id", "timestamp"]).reset_index(drop=True),
        future_df=future_df.sort_values(["item_id", "timestamp"]).reset_index(drop=True),
        horizon_metadata=horizon_metadata.sort_values(["unique_id", "ds_utc"]).reset_index(drop=True),
        prediction_length=len(prediction_timestamps),
        covariates=list(covariates),
        weather_coverage_by_series=weather_coverage,
    )


def load_lora_artifact_manifest(model_artifact_path: str | Path) -> dict[str, Any]:
    artifact_path = Path(model_artifact_path)
    manifest_path = artifact_path / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing Chronos LoRA artifact manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    schema_version = manifest.get("artifact_schema_version")
    if schema_version != CHRONOS_LORA_ARTIFACT_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported Chronos LoRA artifact schema version: "
            f"{schema_version!r}; expected {CHRONOS_LORA_ARTIFACT_SCHEMA_VERSION}"
        )
    _validate_artifact_file_hashes(artifact_path, manifest)
    _validate_base_model_revision(artifact_path, manifest)
    validate_chronos_release_identity(manifest)
    return manifest


def _validate_base_model_revision(artifact_path: Path, manifest: dict[str, Any]) -> None:
    expected = manifest.get("base_model_revision")
    if not expected:
        raise ValueError("Chronos artifact manifest must pin base_model_revision")
    adapter_config_path = artifact_path / "adapter_config.json"
    if not adapter_config_path.is_file():
        raise ValueError(f"Chronos artifact file is missing: {adapter_config_path}")
    adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
    observed = adapter_config.get("revision")
    if observed != expected:
        raise ValueError(
            "Chronos adapter base revision does not match its manifest: "
            f"adapter={observed!r}, manifest={expected!r}"
        )


def _validate_artifact_file_hashes(
    artifact_path: Path,
    manifest: dict[str, Any],
) -> None:
    expected = manifest.get("artifact_files_sha256")
    if expected is None:
        return
    if not isinstance(expected, dict) or not expected:
        raise ValueError("Chronos artifact_files_sha256 must be a non-empty object")
    for relative_path, expected_hash in expected.items():
        path = artifact_path / str(relative_path)
        if not path.is_file():
            raise ValueError(f"Chronos artifact file is missing: {path}")
        actual_hash = _file_sha256(path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"Chronos artifact checksum mismatch for {path}: "
                f"expected {expected_hash}, got {actual_hash}"
            )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_artifact_weather_policy(
    manifest: dict[str, Any],
    config: Chronos2LoRAWeatherConfig,
) -> None:
    selection_policy = manifest.get("weather_selection_policy")
    expected_selection_policy = {
        "name": WEATHER_SELECTION_POLICY,
        "cutoff_priority": list(WEATHER_CUTOFF_COLUMNS),
        "stable_feature_names": True,
        "excluded_parameters": list(EXCLUDED_WEATHER_PARAMETERS),
        "historical_cutoff_local_time": config.information_cutoff_local_time,
    }
    if selection_policy != expected_selection_policy:
        raise ValueError(
            "Chronos artifact weather-selection policy is incompatible with runtime: "
            f"runtime={expected_selection_policy}, artifact={selection_policy}"
        )
    artifact_mode = manifest.get("weather_covariate_mode")
    if artifact_mode != config.weather_covariate_mode:
        raise ValueError(
            "Chronos runtime weather-covariate mode does not match the trained artifact: "
            f"runtime={config.weather_covariate_mode!r}, artifact={artifact_mode!r}"
        )
    artifact_experiment_policy = {
        "cross_learning": _artifact_boolean_policy(
            manifest,
            "cross_learning",
            default=False,
        ),
        "add_weather_ensemble_features": _artifact_boolean_policy(
            manifest,
            "add_weather_ensemble_features",
            default=True,
        ),
        "add_weather_derived_features": _artifact_boolean_policy(
            manifest,
            "add_weather_derived_features",
            default=False,
        ),
    }
    runtime_experiment_policy = {
        "cross_learning": config.cross_learning,
        "add_weather_ensemble_features": config.add_weather_ensemble_features,
        "add_weather_derived_features": config.add_weather_derived_features,
    }
    if artifact_experiment_policy != runtime_experiment_policy:
        raise ValueError(
            "Chronos runtime ablation policy does not match the trained artifact: "
            f"runtime={runtime_experiment_policy}, artifact={artifact_experiment_policy}"
        )
    policy = manifest.get("weather_horizon_coverage_policy")
    if not isinstance(policy, dict):
        raise ValueError(
            "Chronos LoRA artifact manifest must contain `weather_horizon_coverage_policy`"
        )
    expected = {
        "unit": WEATHER_HORIZON_COVERAGE_UNIT,
        "minimum": float(config.weather_horizon_min_coverage),
        "insufficient_coverage_fallback": config.weather_future_fallback_policy,
    }
    observed = {
        "unit": policy.get("unit"),
        "minimum": policy.get("minimum"),
        "insufficient_coverage_fallback": policy.get("insufficient_coverage_fallback"),
    }
    if observed != expected:
        raise ValueError(
            "Chronos runtime weather coverage policy does not match the trained artifact: "
            f"runtime={expected}, artifact={observed}"
        )


def _artifact_boolean_policy(
    manifest: dict[str, Any],
    name: str,
    *,
    default: bool,
) -> bool:
    value = manifest.get(name, default)
    if not isinstance(value, bool):
        raise ValueError(f"Chronos artifact policy {name!r} must be boolean")
    return value


def load_weather_features(path: str | Path) -> pd.DataFrame:
    weather_path = Path(path)
    if not weather_path.exists():
        raise FileNotFoundError(f"Missing Chronos weather feature file: {weather_path}")
    return pd.read_parquet(weather_path)


def weather_artifact_summary(path: str | Path) -> dict[str, Any]:
    weather_path = Path(path)
    if not weather_path.exists():
        return {
            "weather_features_long_path": str(weather_path),
            "weather_features_exists": False,
        }
    weather = load_weather_features(weather_path)
    summary: dict[str, Any] = {
        "weather_features_long_path": str(weather_path),
        "weather_features_exists": True,
        "weather_feature_rows": int(len(weather)),
        "weather_features_sha256": _file_sha256(weather_path),
    }
    if "dataset_version" in weather.columns:
        summary["weather_dataset_versions"] = sorted(
            weather["dataset_version"].dropna().astype(str).unique().tolist()
        )
    for column in (
        "forecast_reference_time_type",
        "forecast_reference_time_is_observed",
        "forecast_availability_time_type",
    ):
        if column in weather.columns:
            summary[column] = sorted(
                str(value) for value in weather[column].dropna().unique().tolist()
            )
    if "ds_utc" in weather.columns:
        summary["weather_max_ds_utc"] = pd.to_datetime(weather["ds_utc"], utc=True).max()
    if "forecast_available_at_utc" in weather.columns:
        summary["weather_max_forecast_available_at_utc"] = pd.to_datetime(
            weather["forecast_available_at_utc"],
            utc=True,
        ).max()
    return summary


def add_weather_covariates(
    frame: pd.DataFrame,
    weather: pd.DataFrame,
    *,
    config: Chronos2LoRAWeatherConfig,
    expected_covariates: list[str] | None = None,
) -> pd.DataFrame:
    enriched = join_weather_features(frame, weather)
    if config.add_weather_ensemble_features:
        enriched = add_weather_ensemble_features(enriched)
    if config.add_weather_derived_features:
        enriched = add_weather_derived_features(enriched)
    if expected_covariates is not None:
        enriched = materialize_unavailable_weather_covariates(
            enriched,
            weather,
            expected_covariates,
        )
    return enriched


def materialize_unavailable_weather_covariates(
    frame: pd.DataFrame,
    weather: pd.DataFrame,
    covariates: list[str],
) -> pd.DataFrame:
    output = frame.copy()
    if "feature_name" not in weather.columns:
        return output
    source_features = {
        canonical_weather_feature_name(feature)
        for feature in weather["feature_name"].dropna().astype(str)
    }
    for column in covariates:
        if column in output.columns or not column.startswith("weather_"):
            continue
        if column in source_features or _ensemble_covariate_has_source(column, source_features):
            output[column] = np.nan
    return output


def _ensemble_covariate_has_source(column: str, source_features: set[str]) -> bool:
    if not column.startswith("weather_ensemble_"):
        return False
    body = column.removeprefix("weather_ensemble_")
    for suffix in ("_mean", "_min", "_max", "_spread"):
        if not body.endswith(suffix):
            continue
        parameter = body[: -len(suffix)]
        if not parameter:
            return False
        matching_sources = [
            feature
            for feature in source_features
            if feature.startswith("weather_")
            and not feature.startswith("weather_ensemble_")
            and feature.endswith(f"_{parameter}")
        ]
        return len(matching_sources) >= 2
    return False


def selected_weather_columns(
    frame: pd.DataFrame,
    mode: str,
    *,
    include_derived_features: bool = False,
) -> list[str]:
    columns = weather_value_columns(frame)
    if mode == "raw":
        selected = [
            column for column in columns if not column.startswith("weather_ensemble_")
        ]
    elif mode == "ensemble":
        selected = [
            column for column in columns if column.startswith("weather_ensemble_")
        ]
    elif mode == "ensemble_mean":
        selected = [
            column
            for column in columns
            if column.startswith("weather_ensemble_") and column.endswith("_mean")
        ]
    elif mode == "ensemble_mean_spread":
        selected = [
            column
            for column in columns
            if column.startswith("weather_ensemble_")
            and column.endswith(("_mean", "_spread"))
        ]
    elif mode == "all":
        selected = columns
    else:
        raise ValueError(f"Unknown weather covariate mode: {mode!r}")

    if include_derived_features:
        selected = list(
            dict.fromkeys(
                [
                    *selected,
                    *[
                        column
                        for column in columns
                        if column.endswith(DERIVED_WEATHER_COLUMN_SUFFIXES)
                    ],
                ]
            )
        )
    return selected


def fill_lora_covariates(
    frame: pd.DataFrame,
    covariates: list[str],
    *,
    role: Literal["training", "context", "future"] = "training",
) -> pd.DataFrame:
    """Fill covariates without borrowing values from later valid times."""

    if role not in {"training", "context", "future"}:
        raise ValueError(f"Unknown covariate frame role: {role!r}")

    output = frame.sort_values(["unique_id", "ds_utc"]).copy()
    missing_columns = [column for column in covariates if column not in output.columns]
    if missing_columns:
        output = output.assign(**dict.fromkeys(missing_columns, np.nan))
    for column in covariates:
        if pd.api.types.is_bool_dtype(output[column]):
            output[column] = output[column].astype("int8")
    output[covariates] = output[covariates].fillna(0.0)
    return output


def validate_weather_horizon_coverage(
    frame: pd.DataFrame,
    covariates: list[str],
    *,
    min_coverage: float = 1.0,
    fallback_policy: Literal["error", "zero"] = "error",
) -> dict[str, float]:
    """Validate required weather-covariate cell coverage for every series."""

    if not 0 < min_coverage <= 1:
        raise ValueError("min_coverage must be in (0, 1]")
    if fallback_policy not in {"error", "zero"}:
        raise ValueError("fallback_policy must be 'error' or 'zero'")
    weather_columns = [column for column in covariates if column.startswith("weather_")]
    if not weather_columns:
        return {}
    _require_covariate_columns(frame, weather_columns, "weather horizon")
    row_coverage = frame[weather_columns].notna().mean(axis=1)
    coverage = row_coverage.groupby(frame["unique_id"], observed=True).mean().astype(float)
    insufficient = coverage[coverage < min_coverage]
    if not insufficient.empty and fallback_policy == "error":
        details = {str(item_id): float(value) for item_id, value in insufficient.items()}
        raise ValueError(
            "Chronos future weather coverage is below the configured minimum "
            f"({WEATHER_HORIZON_COVERAGE_UNIT}, min_coverage={min_coverage}): {details}"
        )
    return {str(item_id): float(value) for item_id, value in coverage.items()}


def rename_chronos_prediction_columns(predictions: pd.DataFrame) -> pd.DataFrame:
    output = predictions.copy()
    rename_map = {}
    for level in [0.1, 0.5, 0.9]:
        quantile_name = f"q{int(round(level * 100))}"
        candidates = [str(level), f"{level:.1f}", f"{level:.2f}"]
        for candidate in candidates:
            if candidate in output.columns:
                rename_map[candidate] = quantile_name
                break
    output = output.rename(columns=rename_map)
    if "predictions" in output.columns:
        output["y_pred"] = output["predictions"]
    elif "q50" in output.columns:
        output["y_pred"] = output["q50"]
    else:
        raise ValueError("Chronos output did not include predictions or q50")
    return output


def to_chronos_timestamp(series: pd.Series) -> pd.Series:
    values = pd.to_datetime(series, utc=True)
    return values.dt.tz_localize(None)


def from_chronos_timestamp(series: pd.Series) -> pd.Series:
    values = pd.to_datetime(series)
    if values.dt.tz is None:
        return values.dt.tz_localize("UTC")
    return values.dt.tz_convert("UTC")


def _prepare_weather_history(history: pd.DataFrame) -> pd.DataFrame:
    require_columns(history, ["unique_id", "area", "ds_utc", "y"], "history")
    return (
        ensure_price_availability(normalize_utc_column(history, "ds_utc"))
        .sort_values(["unique_id", "ds_utc"])
        .reset_index(drop=True)
    )


def _prepare_weather_future(future: pd.DataFrame) -> pd.DataFrame:
    require_columns(future, ["unique_id", "area", "ds_utc", "forecast_origin_utc", "horizon"], "future")
    output = normalize_utc_column(future, "ds_utc")
    output = normalize_utc_column(output, "forecast_origin_utc")
    if "information_cutoff_utc" in output.columns:
        output = normalize_utc_column(output, "information_cutoff_utc")
    output = add_target_contract(output)
    return output.sort_values(["unique_id", "ds_utc"]).reset_index(drop=True)


def _resolve_weather_history(
    history: pd.DataFrame | None,
    fitted_history: pd.DataFrame | None,
) -> pd.DataFrame:
    if history is not None:
        return _prepare_weather_history(history)
    if fitted_history is not None:
        return fitted_history
    raise ValueError("history must be supplied either through fit() or predict()")


def _single_forecast_origin(future: pd.DataFrame) -> pd.Timestamp:
    origins = future["forecast_origin_utc"].drop_duplicates().tolist()
    if len(origins) != 1:
        raise ValueError("Chronos production model expects exactly one forecast_origin_utc")
    return to_utc_timestamp(origins[0])


def _single_information_cutoff(
    future: pd.DataFrame,
    fallback_origin: pd.Timestamp,
) -> pd.Timestamp:
    if "information_cutoff_utc" not in future.columns:
        return fallback_origin
    cutoffs = future["information_cutoff_utc"].drop_duplicates().tolist()
    if len(cutoffs) != 1:
        raise ValueError("Chronos production model expects exactly one information_cutoff_utc")
    cutoff = to_utc_timestamp(cutoffs[0])
    if cutoff > fallback_origin:
        raise ValueError(
            "Chronos information_cutoff_utc must not be after "
            "forecast_origin_utc"
        )
    return cutoff


def _require_covariate_columns(frame: pd.DataFrame, covariates: list[str], frame_name: str) -> None:
    missing = [column for column in covariates if column not in frame.columns]
    if missing:
        raise ValueError(f"{frame_name} is missing Chronos artifact covariates: {missing[:20]}")


def require_lora_weather_signal(frame: pd.DataFrame, covariates: list[str], frame_name: str) -> None:
    weather_columns = [column for column in covariates if column.startswith("weather_")]
    if not weather_columns:
        return
    has_signal = frame[weather_columns].notna().any(axis=1)
    signal_by_series = has_signal.groupby(frame["unique_id"]).any()
    missing_series = signal_by_series.index[~signal_by_series].tolist()
    if missing_series:
        sample_columns = [column for column in ["unique_id", "area", "ds_utc", "forecast_origin_utc"] if column in frame]
        sample = frame.loc[frame["unique_id"].isin(missing_series), sample_columns].head(5).to_dict(orient="records")
        raise ValueError(f"{frame_name} has series with no availability-safe weather signal: {sample}")


def ensure_chronos_available() -> None:
    _chronos2_pipeline_class()


def load_chronos_lora_pipeline(config: Chronos2LoRAWeatherConfig) -> Any:
    artifact_path = Path(config.model_artifact_path)
    if not artifact_path.exists():
        raise FileNotFoundError(f"Missing Chronos LoRA model artifact directory: {artifact_path}")
    pipeline_cls = _chronos2_pipeline_class()
    kwargs: dict[str, Any] = {"device_map": config.device_map}
    if config.torch_dtype:
        kwargs["torch_dtype"] = config.torch_dtype
    kwargs.update(_peft_import_allowlist_kwargs())
    return pipeline_cls.from_pretrained(str(artifact_path), **kwargs)


def _peft_import_allowlist_kwargs() -> dict[str, Any]:
    """Allow PEFT to import only the Chronos-2 model module, where PEFT has that guard.

    Newer PEFT versions refuse to import base-model classes outside their default
    allowlist. Older versions do not know the argument and would forward it to the
    base model, so it is passed only when supported.
    """

    try:
        from peft import AutoPeftModel
    except ImportError:
        return {}
    if "import_allowlist" not in inspect.signature(AutoPeftModel.from_pretrained).parameters:
        return {}
    return {"import_allowlist": [CHRONOS2_MODEL_MODULE]}


def _import_chronos() -> Any:
    try:
        import chronos
    except ImportError as exc:
        raise ImportError(
            "Chronos production models require the optional Chronos dependency. "
            'Run `uv sync --extra dev --extra chronos` to install it.'
        ) from exc
    return chronos


def _chronos2_pipeline_class() -> Any:
    chronos = _import_chronos()
    pipeline_cls = getattr(chronos, "Chronos2Pipeline", None)
    if pipeline_cls is None:
        raise ImportError(
            "Chronos-2 LoRA production models require a chronos package exposing "
            "Chronos2Pipeline. Install `chronos-forecasting>=2.2` and `peft>=0.18.1`."
        )
    return pipeline_cls
