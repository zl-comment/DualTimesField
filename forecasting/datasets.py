from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.mean) / self.std).astype(np.float32)


@dataclass(frozen=True)
class PriceTransform:
    kind: str = "identity"
    location: float = 0.0
    scale: float = 1.0

    def forward(self, values: np.ndarray) -> np.ndarray:
        if self.kind == "identity":
            return values
        return np.arcsinh((values - self.location) / self.scale)

    def inverse(self, values):
        if self.kind == "identity":
            return values
        sinh = torch.sinh if isinstance(values, torch.Tensor) else np.sinh
        return sinh(values) * self.scale + self.location


# Forecast blocks appended to the future exogenous inputs, in this order.
APPENDED_FUTURE_BLOCKS = ("predispatch_exogenous", "interconnector_exogenous")

# Audited against aligned_baselines_20261012/jobs.json data_hashes and its
# frozen builder (TRAIN_END=2022-01-01). Only these exact legacy bytes may keep
# their original float64-derived, float32-archived fills for that same fold.
_LEGACY_PREDISPATCH_2015_2021_HASHES = frozenset({
    "51d73fd24db3b881b78bd0763df421859d2b84383a7bf85ccf44674faf3697c3",
    "9c3d1cb6a78870c4768de86c0131d4a55279bbbf2723cf63f20ddc90eecc4ab2",
    "79ba498e6e86551b79109188671bbb288687f72b068f23caae6aa2b896bfc573",
    "b2860934f779a1d25011847e42ec290f66685d8cf9e429c9e49eb42121af67c6",
    "c5d0cefe3a17ce7d89a926fd5b6fbc6b2884dc99dc09a2b8056f8f9bef888b18",
    "9fcb09b617bf6b68d90eb5b0fededcc2fbff14ec85864f7183ceb3ae58d09c4c",
})


def _legacy_imputation_matches_fold(path, config):
    data = config["data"]
    bounds = data["split_boundaries"]["train"]
    for name, expected in (("start", "2015-01-01"), ("end_exclusive", "2022-01-01")):
        stamp = pd.Timestamp(bounds[name])
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize(data["timezone"])
        if stamp != pd.Timestamp(expected, tz="Australia/Brisbane"):
            return False
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return digest in _LEGACY_PREDISPATCH_2015_2021_HASHES


def _impute_stale_forecasts(raw_values, origins, stale, feature_names, config):
    """Replace stale forecast vintages using only this fold's training origins.

    The archive's older format already contains fixed-2015--2021 replacements;
    these are deliberately ignored at stale origins. Coverage flags stay zero.
    Fit before target transforms, using all training-period forecast origins,
    matching the historical formal-fold statistic (rather than target windows).
    """
    if not stale.any():
        return raw_values
    data = config["data"]
    bounds = data["split_boundaries"]["train"]
    def unix(value):
        stamp = pd.Timestamp(value)
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize(data["timezone"])
        return int(stamp.timestamp())
    train = (origins >= unix(bounds["start"])) & (origins < unix(bounds["end_exclusive"])) & ~stale
    if not train.any():
        raise ValueError("No non-stale training forecasts for fold-local imputation")
    result = raw_values.copy()
    for index, name in enumerate(feature_names):
        if name in {"predispatch_covered", "ic_covered"}:
            result[stale, :, index] = 0.0
            continue
        values = raw_values[train, :, index]
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite training forecast values for {name}")
        # Archive precision is float32; preserve it before downstream transforms.
        result[stale, :, index] = np.float32(np.median(values))
    return result


def _fit_price_transform(kind: str, train_prices: np.ndarray) -> PriceTransform:
    if kind == "identity":
        return PriceTransform()
    if kind != "asinh":
        raise ValueError(f"Unknown price transform: {kind}")
    location = float(np.median(train_prices))
    # Normalized median absolute deviation (Uniejewski et al., 2018).
    scale = float(np.median(np.abs(train_prices - location)) / 0.6745)
    if scale <= 0:
        raise ValueError("Training prices must have a positive median absolute deviation")
    return PriceTransform(kind=kind, location=location, scale=scale)


def load_forecast_config(config_path: Path | str) -> dict:
    path = Path(config_path).resolve()
    config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    # Model configs may live below configs/<model>/ or configs/legacy/.
    # Resolve dataset paths from the project, not the immediate config parent.
    config["project_root"] = str(next(
        (parent.parent for parent in path.parents if parent.name == "configs"),
        path.parent.parent,
    ))
    return config


def _required_columns(config: Mapping) -> set[str]:
    data_config = config["data"]
    return {
        data_config["delivery_column"],
        data_config["available_column"],
        data_config["region_column"],
        data_config["split_column"],
        *data_config["history_columns"],
        data_config["target_column"],
    }


def _parse_timestamps(frame: pd.DataFrame, config: Mapping) -> pd.DataFrame:
    data_config = config["data"]
    timezone = data_config["timezone"]
    parsed = frame.copy()
    for column in (data_config["delivery_column"], data_config["available_column"]):
        parsed[column] = pd.to_datetime(parsed[column], utc=True).dt.tz_convert(timezone)
    return parsed


def _validate_hourly_timeline(frame: pd.DataFrame, config: Mapping) -> None:
    data_config = config["data"]
    delivery = frame[data_config["delivery_column"]]
    available = frame[data_config["available_column"]]
    if delivery.duplicated().any() or not delivery.is_monotonic_increasing:
        raise ValueError("Delivery timestamps must be unique and strictly increasing")
    if not delivery.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Delivery timestamps must form a continuous hourly grid")
    if not available.is_monotonic_increasing:
        raise ValueError("Availability timestamps must be increasing")
    if not available.eq(delivery + pd.Timedelta(hours=1)).all():
        raise ValueError("Every hourly observation must become available one hour after delivery starts")


def _validate_splits(frame: pd.DataFrame, config: Mapping) -> None:
    data_config = config["data"]
    split_column = data_config["split_column"]
    delivery_column = data_config["delivery_column"]
    timezone = data_config["timezone"]
    actual_names = set(frame[split_column].unique())
    expected_names = set(data_config["split_names"])
    if actual_names != expected_names:
        raise ValueError(f"Split labels {actual_names} do not match {expected_names}")
    matched = np.zeros(len(frame), dtype=bool)
    for split_name, boundaries in data_config["split_boundaries"].items():
        start = pd.Timestamp(boundaries["start"], tz=timezone)
        end = pd.Timestamp(boundaries["end_exclusive"], tz=timezone)
        in_period = frame[delivery_column].ge(start) & frame[delivery_column].lt(end)
        if not frame.loc[in_period, split_column].eq(split_name).all():
            raise ValueError(f"Rows in the {split_name} period have incorrect split labels")
        matched |= in_period.to_numpy()
    if not matched.all():
        raise ValueError("Some timestamps fall outside the configured split periods")


def _relabel_splits(frame: pd.DataFrame, config: Mapping) -> None:
    """Labels rows by the configured split periods instead of the file's labels.

    Used for rolling recalibration, where each refit has its own training,
    validation, and test periods. Rows outside every period are labelled
    "unused": they can still serve as history, but never as a target.
    """
    data_config = config["data"]
    delivery = frame[data_config["delivery_column"]]
    labels = np.full(len(frame), "unused", dtype=object)
    for split_name, boundaries in data_config["split_boundaries"].items():
        start = pd.Timestamp(boundaries["start"], tz=data_config["timezone"])
        end = pd.Timestamp(boundaries["end_exclusive"], tz=data_config["timezone"])
        in_period = (delivery.ge(start) & delivery.lt(end)).to_numpy()
        if (labels[in_period] != "unused").any():
            raise ValueError(f"The {split_name} period overlaps another split period")
        labels[in_period] = split_name
    frame[data_config["split_column"]] = labels


def _load_region_frame(config: Mapping, region: str) -> pd.DataFrame:
    data_config = config["data"]
    region_files = data_config["region_files"]
    if region not in region_files:
        raise KeyError(f"Unknown AEMO region: {region}")
    path = Path(config["project_root"]) / region_files[region]
    frame = pd.read_csv(path)
    missing_columns = _required_columns(config) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")
    frame = _parse_timestamps(frame, config)
    cutoff = data_config.get("load_end_exclusive")
    if cutoff is not None:
        cutoff = pd.Timestamp(cutoff)
        cutoff = (cutoff.tz_localize(data_config["timezone"])
                  if cutoff.tzinfo is None else cutoff.tz_convert(data_config["timezone"]))
        frame = frame.loc[frame[data_config["delivery_column"]].lt(cutoff)].copy()
        if frame.empty:
            raise ValueError("No observations precede load_end_exclusive")
    if not frame[data_config["region_column"]].eq(region).all():
        raise ValueError(f"Region column does not contain only {region}")
    numeric_columns = list(dict.fromkeys(data_config["history_columns"] + [data_config["target_column"]]))
    if frame[numeric_columns].isna().any().any():
        raise ValueError(f"Missing values found in model columns for {region}")
    _validate_hourly_timeline(frame, config)
    if data_config.get("relabel_splits", False):
        _relabel_splits(frame, config)
    else:
        _validate_splits(frame, config)
    price_cap = data_config.get("price_cap")
    if price_cap is not None:
        # Clip the price column before it is used as history or target, so
        # training and scoring both see the capped series.
        target_column = data_config["target_column"]
        frame[target_column] = frame[target_column].clip(upper=float(price_cap))
    return frame


# Forecast features derived from the PD PASA regional arrays.
_DERIVED_FORECAST_FEATURES = {
    # Demand left for scheduled plant after semi-scheduled wind and solar.
    "net_load_mw": lambda archive: archive["demand50_mw"] - archive["uigf_mw"],
    # Width of the 10%-90% probability-of-exceedance demand band.
    "demand_spread_mw": lambda archive: archive["demand10_mw"] - archive["demand90_mw"],
}


def _forecast_feature(archive, name: str) -> np.ndarray:
    if name in archive.files:
        return archive[name].astype(np.float64)
    if name in _DERIVED_FORECAST_FEATURES:
        return _DERIVED_FORECAST_FEATURES[name](archive).astype(np.float64)
    raise KeyError(f"Unknown forecast feature {name!r}; archive has {archive.files}")


def _fit_standardizer(values: np.ndarray) -> Standardizer:
    mean = values.mean(axis=0, dtype=np.float64)
    std = values.std(axis=0, dtype=np.float64)
    if np.any(std == 0):
        raise ValueError("Training features must have non-zero standard deviation")
    return Standardizer(mean=mean, std=std)


def _calendar_feature_map(delivery: pd.Series, train_mask: np.ndarray) -> Dict[str, np.ndarray]:
    hour = delivery.dt.hour.to_numpy()
    day_of_week = delivery.dt.dayofweek.to_numpy()
    day_of_year = delivery.dt.dayofyear.to_numpy()
    days_in_year = np.where(delivery.dt.is_leap_year.to_numpy(), 366.0, 365.0)
    month = delivery.dt.month.to_numpy()
    year = delivery.dt.year.to_numpy(dtype=np.float64)
    year_mean = year[train_mask].mean()
    year_std = year[train_mask].std()
    if year_std == 0:
        raise ValueError("Training years must have non-zero standard deviation")
    return {
        "hour_sin": np.sin(2 * np.pi * hour / 24.0),
        "hour_cos": np.cos(2 * np.pi * hour / 24.0),
        "day_of_week_sin": np.sin(2 * np.pi * day_of_week / 7.0),
        "day_of_week_cos": np.cos(2 * np.pi * day_of_week / 7.0),
        "day_of_year_sin": np.sin(2 * np.pi * (day_of_year - 1) / days_in_year),
        "day_of_year_cos": np.cos(2 * np.pi * (day_of_year - 1) / days_in_year),
        "month_sin": np.sin(2 * np.pi * (month - 1) / 12.0),
        "month_cos": np.cos(2 * np.pi * (month - 1) / 12.0),
        "is_weekend": (day_of_week >= 5).astype(np.float64),
        "year_standardized": (year - year_mean) / year_std,
    }


def _build_calendar_matrix(
    delivery: pd.Series,
    train_mask: np.ndarray,
    feature_names: Sequence[str],
) -> np.ndarray:
    feature_map = _calendar_feature_map(delivery, train_mask)
    unknown = set(feature_names) - set(feature_map)
    if unknown:
        raise ValueError(f"Unknown calendar features: {sorted(unknown)}")
    return np.column_stack([feature_map[name] for name in feature_names]).astype(np.float32)


def _valid_origins(
    frame: pd.DataFrame,
    config: Mapping,
    split: str,
) -> np.ndarray:
    data_config = config["data"]
    protocol = config["forecast_protocol"]
    input_hours = protocol["input_hours"]
    output_hours = protocol["output_hours"]
    stride_hours = protocol["stride_hours"]
    starts = np.arange(input_hours, len(frame) - output_hours + 1, stride_hours)
    split_values = frame[data_config["split_column"]].to_numpy()
    targets_in_split = np.array(
        [np.all(split_values[start:start + output_hours] == split) for start in starts]
    )
    delivery_ns = frame[data_config["delivery_column"]].array.asi8
    available_ns = frame[data_config["available_column"]].array.asi8
    history_is_available = available_ns[starts - 1] <= delivery_ns[starts]
    return starts[targets_in_split & history_is_available]


def _trailing_gas_price(
    delivery: pd.Series, config: Mapping
) -> np.ndarray:
    context_config = config["origin_context"]
    prices = pd.read_csv(Path(config["project_root"]) / context_config["path"])
    daily = prices.groupby("Gas_Date")["Price"].mean()
    daily.index = pd.to_datetime(daily.index)
    window = int(context_config["window_days"])
    # A gas day D runs from 06:00 on D to 06:00 on D + 1 (AEST); only gas days
    # that ended before the delivery hour are used.
    current_gas_day = (
        delivery.dt.tz_localize(None) - pd.Timedelta(hours=6)
    ).dt.normalize()
    trailing = daily.rolling(window).mean().shift(1)
    expected_days = pd.date_range(current_gas_day.min() - pd.Timedelta(days=window), current_gas_day.max())
    missing = expected_days.difference(daily.index)
    if len(missing):
        raise ValueError(f"Missing {len(missing)} gas days, first {missing[0].date()}")
    values = trailing.reindex(current_gas_day).to_numpy(dtype=np.float64)
    if np.isnan(values).any() or np.any(values <= 0):
        raise ValueError("Trailing gas prices must be available and positive")
    return np.log(values)


def _to_unix_seconds(timestamps: pd.Series) -> np.ndarray:
    utc_naive = timestamps.dt.tz_convert("UTC").dt.tz_localize(None)
    return utc_naive.to_numpy(dtype="datetime64[s]").astype(np.int64)


class AEMOForecastDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, config: Mapping, region: str, split: str):
        data_config = config["data"]
        protocol = config["forecast_protocol"]
        if split not in data_config["split_names"]:
            raise ValueError(f"Unknown split: {split}")
        self.region = region
        self.split = split
        self.input_hours = protocol["input_hours"]
        self.output_hours = protocol["output_hours"]
        self.history_feature_names = tuple(data_config["history_columns"])
        self.calendar_feature_names = tuple(protocol["calendar_features"])
        split_values = frame[data_config["split_column"]].to_numpy()
        train_mask = split_values == "train"
        raw_history = frame[list(self.history_feature_names)].to_numpy(dtype=np.float64, copy=True)
        self.target_index = self.history_feature_names.index(data_config["target_column"])
        self.price_transform = _fit_price_transform(
            data_config.get("price_transform", "identity"),
            raw_history[train_mask, self.target_index],
        )
        raw_history[:, self.target_index] = self.price_transform.forward(
            raw_history[:, self.target_index]
        )
        self.history_standardizer = _fit_standardizer(raw_history[train_mask])
        self.history_values = self.history_standardizer.transform(raw_history)
        raw_target = frame[data_config["target_column"]].to_numpy(dtype=np.float32)
        self.target_values_raw = raw_target
        self.target_values = (
            (
                self.price_transform.forward(raw_target.astype(np.float64))
                - self.history_standardizer.mean[self.target_index]
            )
            / self.history_standardizer.std[self.target_index]
        ).astype(np.float32)
        quantile_target = data_config.get("quantile_target", "transformed")
        if quantile_target not in {"transformed", "price"}:
            raise ValueError(f"Unknown quantile target: {quantile_target}")
        self.quantile_standardizer = None
        self.quantile_target_values = None
        if quantile_target == "price":
            self.quantile_standardizer = _fit_standardizer(
                raw_target[train_mask].astype(np.float64)
            )
            self.quantile_target_values = self.quantile_standardizer.transform(
                raw_target.astype(np.float64)
            )
        self.calendar_values = _build_calendar_matrix(
            frame[data_config["delivery_column"]], train_mask, self.calendar_feature_names
        )
        self.origin_context_values = None
        self.origin_context_standardizer = None
        if config.get("origin_context", {}).get("enabled", False):
            raw_context = _trailing_gas_price(frame[data_config["delivery_column"]], config)
            self.origin_context_standardizer = _fit_standardizer(raw_context[train_mask])
            self.origin_context_values = self.origin_context_standardizer.transform(raw_context)
        self.delivery_unix_seconds = _to_unix_seconds(
            frame[data_config["delivery_column"]]
        )
        self.origin_indices = _valid_origins(frame, config, split)
        self.exogenous_time_contracts: dict[str, str] = {}
        self.exogenous_imputation_contracts: dict[str, str] = {}
        self.future_exogenous_feature_names: tuple[str, ...] = ()
        self.future_exogenous_standardizer = None
        self.future_exogenous_full_standardizer = None
        self.future_exogenous_by_origin: dict[int, np.ndarray] = {}
        if config.get("future_exogenous", {}).get("enabled", False):
            (
                self.future_exogenous_feature_names,
                self.future_exogenous_standardizer,
                self.future_exogenous_by_origin,
            ) = self._load_forecast_exogenous(frame, config, region, "future_exogenous")
            self.future_exogenous_full_standardizer = self.future_exogenous_standardizer
        # AEMO predispatch forecasts, appended to the future exogenous inputs so
        # that every reader of those inputs (DGF heads, gate, linear base, and
        # the baselines) sees them.
        for block in APPENDED_FUTURE_BLOCKS:
            if not config.get(block, {}).get("enabled", False):
                continue
            if not self.future_exogenous_by_origin:
                raise ValueError(f"{block} needs future_exogenous")
            names, appended_stdzr, appended = self._load_forecast_exogenous(frame, config, region, block)
            self.future_exogenous_feature_names += names
            if self.future_exogenous_full_standardizer is not None and appended_stdzr is not None:
                self.future_exogenous_full_standardizer = Standardizer(
                    mean=np.concatenate(
                        [
                            np.atleast_1d(self.future_exogenous_full_standardizer.mean),
                            np.atleast_1d(appended_stdzr.mean),
                        ]
                    ),
                    std=np.concatenate(
                        [
                            np.atleast_1d(self.future_exogenous_full_standardizer.std),
                            np.atleast_1d(appended_stdzr.std),
                        ]
                    ),
                )
            self.future_exogenous_by_origin = {
                origin: np.concatenate([values, appended[origin]], axis=-1).astype(np.float32)
                for origin, values in self.future_exogenous_by_origin.items()
                if origin in appended
            }
        # Forecast inputs for the CTF head (e.g. PD PASA net load).
        self.ctf_exogenous_feature_names: tuple[str, ...] = ()
        self.ctf_exogenous_standardizer = None
        self.ctf_exogenous_by_origin: dict[int, np.ndarray] = {}
        if config.get("ctf_exogenous", {}).get("enabled", False):
            (
                self.ctf_exogenous_feature_names,
                self.ctf_exogenous_standardizer,
                self.ctf_exogenous_by_origin,
            ) = self._load_forecast_exogenous(frame, config, region, "ctf_exogenous")
        # Forecast inputs for the DGF quantile head only (e.g. scarcity shortfalls).
        self.quantile_exogenous_feature_names: tuple[str, ...] = ()
        self.quantile_exogenous_standardizer = None
        self.quantile_exogenous_by_origin: dict[int, np.ndarray] = {}
        if config.get("quantile_exogenous", {}).get("enabled", False):
            (
                self.quantile_exogenous_feature_names,
                self.quantile_exogenous_standardizer,
                self.quantile_exogenous_by_origin,
            ) = self._load_forecast_exogenous(frame, config, region, "quantile_exogenous")

    def _load_forecast_exogenous(
        self,
        frame: pd.DataFrame,
        config: Mapping,
        region: str,
        block: str,
    ) -> tuple[tuple[str, ...], Standardizer, dict[int, np.ndarray]]:
        exogenous_config = config[block]
        feature_names = tuple(exogenous_config.get("features", [exogenous_config.get("name")]))
        path = Path(config["project_root"]) / exogenous_config["region_files"][region]
        with np.load(path) as archive:
            origins = archive["forecast_origin_unix"].astype(np.int64)
            raw_values = np.stack(
                [_forecast_feature(archive, name) for name in feature_names], axis=-1
            )
            source_runs = archive["source_run_unix"].astype(np.int64)
            source_stpasa_runs = (
                archive["source_stpasa_run_unix"].astype(np.int64)
                if "source_stpasa_run_unix" in archive.files
                else np.zeros_like(source_runs)
            )
            source_last_changed = archive["source_last_changed_unix"].astype(np.int64)
            target_times = archive["target_time_unix"].copy() if "target_time_unix" in archive.files else None
            stale_mask = archive["stale_origin_mask"].copy() if "stale_origin_mask" in archive.files else None
        # Exclude later forecast vintages before validation or fitting. Reading
        # an NPZ container is distinct from using its later rows in development.
        cutoff = config["data"].get("load_end_exclusive")
        if cutoff is not None:
            cutoff = pd.Timestamp(cutoff)
            if cutoff.tzinfo is None:
                cutoff = cutoff.tz_localize(config["data"]["timezone"])
            keep = origins < int(cutoff.timestamp())
            origins, raw_values = origins[keep], raw_values[keep]
            source_runs = source_runs[keep]
            source_stpasa_runs = source_stpasa_runs[keep]
            source_last_changed = source_last_changed[keep]
            if target_times is not None:
                target_times = target_times[keep]
            if stale_mask is not None:
                stale_mask = stale_mask[keep]
        if raw_values.shape != (len(origins), self.output_hours, len(feature_names)):
            raise ValueError(
                f"{block} values for {region} must have shape "
                f"[N, {self.output_hours}, {len(feature_names)}], got {raw_values.shape}"
            )
        if len(np.unique(origins)) != len(origins):
            raise ValueError(f"Duplicate future exogenous origins for {region}")
        if target_times is not None:
            expected = origins[:, None] + np.arange(self.output_hours)[None, :] * 3600
            if target_times.shape != expected.shape or not np.array_equal(target_times, expected):
                raise ValueError(f"Misaligned external forecast delivery timestamps for {region}/{block}")
            self.exogenous_time_contracts[block] = "verified_archive_target_time_unix"
        else:
            self.exogenous_time_contracts[block] = "unverified_legacy_archive_no_delivery_timestamps"
        if block in APPENDED_FUTURE_BLOCKS:
            inferred_stale = origins - source_last_changed > 6 * 3600
            if stale_mask is not None and (stale_mask.dtype != np.bool_
                    or stale_mask.shape != origins.shape or not np.array_equal(stale_mask, inferred_stale)):
                raise ValueError(f"Invalid stale-origin mask for {region}/{block}")
            if stale_mask is None and _legacy_imputation_matches_fold(path, config):
                self.exogenous_imputation_contracts[block] = "verified_legacy_2015_2021_fill_preserved_by_sha256"
            else:
                raw_values = _impute_stale_forecasts(
                    raw_values, origins, inferred_stale, feature_names, config)
                self.exogenous_imputation_contracts[block] = "fold_train_raw_median_float32"
        price_features = exogenous_config.get("price_features", [])
        for name in price_features:
            # Forecast prices (e.g. AEMO predispatch) go through the target's
            # price transform, so they are on the scale of the target itself.
            index = feature_names.index(name)
            raw_values[..., index] = self.price_transform.forward(raw_values[..., index].astype(np.float64))
        if np.isnan(raw_values).any():
            raise ValueError(f"Missing future exogenous values for {region}")
        if (
            np.any(source_runs > origins)
            or np.any(source_stpasa_runs > origins)
            or np.any(source_last_changed > origins)
        ):
            raise ValueError(f"Future information leakage detected for {region}")

        origin_to_row = {int(origin): index for index, origin in enumerate(origins)}
        required_origins = self.delivery_unix_seconds[self.origin_indices]
        missing = [int(origin) for origin in required_origins if int(origin) not in origin_to_row]
        if missing:
            first = pd.to_datetime(missing[0], unit="s", utc=True)
            raise ValueError(
                f"Missing {len(missing)} future exogenous origins for {region}/{self.split}; "
                f"first missing origin is {first}"
            )

        train_origins = self.delivery_unix_seconds[
            _valid_origins(frame, config, "train")
        ]
        train_rows = [origin_to_row[int(origin)] for origin in train_origins if int(origin) in origin_to_row]
        if not train_rows:
            raise ValueError(f"No training future exogenous values for {region}")
        excess_quantiles = exogenous_config.get("excess_above_train_quantiles")
        if excess_quantiles is not None:
            # Append, for the listed features, the excess above several training
            # quantiles, max(value - knot, 0), so that a linear head can bend
            # its response (e.g. discount high predispatch prices).
            columns = [feature_names.index(name) for name in exogenous_config["excess_features"]]
            selected = raw_values[..., columns]
            knots = np.quantile(
                selected[train_rows].reshape(-1, len(columns)), [float(q) for q in excess_quantiles], axis=0
            )
            raw_values = np.concatenate(
                [raw_values, *(np.maximum(selected - knot, 0.0) for knot in knots)], axis=-1
            )
            feature_names = feature_names + tuple(
                f"{feature_names[c]}_excess_q{q}" for q in excess_quantiles for c in columns
            )
        shortfall_quantiles = exogenous_config.get("shortfall_below_train_quantiles")
        if shortfall_quantiles is not None:
            # Replace each feature with its shortfall below several training
            # quantiles, max(knot - value, 0): a piecewise-linear, convex
            # response that a linear head can use to rise faster as the
            # value gets scarcer.
            knots = np.quantile(
                raw_values[train_rows].reshape(-1, len(feature_names)),
                [float(q) for q in shortfall_quantiles],
                axis=0,
            )
            raw_values = np.concatenate(
                [np.maximum(knot - raw_values, 0.0) for knot in knots], axis=-1
            )
            feature_names = tuple(
                f"{name}_shortfall_q{q}" for q in shortfall_quantiles for name in feature_names
            )
        standardizer = _fit_standardizer(
            raw_values[train_rows].reshape(-1, len(feature_names))
        )
        standardized = standardizer.transform(raw_values)
        clip_quantiles = exogenous_config.get("clip_to_train_quantiles")
        if clip_quantiles is not None:
            # Hold values outside the training support at its edge instead of
            # letting a linear head extrapolate beyond it.
            lower, upper = np.quantile(
                standardized[train_rows].reshape(-1, len(feature_names)),
                [float(clip_quantiles[0]), float(clip_quantiles[1])],
                axis=0,
            )
            if exogenous_config.get("out_of_range", "clip") == "log":
                # Soft saturation: keep the training range linear and compress
                # the excess beyond each bound with log1p.
                below = np.maximum(lower - standardized, 0.0)
                above = np.maximum(standardized - upper, 0.0)
                standardized = (
                    np.clip(standardized, lower, upper)
                    - np.log1p(below)
                    + np.log1p(above)
                ).astype(np.float32)
            else:
                standardized = np.clip(standardized, lower, upper).astype(np.float32)
        # Information ablations preserve dimensions and parameter counts. Apply
        # after all train-only transforms so no value from this source reaches
        # any head, gate, or derived-feature path.
        if exogenous_config.get("zero_values", False):
            standardized = np.zeros_like(standardized)
        by_origin = {
            int(origin): standardized[index]
            for index, origin in enumerate(origins)
        }
        return feature_names, standardizer, by_origin

    def denormalize_target(self, values: torch.Tensor) -> torch.Tensor:
        restored = (
            values * self.history_standardizer.std[self.target_index]
            + self.history_standardizer.mean[self.target_index]
        )
        return self.price_transform.inverse(restored)

    def denormalize_quantiles(self, values: torch.Tensor) -> torch.Tensor:
        if self.quantile_standardizer is None:
            return self.denormalize_target(values)
        return values * self.quantile_standardizer.std + self.quantile_standardizer.mean

    def __len__(self) -> int:
        return len(self.origin_indices)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        forecast_start = int(self.origin_indices[index])
        history_start = forecast_start - self.input_hours
        forecast_end = forecast_start + self.output_hours
        sample = {
            "history_values": torch.from_numpy(
                self.history_values[history_start:forecast_start].copy()
            ),
            "future_calendar": torch.from_numpy(
                self.calendar_values[forecast_start:forecast_end].copy()
            ),
            "target_price": torch.from_numpy(
                self.target_values[forecast_start:forecast_end, None].copy()
            ),
            "target_price_raw": torch.from_numpy(
                self.target_values_raw[forecast_start:forecast_end, None].copy()
            ),
            "forecast_origin_unix": torch.tensor(
                self.delivery_unix_seconds[forecast_start], dtype=torch.int64
            ),
            "target_delivery_unix": torch.from_numpy(
                self.delivery_unix_seconds[forecast_start:forecast_end].copy()
            ),
        }
        if self.origin_context_values is not None:
            sample["origin_context"] = torch.tensor(
                [self.origin_context_values[forecast_start]], dtype=torch.float32
            )
        if self.quantile_target_values is not None:
            sample["target_quantile"] = torch.from_numpy(
                self.quantile_target_values[forecast_start:forecast_end, None].copy()
            )
        origin = int(self.delivery_unix_seconds[forecast_start])
        if self.future_exogenous_by_origin:
            sample["future_exogenous"] = torch.from_numpy(
                self.future_exogenous_by_origin[origin].copy()
            )
        if self.ctf_exogenous_by_origin:
            sample["ctf_exogenous"] = torch.from_numpy(
                self.ctf_exogenous_by_origin[origin].copy()
            )
        if self.quantile_exogenous_by_origin:
            sample["quantile_exogenous"] = torch.from_numpy(
                self.quantile_exogenous_by_origin[origin].copy()
            )
        return sample


def build_region_datasets(
    config_path: Path | str,
    region: str,
) -> Dict[str, AEMOForecastDataset]:
    config = load_forecast_config(config_path)
    frame = _load_region_frame(config, region)
    return {
        split: AEMOForecastDataset(frame, config, region, split)
        for split in config["data"]["split_names"]
    }


def build_all_region_datasets(
    config_path: Path | str,
) -> Dict[str, Dict[str, AEMOForecastDataset]]:
    config = load_forecast_config(config_path)
    return {
        region: build_region_datasets(config_path, region)
        for region in config["data"]["region_files"]
    }
