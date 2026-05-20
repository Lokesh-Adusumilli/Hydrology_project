"""
Single-basin model runner for basin 01013500.

Examples
--------
List models:

    python -m src.models.single_basin.run_01013500 --list

Run TimesFM:

    python -m src.models.single_basin.run_01013500 --model timesfm

Run all registered models:

    python -m src.models.single_basin.run_01013500 --model all
"""

from __future__ import annotations

import argparse
import importlib
from dataclasses import dataclass
from typing import Callable, Dict

from src.models.single_basin.config import BASIN_ID, ensure_output_dirs


@dataclass
class ModelSpec:
    key: str
    name: str
    module: str
    function: str
    description: str


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "sarimax": ModelSpec(
        key="sarimax",
        name="SARIMAX A/B",
        module="src.models.single_basin.sarimax_model",
        function="run_sarimax_ab",
        description="Statistical model with target-memory A/B and broad hyperparameter search.",
    ),

    "xgboost": ModelSpec(
        key="xgboost",
        name="XGBoost A/B",
        module="src.models.single_basin.xgboost_model",
        function="run_xgboost_ab",
        description="Tabular boosted trees with A/B target-memory comparison.",
    ),

    "lstm": ModelSpec(
        key="lstm",
        name="LSTM A/B",
        module="src.models.single_basin.lstm_model",
        function="run_lstm_ab",
        description="Sequence model with A/B target-memory comparison.",
    ),

    "patchtst": ModelSpec(
        key="patchtst",
        name="PatchTST A/B",
        module="src.models.single_basin.patchtst_model",
        function="run_patchtst_ab",
        description="Patch-based Transformer time-series model.",
    ),

    "timesfm": ModelSpec(
        key="timesfm",
        name="TimesFM 2.5 A/B",
        module="src.models.single_basin.timesfm_model",
        function="run_timesfm_ab",
        description="Google TimesFM 2.5 foundation model with observed-history vs recursive rollout.",
    ),
}


def print_header() -> None:
    print("=" * 100)
    print(f"Single-basin benchmark runner | Basin {BASIN_ID}")
    print("=" * 100)


def print_model_menu() -> None:
    print("\nAvailable models:")
    print("-" * 100)

    for i, spec in enumerate(MODEL_REGISTRY.values(), start=1):
        print(f"{i}. {spec.key:12s} | {spec.name:20s} | {spec.description}")

    print(f"{len(MODEL_REGISTRY) + 1}. {'all':12s} | Run all registered models")
    print("-" * 100)


def resolve_model_function(spec: ModelSpec) -> Callable:
    module = importlib.import_module(spec.module)

    if not hasattr(module, spec.function):
        raise AttributeError(
            f"Module '{spec.module}' does not define function '{spec.function}'."
        )

    return getattr(module, spec.function)


def run_model(model_key: str) -> None:
    if model_key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_key}'. "
            f"Available models: {list(MODEL_REGISTRY.keys()) + ['all']}"
        )

    spec = MODEL_REGISTRY[model_key]

    print("\n" + "=" * 100)
    print(f"Running model: {spec.name}")
    print(f"Key:           {spec.key}")
    print(f"Description:   {spec.description}")
    print("=" * 100)

    fn = resolve_model_function(spec)
    fn()


def run_all_models() -> None:
    for key in MODEL_REGISTRY:
        run_model(key)


def interactive_select_model() -> str:
    print_model_menu()

    valid_keys = list(MODEL_REGISTRY.keys())
    all_option = str(len(valid_keys) + 1)

    choice = input("\nSelect model number or key: ").strip().lower()

    if choice == "all" or choice == all_option:
        return "all"

    if choice in valid_keys:
        return choice

    if choice.isdigit():
        idx = int(choice)
        if 1 <= idx <= len(valid_keys):
            return valid_keys[idx - 1]

    raise ValueError(f"Invalid selection: {choice}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Single-basin benchmark runner for basin {BASIN_ID}."
    )

    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model key to run. Options: sarimax, xgboost, lstm, patchtst, timesfm, all. If omitted, opens menu.",
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help="List available models and exit.",
    )

    args = parser.parse_args()

    ensure_output_dirs()
    print_header()

    if args.list:
        print_model_menu()
        return

    if args.model is None:
        selected = interactive_select_model()
    else:
        selected = args.model.strip().lower()

    if selected == "all":
        run_all_models()
    else:
        run_model(selected)


if __name__ == "__main__":
    main()