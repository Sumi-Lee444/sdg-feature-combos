"""Stratified feature combination count allocation.

Computes all cross-type feature combinations and distributes
a total generation count proportionally across them.
"""

import logging
from itertools import product
from math import floor
from typing import Any, get_args

from sdg_feature_combos.types import (
    DatasetFeatures,
    FeatureCombo,
    FeatureType,
    FeatureValueMetadata,
)

logger = logging.getLogger(__name__)

_VALID_FEATURE_TYPES: frozenset[str] = frozenset(get_args(FeatureType))
_REQUIRED_VALUE_KEYS: frozenset[str] = frozenset(
    FeatureValueMetadata.__required_keys__
)


def _validate_dataset_feature_types(
    dataset_features: DatasetFeatures,
) -> None:
    """Validate that all feature type keys in the dataset are 'rule' or 'var'.

    Operates at the dataset level. Checks that every top-level key in
    the dataset is a valid FeatureType.

    Args:
        dataset_features (DatasetFeatures):
            Dataset feature metadata to validate.

    Raises:
        ValueError: If any feature type key is not 'rule' or 'var'.
    """
    logger.debug("Validating feature types for dataset.")
    for feature_type in dataset_features:
        if feature_type not in _VALID_FEATURE_TYPES:
            raise ValueError(
                f"Unknown feature type '{feature_type}'. "
                f"Must be one of {sorted(_VALID_FEATURE_TYPES)}."
            )
    logger.debug("Feature type validation passed for dataset.")


def _validate_no_duplicate_feature_names(
    dataset_features: DatasetFeatures,
) -> None:
    """Validate that no feature name appears more than once per feature type.

    Operates at the dataset level. Checks that each feature name is
    unique across all FeatureSpec objects within a given feature type.

    Args:
        dataset_features (DatasetFeatures):
            Dataset feature metadata to validate.

    Raises:
        ValueError: If any feature name is duplicated within a
            feature type.
    """
    logger.debug("Validating feature name uniqueness for dataset.")
    for feature_type, feature_specs in dataset_features.items():
        seen: set[str] = set()
        for feature_spec in feature_specs:
            for feature_name in feature_spec:
                if feature_name in seen:
                    raise ValueError(
                        f"Duplicate feature name '{feature_name}' "
                        f"in feature type '{feature_type}'."
                    )
                seen.add(feature_name)
    logger.debug("Feature name uniqueness validation passed for dataset.")


def _validate_fv_metadata_schema(
    fv_metadata: dict[str, Any],
    feature_name: str,
    feature_type: str,
) -> None:
    """Validate that a FeatureValueMetadata object conforms to its schema.

    Checks for both missing required keys and unexpected extra keys
    against the schema defined by FeatureValueMetadata.

    Args:
        fv_metadata (dict[str, Any]): The FeatureValueMetadata
            object to validate.
        feature_name (str): Feature name, used in error messages.
        feature_type (str): Feature type, used in error messages.

    Raises:
        ValueError: If any required key is missing or any unexpected
            key is present.
    """
    entry_keys = set(fv_metadata.keys())
    missing = _REQUIRED_VALUE_KEYS - entry_keys
    if missing:
        raise ValueError(
            f"FeatureValueMetadata for '{feature_name}' in type "
            f"'{feature_type}' is missing keys: {sorted(missing)}."
        )
    unexpected = entry_keys - _REQUIRED_VALUE_KEYS
    if unexpected:
        raise ValueError(
            f"FeatureValueMetadata for '{feature_name}' in type "
            f"'{feature_type}' has unexpected keys: "
            f"{sorted(unexpected)}."
        )


def _validate_dataset_fv_metadata_schema(
    dataset_features: DatasetFeatures,
) -> None:
    """Ensure all FeatureValueMetadata objects in the dataset conform to their schema.

    Iterates all features in the dataset and calls
    _validate_fv_metadata_schema on each FeatureValueMetadata object.

    Args:
        dataset_features (DatasetFeatures):
            Dataset feature metadata to validate.

    Raises:
        ValueError: If any FeatureValueMetadata object has missing or
            unexpected keys.
    """
    logger.debug("Validating FeatureValueMetadata schema for dataset.")
    for feature_type, feature_specs in dataset_features.items():
        logger.debug(
            "Checking FeatureValueMetadata schema for feature type '%s'.",
            feature_type,
        )
        for feature_spec in feature_specs:
            for feature_name, fv_metadata_lst in feature_spec.items():
                for fv_metadata in fv_metadata_lst:
                    _validate_fv_metadata_schema(
                        fv_metadata, feature_name, feature_type
                    )
    logger.debug(
        "FeatureValueMetadata schema validation passed for dataset."
    )


def _validate_feature_frequencies(freq_lst: list[float]) -> None:
    """Validate that all frequency values are non-negative and sum to 1.

    Args:
        freq_lst (list[float]): List of frequency values.

    Raises:
        ValueError: If any frequency is negative, or if the
            frequencies do not sum to 1 (all-zero lists are valid
            and will not raise).
    """
    for freq in freq_lst:
        if freq < 0:
            raise ValueError(f"Received negative frequency: '{freq}'")

    freq_sum = sum(freq_lst)
    if freq_sum != 0 and freq_sum != 1:
        raise ValueError(
            "Frequencies for a given feature must sum to 1, "
            f"but are instead '{sum(freq_lst)}'."
        )


def _allocate_counts(
    combo_records: list[dict[str, Any]], num_to_generate: int
) -> list[int]:
    """Distribute counts across combinations proportionally to frequencies.

    Args:
        combo_records (list[dict[str, Any]]): Feature combination
            dicts, each containing a 'freq_product' (float) key
            used for proportional allocation.
        num_to_generate (int): Total number of counts to allocate.

    Returns:
        list[int]: Integer counts assigned to each combination,
            summing to num_to_generate.

    Example:
        >>> combo_records = [
             {'freq_product': 0.42, 'features_by_type': {}, 'features_name_flag_map': {}},
             {'freq_product': 0.18, 'features_by_type': {}, 'features_name_flag_map': {}},
             {'freq_product': 0.28, 'features_by_type': {}, 'features_name_flag_map': {}},
             {'freq_product': 0.12, 'features_by_type': {}, 'features_name_flag_map': {}}
         ]
        >>> _allocate_counts(combo_records, 10)
        [4, 2, 3, 1]
    """
    total_freq = sum(r["freq_product"] for r in combo_records)
    counts_raw = [
        num_to_generate * (r["freq_product"] / total_freq)
        for r in combo_records
    ]
    counts_int = [floor(c) for c in counts_raw]
    remainders = [c - floor(c) for c in counts_raw]

    remainder_total = num_to_generate - sum(counts_int)
    indices_sorted = sorted(
        range(len(remainders)), key=lambda i: remainders[i], reverse=True
    )
    for i in indices_sorted[:remainder_total]:
        counts_int[i] += 1
    return counts_int


def _validate_dataset_frequencies(
    dataset_features: DatasetFeatures,
) -> None:
    """Ensure all features in the dataset have valid frequency distributions.

    Operates at the dataset level. Checks that every feature's
    frequencies are non-negative and sum to 1. Also checks that each
    frequency value is numeric. All-zero frequency lists are valid.

    Args:
        dataset_features (DatasetFeatures):
            Dataset feature metadata to validate.

    Raises:
        ValueError: If any frequency value is not numeric, or if
            a feature's frequency list is invalid.
    """
    logger.debug("Validating feature frequencies for dataset.")
    for (
        feature_type,
        feature_specs,
    ) in dataset_features.items():
        logger.debug(
            "Checking frequencies for feature type '%s'.", feature_type
        )
        for feature_spec in feature_specs:
            for (
                feature_name,
                fv_metadata_lst,
            ) in feature_spec.items():
                for fv_metadata in fv_metadata_lst:
                    if not isinstance(
                        fv_metadata["frequency"], (int, float)
                    ):
                        raise ValueError(
                            f"frequency for feature '{feature_name}'"
                            f" in type '{feature_type}' must be a "
                            f"number, got "
                            f"'{type(fv_metadata['frequency']).__name__}'."
                        )
                freq_lst = [
                    fv_metadata["frequency"]
                    for fv_metadata in fv_metadata_lst
                ]
                try:
                    _validate_feature_frequencies(freq_lst)
                except Exception as e:
                    raise ValueError(
                        f"Invalid frequencies for feature "
                        f"'{feature_name}' in type "
                        f"'{feature_type}': {e}"
                    ) from e
    logger.debug("Frequency validation passed for dataset.")


def _prune_zero_frequencies(
    dataset_features: DatasetFeatures,
) -> DatasetFeatures:
    """Prune feature metadata items with frequency 0.

    Return a pruned version of dataset_features where:
      - all feature metadata items with frequency 0 are pruned
      - any feature that becomes empty is pruned
      - any feature type that becomes empty is pruned

    Args:
        dataset_features (DatasetFeatures):
            The input dataset feature metadata.

    Returns:
        DatasetFeatures:
            A cleaned up version of the dataset feature metadata.

    Example:
        >>> metadata = {
             "rule": [
                 {"color": [
                     {"flag": "R", "value": "red", "frequency": 0.6},
                     {"flag": "B", "value": "blue", "frequency": 0.4},
                     {"flag": "G", "value": "green", "frequency": 0},
                 ]},
                 {"type": [
                     {"flag": "p", "value": "pen", "frequency": 0},
                     {"flag": "e", "value": "eraser", "frequency": 0}
                 ]}
             ],
             "var": [
                 {"size": [
                     {"flag": "S", "value": "small", "frequency": 0},
                     {"flag": "M", "value": "medium", "frequency": 0},
                     {"flag": "L", "value": "large", "frequency": 0}
                 ]}
             ]
         }
        >>> _prune_zero_frequencies(metadata)
            {
                "rule": [
                    {
                        "color": [
                        {"flag": "R", "value": "red", "frequency": 0.6},
                        {"flag": "B", "value": "blue", "frequency": 0.4}
                        ]
                    }
                ]
            }
    """
    cleaned = {}

    for feature_type, feature_specs in dataset_features.items():
        cleaned_features = []

        for feature_spec in feature_specs:
            cleaned_feature = {}
            for feature_name, fv_metadata_lst in feature_spec.items():
                # Drop only zero-frequency values
                filtered_values = [
                    fv_metadata
                    for fv_metadata in fv_metadata_lst
                    if fv_metadata["frequency"] != 0
                ]
                # Only keep the feature if some values remain
                if filtered_values:
                    cleaned_feature[feature_name] = filtered_values
            # Keep this feature block only if it has at least one feature left
            if cleaned_feature:
                cleaned_features.append(cleaned_feature)
        # Keep the whole feature type only if it has any remaining features
        if cleaned_features:
            cleaned[feature_type] = cleaned_features

    return cleaned


def _compute_joint_combinations(
    dataset_features: DatasetFeatures,
) -> list[dict[str, Any]]:
    """Generate all cross-type feature combinations with their joint frequencies.

    Args:
        dataset_features (DatasetFeatures): A
            DatasetFeatures object mapping each FeatureType
            to a list of FeatureSpec objects. Each FeatureSpec maps
            a single feature name to its list of
            FeatureValueMetadata objects.

    Returns:
        list[dict[str, Any]]: Feature combination dicts, each
            containing:
            - 'freq_product' (float): product of feature frequencies
            - 'features_by_type' (dict): feature values
              grouped by type
            - 'features_name_flag_map' (dict): feature name to
              flag mapping

    Example:
        >>> dataset_features = {
                "rule": [
                    {
                        "label": [
                            {"flag": 1, "value": "LoF yes", "frequency": 0.5},
                            {"flag": 0, "value": "LoF no", "frequency": 0.5},
                        ]
                        },
                    {
                            "safe": [
                            {"flag": 1, "value": "Safe.", "frequency": 0.5},
                            {"flag": 0, "value": "Unsafe.", "frequency": 0.5},
                        ]
                    }
                ],
                "var": [
                    {
                        "length": [
                            {"flag": "short", "value": "10-15", "frequency": 0.4},
                            {"flag": "medium", "value": "20-30", "frequency": 0.3},
                            {"flag": "long", "value": "35-50", "frequency": 0.3},
                        ]
                    }
                ]
            }

        >>> _compute_joint_combinations(dataset_features)
        [
            {'freq_product': 0.1, 'features_by_type': {'rule': [{'label': 'LoF yes'}, {'safe': 'Safe.'}], 'var': [{'length': '10-15'}]}, 'features_name_flag_map': {'label': 1, 'safe': 1, 'length': 'short'}},
            {'freq_product': 0.075, 'features_by_type': {'rule': [{'label': 'LoF yes'}, {'safe': 'Safe.'}], 'var': [{'length': '20-30'}]}, 'features_name_flag_map': {'label': 1, 'safe': 1, 'length': 'medium'}},
            {'freq_product': 0.075, 'features_by_type': {'rule': [{'label': 'LoF yes'}, {'safe': 'Safe.'}], 'var': [{'length': '35-50'}]}, 'features_name_flag_map': {'label': 1, 'safe': 1, 'length': 'long'}},
            {'freq_product': 0.1, 'features_by_type': {'rule': [{'label': 'LoF yes'}, {'safe': 'Unsafe.'}], 'var': [{'length': '10-15'}]}, 'features_name_flag_map': {'label': 1, 'safe': 0, 'length': 'short'}},
            {'freq_product': 0.075, 'features_by_type': {'rule': [{'label': 'LoF yes'}, {'safe': 'Unsafe.'}], 'var': [{'length': '20-30'}]}, 'features_name_flag_map': {'label': 1, 'safe': 0, 'length': 'medium'}},
            {'freq_product': 0.075, 'features_by_type': {'rule': [{'label': 'LoF yes'}, {'safe': 'Unsafe.'}], 'var': [{'length': '35-50'}]}, 'features_name_flag_map': {'label': 1, 'safe': 0, 'length': 'long'}},
            {'freq_product': 0.1, 'features_by_type': {'rule': [{'label': 'LoF no'}, {'safe': 'Safe.'}], 'var': [{'length': '10-15'}]}, 'features_name_flag_map': {'label': 0, 'safe': 1, 'length': 'short'}},
            {'freq_product': 0.075, 'features_by_type': {'rule': [{'label': 'LoF no'}, {'safe': 'Safe.'}], 'var': [{'length': '20-30'}]}, 'features_name_flag_map': {'label': 0, 'safe': 1, 'length': 'medium'}},
            {'freq_product': 0.075, 'features_by_type': {'rule': [{'label': 'LoF no'}, {'safe': 'Safe.'}], 'var': [{'length': '35-50'}]}, 'features_name_flag_map': {'label': 0, 'safe': 1, 'length': 'long'}},
            {'freq_product': 0.1, 'features_by_type': {'rule': [{'label': 'LoF no'}, {'safe': 'Unsafe.'}], 'var': [{'length': '10-15'}]}, 'features_name_flag_map': {'label': 0, 'safe': 0, 'length': 'short'}},
            {'freq_product': 0.075, 'features_by_type': {'rule': [{'label': 'LoF no'}, {'safe': 'Unsafe.'}], 'var': [{'length': '20-30'}]}, 'features_name_flag_map': {'label': 0, 'safe': 0, 'length': 'medium'}},
            {'freq_product': 0.075, 'features_by_type': {'rule': [{'label': 'LoF no'}, {'safe': 'Unsafe.'}], 'var': [{'length': '35-50'}]}, 'features_name_flag_map': {'label': 0, 'safe': 0, 'length': 'long'}},
        ]
    """
    feature_types = list(dataset_features.keys())

    # Step 1: Compute all combinations within each feature type
    feature_combinations_by_type = {}
    for ft in feature_types:
        feature_specs = dataset_features[ft]
        per_feature_values = []
        for feature_spec in feature_specs:
            for feature_name, fv_metadata_lst in feature_spec.items():
                per_feature_values.append(
                    [
                        {
                            feature_name: fv_metadata["value"],
                            "flag": fv_metadata["flag"],
                            "frequency": fv_metadata["frequency"],
                        }
                        for fv_metadata in fv_metadata_lst
                    ]
                )
        logger.debug("per_feature_values: %s", per_feature_values)
        feature_combinations_by_type[ft] = list(product(*per_feature_values))
        logger.debug(
            "feature_combinations_by_type: %s",
            feature_combinations_by_type,
        )

    # Step 2: Cartesian product across feature types
    all_combos = list(product(*feature_combinations_by_type.values()))
    logger.debug("all_combos: %s", all_combos)

    combo_records = []
    for combo_across_types in all_combos:
        freq_product = 1.0
        features_by_type = {}
        features_name_flag_map = {}

        for ft, type_combo in zip(feature_types, combo_across_types):
            features_by_type[ft] = []
            for feature_dict in type_combo:
                feature_name = next(
                    k for k in feature_dict if k not in ("flag", "frequency")
                )
                features_by_type[ft].append(
                    {feature_name: feature_dict[feature_name]}
                )
                features_name_flag_map[feature_name] = feature_dict["flag"]
                freq_product *= feature_dict["frequency"]

        combo_records.append(
            {
                "freq_product": freq_product,
                "features_by_type": features_by_type,
                "features_name_flag_map": features_name_flag_map,
            }
        )

    return combo_records


def _compute_stratified_feature_combos(
    dataset_features: DatasetFeatures, num_to_generate: int
) -> list[FeatureCombo]:
    """Compute stratified counts for all valid feature combinations.

    Operates at the dataset level on a DatasetFeatures object.
    It:
    1. Validates the dataset feature schema.
    2. Builds all valid cross-type feature combinations.
    3. Calculates proportional frequencies from component products.
    4. Allocates integer counts that sum to `num_to_generate`,
       distributing rounding remainder to top fractional remainders.

    Args:
        dataset_features (DatasetFeatures):
            A DatasetFeatures object mapping each FeatureType
            to a list of FeatureSpec objects. Each FeatureSpec maps
            a single feature name to its list of
            FeatureValueMetadata objects.
        num_to_generate (int):
            Total number of instances to distribute across all combinations.

    Returns:
        list[FeatureCombo]:
            A list of mappings, one per valid cross-type feature combination.
            Each mapping includes:
              - `"count"`: integer number of instances allocated to the combination
              - `"features_by_type"`: feature values grouped by type
              - `"features_name_flag_map"`: mapping of feature names to their flags

    Raises:
        ValueError: If the dataset contains unknown feature types,
            duplicate feature names, malformed FeatureValueMetadata
            objects, or invalid frequency distributions.

    Example:
        >>> metadata = {
             "rule": [
                 {"color": [
                     {"flag": "R", "value": "red", "frequency": 0.6},
                     {"flag": "B", "value": "blue", "frequency": 0.4}
                 ]}
             ],
             "var": [
                 {"size": [
                     {"flag": "S", "value": "small", "frequency": 0.7},
                     {"flag": "L", "value": "large", "frequency": 0.3}
                 ]}
             ]
         }
        >>> _compute_stratified_feature_combos(metadata, 10)
        [
            {
                "count": 4,
                "features_by_type": {
                    "rule": [{"color": "red"}],
                    "var": [{"size": "small"}]
                },
                "features_name_flag_map": {"color": "R", "size": "S"}
            },
            {
                "count": 2,
                "features_by_type": {
                    "rule": [{"color": "red"}],
                    "var": [{"size": "large"}]
                },
                "features_name_flag_map": {"color": "R", "size": "L"}
            },
            {
                "count": 3,
                "features_by_type": {
                    "rule": [{"color": "blue"}],
                    "var": [{"size": "small"}]
                },
                "features_name_flag_map": {"color": "B", "size": "S"}
            },
            {
                "count": 1,
                "features_by_type": {
                    "rule": [{"color": "blue"}],
                    "var": [{"size": "large"}]
                },
                "features_name_flag_map": {"color": "B", "size": "L"}
            }
        ]
    """
    logger.info("Validating features schema for dataset.")
    _validate_dataset_feature_types(dataset_features)
    _validate_no_duplicate_feature_names(dataset_features)
    _validate_dataset_fv_metadata_schema(dataset_features)
    _validate_dataset_frequencies(dataset_features)
    logger.info("Features schema validation passed for dataset.")
    # drop feature value metadata items with frequency 0
    dataset_features = _prune_zero_frequencies(
        dataset_features
    )
    # Get all combinations directly from nested input
    combo_records = _compute_joint_combinations(dataset_features)
    logger.debug("combo_records: %s", combo_records)
    # Allocate counts proportionally
    counts_int = _allocate_counts(combo_records, num_to_generate)

    output = []
    for record, count in zip(combo_records, counts_int):
        if count > 0:
            output.append(
                {
                    "count": count,
                    "features_by_type": record[
                        "features_by_type"
                    ],
                    "features_name_flag_map": record[
                        "features_name_flag_map"
                    ],
                }
            )
    logger.info(
        "Computed %d feature combinations (%d total samples).",
        len(output),
        num_to_generate,
    )
    return output
