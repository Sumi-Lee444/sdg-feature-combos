"""sdg_feature_combos: stratified feature combination counts.

Load a features catalog YAML and compute feature
combinations with proportionally allocated integer counts.
"""

from sdg_feature_combos._loader import load_catalog
from sdg_feature_combos.stratify import (
    _compute_stratified_feature_combos,
)
from sdg_feature_combos.types import (
    FeaturesByType,
    FeaturesCatalog,
    DatasetFeatures,
    FeatureCombo,
)

__version__ = "0.1.0"
__author__ = "Sumi Lee"

__all__ = [
    "FeaturesByType",
    "FeaturesCatalog",
    "FeatureCombo",
    "build_feature_combos",
    "format_template_vars",
    "load_catalog",
]


def build_feature_combos(
    yaml_path: str,
    dataset_nm: str,
    total_num_to_generate: int,
) -> list[FeatureCombo]:
    """Build stratified feature combination counts from a YAML features catalog.

    Loads the features catalog at yaml_path, extracts the named
    dataset's metadata, and returns feature combinations with integer
    counts allocated proportionally to their joint frequencies.

    Args:
        yaml_path (str): Path to the YAML features catalog.
        dataset_nm (str): Name of the dataset in the features catalog.
        total_num_to_generate (int): Total count to distribute
            across all feature combinations.

    Returns:
        list[FeatureCombo]: Feature combinations with their
            allocated integer counts.

    Raises:
        KeyError: If dataset_nm is not found in the features catalog.
        ValueError: If the YAML contains duplicate keys, or if the
            dataset contains unknown feature types, duplicate feature
            names, malformed FeatureValueMetadata objects, or invalid
            frequency distributions.

    Example:
        >>> combos = build_feature_combos(
        ...     yaml_path="examples/features_catalog.yaml",
        ...     dataset_nm="process_safety_obs",
        ...     total_num_to_generate=1000,
        ... )
        >>> combos[0]
        {
            "count": 49,
            "features_by_type": {
                "rule": [
                    {"safe": "Generate a safe observation."},
                    {"topic": "Your observation should relate to Potential Dropped Objects (PDO)."},
                ],
                "var": [{"length": "5-15"}],
            },
            "features_name_flag_map": {
                "safe": 1,
                "topic": "pdo_uncontroll_motion",
                "length": "very_short",
            },
        }
    """
    catalog = load_catalog(yaml_path)
    if dataset_nm not in catalog:
        raise KeyError(
            f"Dataset '{dataset_nm}' not found in feature catalog. "
            f"Available datasets: {list(catalog.keys())}"
        )
    metadata: DatasetFeatures = catalog[dataset_nm]
    return _compute_stratified_feature_combos(
        metadata, total_num_to_generate
    )


def format_template_vars(
    features_by_type: FeaturesByType,
) -> dict[str, str]:
    """Format feature values as a flat dict for Jinja template rendering.

    Produces keys of the form '{feature_name}_{feature_type}',
    matching the placeholder convention used in prompt templates.

    Args:
        features_by_type (FeaturesByType):
            Feature values grouped by type (e.g. 'rule', 'var').

    Returns:
        dict[str, str]: Flat mapping of template variable names
            to their values.

    Example:
        >>> format_template_vars({
        ...     "rule": [
        ...         {"safe": "Generate a safe observation."},
        ...         {"topic": "Your observation should relate to Potential Dropped Objects (PDO)."},
        ...     ],
        ...     "var": [{"length": "5-15"}],
        ... })
        {
            "safe_rule": "Generate a safe observation.",
            "topic_rule": "Your observation should relate to Potential Dropped Objects (PDO).",
            "length_var": "5-15",
        }
    """
    result: dict[str, str] = {}
    for f_type, f_list in features_by_type.items():
        for feature_map in f_list:
            for f_name, f_value in feature_map.items():
                result[f"{f_name}_{f_type}"] = f_value
    return result
