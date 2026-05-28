"""Type definitions for the sdg_feature_combos package.

Mirrors the structure of features_catalog.yaml.
"""

from typing import Literal, TypeAlias, TypedDict

FeatureType: TypeAlias = Literal["rule", "var"]
FeatureFlag: TypeAlias = str
FeatureValue: TypeAlias = str
FeatureFrequency: TypeAlias = float


class FeatureName(str):
    """Non-empty feature name string."""

    def __new__(cls, name: str) -> "FeatureName":
        """Create a FeatureName, rejecting empty strings.

        Args:
            name (str): The feature name.

        Returns:
            FeatureName: The validated feature name.

        Raises:
            ValueError: If name is empty.
        """
        if not name:
            raise ValueError("FeatureName cannot be empty.")
        return str.__new__(cls, name)


class FeatureValueMetadata(TypedDict):
    """Single feature value with its flag and sampling frequency.

    Attributes:
        flag (FeatureFlag): Short identifier for this value.
        value (FeatureValue): The descriptive value string.
        frequency (FeatureFrequency): Sampling weight (0-1).
    """

    flag: FeatureFlag
    value: FeatureValue
    frequency: FeatureFrequency


FeatureSpec: TypeAlias = dict[FeatureName, list[FeatureValueMetadata]]
DatasetFeatures: TypeAlias = dict[FeatureType, list[FeatureSpec]]
FeaturesCatalog: TypeAlias = dict[str, DatasetFeatures]

FeatureNameValueMap: TypeAlias = dict[FeatureName, FeatureValue]
FeaturesNameFlagMap: TypeAlias = dict[FeatureName, FeatureFlag]
FeaturesByType: TypeAlias = dict[
    FeatureType, list[FeatureNameValueMap]
]


class FeatureCombo(TypedDict):
    """Feature combination with its allocated integer count.

    Attributes:
        count (int): Number of instances allocated to this combo.
        features_by_type (FeaturesByType):
            Feature names and values, grouped by type.
        features_name_flag_map (FeaturesNameFlagMap):
            Mapping of feature names to their flags.
    """

    count: int
    features_by_type: FeaturesByType
    features_name_flag_map: FeaturesNameFlagMap
