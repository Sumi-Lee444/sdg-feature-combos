"""YAML features catalog loading with strict duplicate-key detection."""

from typing import Any

import yaml

from sdg_feature_combos.types import FeaturesCatalog


class _StrictLoader(yaml.SafeLoader):
    """YAML loader that raises ValueError on duplicate keys."""

    def construct_mapping(
        self,
        node: yaml.MappingNode,
        deep: bool = False,
    ) -> dict[str, Any]:
        """Build a mapping, raising on duplicate keys.

        Args:
            node (yaml.MappingNode): The YAML mapping node.
            deep (bool): Whether to construct values deeply.

        Returns:
            dict[str, Any]: The constructed mapping.

        Raises:
            ValueError: If any duplicate key is found.
        """
        self.flatten_mapping(node)
        pairs: list[tuple[Any, Any]] = []
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if any(k == key for k, _ in pairs):
                raise ValueError(
                    f"Duplicate key '{key}' in "
                    f"'{key_node.start_mark.name}' at line "
                    f"{key_node.start_mark.line + 1}, "
                    f"column {key_node.start_mark.column + 1}."
                )
            value = self.construct_object(value_node, deep=deep)
            pairs.append((key, value))
        return dict(pairs)


def load_catalog(yaml_path: str) -> FeaturesCatalog:
    """Load a features catalog from a YAML file.

    Raises ValueError immediately if any duplicate key is found
    anywhere in the YAML, preventing silent data corruption.

    Args:
        yaml_path (str): Path to the YAML features catalog.

    Returns:
        FeaturesCatalog: The loaded features catalog dict.

    Raises:
        ValueError: If the YAML contains any duplicate keys.
    """
    with open(yaml_path, encoding="utf-8") as f:
        return yaml.load(f, Loader=_StrictLoader)
