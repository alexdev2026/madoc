"""The structured output of the agents.

A worker writes one FileArtifact for each file, following the fields of the
overview PDF (page 5). The model only writes what it can tell from the code.
IDs such as the file and component IDs are added by code, because a small model
can copy them wrongly.

The same classes give the JSON schema that is sent with the request, so the
reply has to follow it, and they check the reply afterwards.
"""

import copy
from typing import Any

from pydantic import BaseModel, ConfigDict


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ParameterNote(_Strict):
    name: str
    meaning: str


class ExceptionNote(_Strict):
    type: str
    condition: str


class DependencyUsage(_Strict):
    component: str  # The name used in the code, such as "utils.clean_data".
    purpose: str


class ComponentArtifact(_Strict):
    # The qualified name in the file, such as "Signer.sign" for a method.
    name: str
    behavior: str
    parameters: list[ParameterNote]
    returns: str  # Empty if nothing useful is returned.
    exceptions: list[ExceptionNote]
    side_effects: list[str]
    dependency_usage: list[DependencyUsage]
    edge_cases: list[str]
    # Where in the code the explanation comes from, such as names or lines.
    evidence: list[str]
    # What could not be worked out from the code. Better than a guess.
    uncertainties: list[str]


class FileArtifact(_Strict):
    purpose: str
    components: list[ComponentArtifact]


class StoredComponent(ComponentArtifact):
    """A component's explanation, with the ID that code matched it to."""

    component_id: str


class StoredFileArtifact(_Strict):
    """What is saved for a file once all of its parts are combined."""

    file_id: str
    purpose: str
    components: list[StoredComponent]  # In source order.
    # Components that the worker did not explain, even after a retry.
    missing: list[str]
    # Problems found when combining parts, such as a component explained twice.
    conflicts: list[str]

    def component(self, component_id: str) -> StoredComponent | None:
        for item in self.components:
            if item.component_id == component_id:
                return item
        return None


def response_format(model: type[BaseModel], name: str) -> dict[str, Any]:
    """The `response_format` that makes a reply follow `model`'s schema.

    References are replaced by the definitions they point to. Constrained
    decoding does not always support them.
    """
    schema = model.model_json_schema()
    definitions = schema.pop("$defs", {})

    def inline(value: Any) -> Any:
        if isinstance(value, dict):
            if "$ref" in value:
                target = value["$ref"].removeprefix("#/$defs/")
                return inline(copy.deepcopy(definitions[target]))
            return {key: inline(item) for key, item in value.items()}
        if isinstance(value, list):
            return [inline(item) for item in value]
        return value

    return {
        "type": "json_schema",
        "json_schema": {"name": name, "strict": True, "schema": inline(schema)},
    }
