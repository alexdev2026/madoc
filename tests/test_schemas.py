import json

import pytest
from pydantic import ValidationError

from agents.schemas import ComponentArtifact, FileArtifact, response_format

COMPONENT = {
    "name": "process",
    "behavior": "Reject empty input, then normalize it.",
    "parameters": [{"name": "data", "meaning": "Non-empty input string"}],
    "returns": "Text stripped of surrounding whitespace and lowercased.",
    "exceptions": [{"type": "ValueError", "condition": "Input string is empty"}],
    "side_effects": [],
    "dependency_usage": [
        {"component": "utils.clean_data", "purpose": "Performs the normalization"}
    ],
    "edge_cases": ["Whitespace-only input produces an empty string."],
    "evidence": ["processor.py:2-5", "utils.py::clean_data"],
    "uncertainties": [],
}


def test_the_example_from_the_overview_is_valid():
    artifact = FileArtifact.model_validate(
        {"purpose": "Validate and normalize input text.", "components": [COMPONENT]}
    )
    assert artifact.components[0].exceptions[0].type == "ValueError"
    assert FileArtifact.model_validate_json(artifact.model_dump_json()) == artifact


@pytest.mark.parametrize(
    "change",
    [
        {"component_id": "demo::processor.py::process"},  # Added by code only.
        {"behavior": None},
        {"parameters": [{"name": "data"}]},
    ],
)
def test_replies_must_follow_the_schema_exactly(change):
    with pytest.raises(ValidationError):
        ComponentArtifact.model_validate({**COMPONENT, **change})
    missing = dict(COMPONENT)
    del missing["uncertainties"]
    with pytest.raises(ValidationError):
        ComponentArtifact.model_validate(missing)


def test_response_format_has_no_references():
    result = response_format(FileArtifact, "file_artifact")

    assert result["type"] == "json_schema"
    assert result["json_schema"]["name"] == "file_artifact"
    text = json.dumps(result)
    assert "$ref" not in text and "$defs" not in text
    schema = result["json_schema"]["schema"]
    component = schema["properties"]["components"]["items"]
    assert component["additionalProperties"] is False
    assert set(component["required"]) == set(COMPONENT)
    parameter = component["properties"]["parameters"]["items"]
    assert parameter["required"] == ["name", "meaning"]
