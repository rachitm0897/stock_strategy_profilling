from openai.lib._pydantic import to_strict_json_schema

from strategy_lab.models import DiscoveryCandidate
from strategy_lab.strategies.rules import apply_rule
from strategy_lab.models import Rule
import pandas as pd


def test_discovery_candidate_schema_has_typed_rule_value():
    schema = to_strict_json_schema(DiscoveryCandidate)
    rule_schema = schema["$defs"]["ExtractedRule"]

    assert rule_schema["properties"]["value"]["type"] == "string"


def test_string_rule_values_are_coerced_for_numeric_comparison():
    frame = pd.DataFrame({"signal": [0.1, 0.3, 0.5]})

    result = apply_rule(frame, Rule(field="signal", op=">=", value="0.3"))

    assert result.tolist() == [False, True, True]
