The runtime Pydantic models in `src/strategy_lab/models.py` are the source of truth for validation.
Use the command below after activating the Conda environment to regenerate JSON schemas if needed:

```bat
python -c "from strategy_lab.models import DiscoveryCandidate; import json; print(json.dumps(DiscoveryCandidate.model_json_schema(), indent=2))"
```
