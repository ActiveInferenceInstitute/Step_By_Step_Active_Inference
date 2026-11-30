"""Export typed graphs and executable tensors through the pinned GNN package."""

from pathlib import Path

from gnn.parsers import parse_gnn_file_structured

from .gnn_models import MODELS, load_model


def export_model(name: str, path: Path | None = None) -> dict:
    """Return stable views of the native parse and the GNN POMDP extraction."""
    executable = load_model(name, path).to_dict()
    source = MODELS / f"{name}.md" if path is None else path
    parsed = parse_gnn_file_structured(source, strict_validation=True)
    if not parsed.success or parsed.model is None:
        raise ValueError(f"GNN strict syntax validation failed for {source.name}: {parsed.errors}")
    model = parsed.model.to_dict()
    graph = {
        key: model[key]
        for key in (
            "model_name",
            "version",
            "annotation",
            "time_specification",
            "source_format",
            "extensions",
        )
    }
    if graph["time_specification"] is not None:
        graph["time_specification"] = {
            key: graph["time_specification"][key]
            for key in ("time_type", "discretization", "horizon", "step_size")
        }
    fields = {
        "variables": ("name", "var_type", "dimensions", "data_type", "description", "constraints"),
        "connections": (
            "source_variables",
            "target_variables",
            "connection_type",
            "weight",
            "annotation",
            "description",
        ),
        "parameters": ("name", "value", "type_hint", "description"),
    }
    for section, keys in fields.items():
        graph[section] = [{key: item[key] for key in keys} for item in model[section]]
    if graph["model_name"] != executable["model_name"]:
        raise ValueError(f"GNN parser and POMDP extractor disagree for {source.name}")
    return {"source": f"models/{name}.md", "graph": graph, "pomdp": executable}
