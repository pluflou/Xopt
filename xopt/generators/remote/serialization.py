"""JSON snapshots shared by the HTTP client and server."""

from xopt.generator import Generator


def state_json(generator: Generator, include_model: bool = True) -> str:
    """Skip the fitted model before encoding, retaining custom kernels and means."""
    if not include_model and "model" in type(generator).model_fields:
        generator = generator.model_copy(update={"model": None})
    return generator.to_json(serialize_torch=True, serialize_inline=True)
