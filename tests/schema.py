"""The part of JSON Schema that `match_data.schema.json` uses, to check outputs without a
dependency. An unknown keyword fails, so the copy in tests/data can be replaced safely.
"""

import json
from pathlib import Path

MATCH_DATA = json.loads(
    (Path(__file__).parent / "data/match_data.schema.json").read_text(encoding="utf-8"))
KNOWN = {"$schema", "title", "$defs", "$ref", "type", "additionalProperties", "properties",
         "required", "const", "enum", "anyOf", "items", "minItems", "maxItems", "minimum",
         "exclusiveMinimum"}


def _is(value, kind: str) -> bool:
    number = isinstance(value, int | float) and not isinstance(value, bool)
    return {
        "null": value is None, "boolean": isinstance(value, bool),
        "string": isinstance(value, str), "array": isinstance(value, list),
        "object": isinstance(value, dict), "number": number,
        "integer": number and value == int(value),
    }[kind]


def errors(value, schema=None, where: str = "$") -> list[str]:
    """Return what breaks the contract, one line per fault."""
    schema = MATCH_DATA if schema is None else schema
    assert set(schema) <= KNOWN, set(schema) - KNOWN
    if "$ref" in schema:
        return errors(value, MATCH_DATA["$defs"][schema["$ref"].rsplit("/", 1)[1]], where)
    if "anyOf" in schema:
        options = [errors(value, option, where) for option in schema["anyOf"]]
        return [] if [] in options else options[0]
    if "const" in schema and value != schema["const"]:
        return [f"{where}: not {schema['const']}"]
    if "enum" in schema and value not in schema["enum"]:
        return [f"{where}: {value!r} is not allowed"]
    if "type" in schema and not _is(value, schema["type"]):
        return [f"{where}: {value!r} is not of type {schema['type']}"]
    found = []
    if isinstance(value, dict):
        found += [f"{where}: {key} is missing" for key in schema["required"] if key not in value]
        found += [f"{where}: {key} is unknown" for key in value if key not in schema["properties"]]
        for key in value.keys() & schema["properties"].keys():
            found += errors(value[key], schema["properties"][key], f"{where}.{key}")
    if isinstance(value, list):
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)):
            found.append(f"{where}: {len(value)} items")
        for index, item in enumerate(value):
            found += errors(item, schema["items"], f"{where}[{index}]")
    if "minimum" in schema and value < schema["minimum"]:
        found.append(f"{where}: below {schema['minimum']}")
    if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
        found.append(f"{where}: not above {schema['exclusiveMinimum']}")
    return found
