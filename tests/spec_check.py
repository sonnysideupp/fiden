"""A strict checker for the OpenAPI schemas in tests/fixtures/*/openapi*.json.

Each fixture is cut from a platform's published spec (operations fiden calls and every schema they
reach; the file names its source and the day it was fetched). `Spec.errors` checks a value against
one of them, OpenAPI 3.0 or 3.1 (type lists, `nullable`, anyOf/oneOf/allOf, enum, const, pattern,
min/max), and is stricter than the spec on one point: an object key that a schema with `properties`
does not list is an error, unless the schema allows additional properties. So a field fiden invents
fails the test instead of being silently dropped (or refused) by the real server."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).parent / "fixtures"

_TYPES = {
    "string": lambda v: isinstance(v, str),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "null": lambda v: v is None,
}


class Spec:
    def __init__(self, platform: str, name: str = "openapi_write.json"):
        self.doc = json.loads((FIXTURES / platform / name).read_text())
        self.schemas = self.doc["schemas"]

    def operation(self, method: str, path: str) -> dict:
        return self.doc["operations"][f"{method} {path}"]

    def request(self, method: str, path: str) -> dict:
        return self.operation(method, path)["request"]

    def response(self, method: str, path: str, code: str = "200") -> dict:
        return self.operation(method, path)["responses"][code]

    def ref(self, name: str) -> dict:
        return {"$ref": f"#/components/schemas/{name}"}

    def errors(self, value: Any, schema: dict, path: str = "$") -> list[str]:
        if "$ref" in schema:
            return self.errors(value, self.schemas[schema["$ref"].rsplit("/", 1)[1]], path)
        if value is None and schema.get("nullable"):
            return []
        errs: list[str] = []
        for sub in schema.get("allOf", []):
            errs += self.errors(value, sub, path)
        if "anyOf" in schema and not any(not self.errors(value, s, path) for s in schema["anyOf"]):
            best = min((self.errors(value, s, path) for s in schema["anyOf"]), key=len)
            return errs + [f"{path}: matches none of anyOf ({best[:3]})"]
        if "oneOf" in schema:
            fits = [s for s in schema["oneOf"] if not self.errors(value, s, path)]
            if len(fits) != 1:
                return errs + [f"{path}: matches {len(fits)} of oneOf"]
        t = schema.get("type")
        if t is not None:
            types = t if isinstance(t, list) else [t]
            if not any(_TYPES[x](value) for x in types):
                return errs + [f"{path}: {type(value).__name__} is not {t}"]
        if "enum" in schema and value not in schema["enum"]:
            errs.append(f"{path}: {value!r} not in {schema['enum']}")
        if "const" in schema and value != schema["const"]:
            errs.append(f"{path}: {value!r} is not {schema['const']!r}")
        if isinstance(value, str) and "pattern" in schema and not re.search(schema["pattern"], value):
            errs.append(f"{path}: {value!r} does not match {schema['pattern']}")
        if _TYPES["number"](value):
            if "minimum" in schema and value < schema["minimum"]:
                errs.append(f"{path}: {value} < {schema['minimum']}")
            if "maximum" in schema and value > schema["maximum"]:
                errs.append(f"{path}: {value} > {schema['maximum']}")
        if isinstance(value, dict):
            props = schema.get("properties")
            errs += [f"{path}.{k}: required" for k in schema.get("required", []) if k not in value]
            extra = schema.get("additionalProperties")
            for k, v in value.items():
                if props is not None and k in props:
                    errs += self.errors(v, props[k], f"{path}.{k}")
                elif isinstance(extra, dict):
                    errs += self.errors(v, extra, f"{path}.{k}")
                elif props is not None and not extra:
                    errs.append(f"{path}.{k}: not in the spec")
        if isinstance(value, list) and "items" in schema:
            for i, v in enumerate(value):
                errs += self.errors(v, schema["items"], f"{path}[{i}]")
        return errs

    def check(self, value: Any, schema: dict | str) -> None:
        errs = self.errors(value, self.ref(schema) if isinstance(schema, str) else schema)
        assert not errs, errs[:10]
