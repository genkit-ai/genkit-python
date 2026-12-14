# Generated wire types

`packages/genkit/src/genkit/_core/_typing.py` is generated from the schema shared by all the SDKs (`genkit-tools/genkit-schema.json`) by `scripts/schema_to_typing.py`. Don't edit it by hand; the next regeneration will undo your change.

If a type needs to look different in Python, change the generator's tables:

- `TRANSFORMATIONS` renames a type (`Error` becomes `OperationError` so it doesn't shadow the builtin), drops a field (`apiKey` from config, because config shows up in traces), or adds a suffix so a hand-written subclass can extend it.
- `FIELD_TYPE_OVERRIDES` tightens the type of one field.
- `EXCLUDED` is for types we write by hand.

Give each entry a one-line comment explaining why, in terms a user would care about. Then regenerate the file and run `generate_schema_typing --ci` to check it's in sync.

## Hand-written veneers

Link hand-written public models to `genkit._core._typing` so schema regenerations cannot silently drift:

- Subclass the generated `_typing` class directly when field types stay compatible, as `OutputConfig` subclasses `_typing.OutputConfig` and `Failure` subclasses `_RuntimeErrorWire`.
- Otherwise set `_wire_type` on the class to its `genkit._core._typing` counterpart, add a one-line comment explaining why it cannot inherit (usually Liskov conflicts from swapping `*Data` fields, flattening `PartData`, or narrowing `float` to `int`), and register it in `_NON_SUBCLASS_VENEERS` in `packages/genkit/tests/genkit/core/wire_parity_test.py`.
- If no `_typing` class exists (schema-excluded models like `ModelRequest`/`Operation`, or Python-only configs like `FormatterConfig`), add it to `_NO_WIRE_TYPE_MODELS` in `wire_parity_test.py`.

`wire_parity_test.py` walks every `GenkitModel` and `GenkitConfig` subclass under `genkit.*` and fails CI on unlinked models, missing wire fields, stale entries, or raw `BaseModel` classes that shadow `_typing` names.

