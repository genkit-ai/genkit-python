# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests that every hand-written Genkit model links to its generated wire type."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from typing import get_args

from pydantic import BaseModel, RootModel

import genkit
from genkit._ai._formats._types import FormatterConfig
from genkit._core import _typing as typing_mod
from genkit._core._base import GenkitConfig, GenkitModel
from genkit._core._model import (
    AgentInit,
    AgentInput,
    AgentOutput,
    AgentResult,
    AgentStreamChunk,
    Artifact,
    Document,
    EmbedRequest,
    GenerateActionOptions,
    Message,
    ModelConfig,
    ModelRequest,
    ModelResponse,
    ModelResponseChunk,
    MultipartToolResponse,
    Part,
    Resume,
    SessionSnapshot,
    SessionState,
)
from genkit._core._operation import Operation

# Hand-written models that cannot subclass their generated _typing twin (mostly
# due to Liskov substitution violations when field types swap *Data for veneer
# types like Part/Message/Document, or narrow float -> int). Prefer subclassing
# the _typing class directly (as OutputConfig and Failure do) whenever possible.
_NON_SUBCLASS_VENEERS: dict[type[BaseModel], str] = {
    ModelConfig: 'narrows token counts from float to int (Liskov) and adds extra bag for provider keys',
    Part: 'flattens PartData RootModel union into a single class without .root',
    Resume: 'respond/restart hold Part instead of PartData (Liskov)',
    Message: 'content holds Part instead of PartData (Liskov)',
    GenerateActionOptions: 'docs/resume hold Document/Resume instead of wire types (Liskov)',
    Document: 'content holds Part instead of PartData (Liskov)',
    Artifact: 'parts holds Part instead of PartData (Liskov)',
    EmbedRequest: 'input holds Document instead of DocumentData (Liskov) and is generic over options',
    SessionState: 'messages/artifacts hold Message/Artifact instead of wire types (Liskov)',
    SessionSnapshot: 'state holds SessionState instead of _typing.SessionState (Liskov)',
    AgentInit: 'state holds SessionState instead of _typing.SessionState (Liskov)',
    AgentInput: 'message/resume hold Message/Resume instead of wire types (Liskov)',
    AgentOutput: 'message/artifacts hold Message/Artifact instead of wire types (Liskov)',
    AgentResult: 'message/artifacts hold Message/Artifact instead of wire types (Liskov)',
    ModelResponseChunk: 'content holds Part instead of PartData (Liskov) and is generic over OutputT',
    AgentStreamChunk: 'model_chunk/artifact hold veneer types instead of wire types (Liskov)',
    MultipartToolResponse: 'content holds Part instead of PartData (Liskov) and is generic over OutputT',
}

# Hand-written GenkitModel subclasses that have no generated class in
# genkit._core._typing (either excluded in scripts/schema_to_typing.py or
# Python-only config objects).
_NO_WIRE_TYPE_MODELS: dict[type[BaseModel], str] = {
    ModelRequest: 'excluded in scripts/schema_to_typing.py (generic hand-written request)',
    ModelResponse: 'excluded in scripts/schema_to_typing.py (generic hand-written response)',
    Operation: 'excluded in scripts/schema_to_typing.py (generic over output, uses Failure)',
    FormatterConfig: 'Python-only Formatter request defaults; not part of genkit-schema.json',
}

_SKIP_MODULES = frozenset({
    'genkit._core._base',
    'genkit._core._typing',
    # Removed module tombstone that raises ModuleNotFoundError on import.
    'genkit.evaluator',
})


def _discover_pydantic_models() -> tuple[list[type[BaseModel]], list[type[BaseModel]]]:
    """Return (genkit_models, raw_basemodels) defined across genkit.*."""
    genkit_models: list[type[BaseModel]] = []
    raw_basemodels: list[type[BaseModel]] = []
    for mod_info in pkgutil.walk_packages(genkit.__path__, prefix=f'{genkit.__name__}.'):
        if mod_info.name in _SKIP_MODULES:
            continue
        mod = importlib.import_module(mod_info.name)
        for _, obj in inspect.getmembers(mod, inspect.isclass):
            if obj.__module__ != mod.__name__:
                continue
            if not issubclass(obj, BaseModel) or obj in (GenkitModel, GenkitConfig):
                continue
            # Skip Pydantic runtime-parameterized generic classes like Operation[ModelResponse].
            if obj.__pydantic_generic_metadata__['origin'] is not None:
                continue
            if issubclass(obj, (GenkitModel, GenkitConfig)):
                genkit_models.append(obj)
            else:
                raw_basemodels.append(obj)
    return genkit_models, raw_basemodels


def _subclasses_typing_model(cls: type[BaseModel]) -> bool:
    """Return True if cls inherits directly or transitively from a _typing model."""
    return any(base.__module__ == typing_mod.__name__ for base in cls.__mro__[1:])


def _subclasses_linked_veneer(cls: type[BaseModel]) -> bool:
    """Return True if cls subclasses another veneer that already declares _wire_type."""
    return any('_wire_type' in base.__dict__ for base in cls.__mro__[1:])


def _wire_field_names(wire_type: type[BaseModel]) -> set[str]:
    """Return all wire field names, expanding RootModel unions like PartData."""
    if issubclass(wire_type, RootModel):
        root_field = wire_type.model_fields.get('root')
        if root_field is not None and root_field.annotation is not None:
            names: set[str] = set()
            for member in get_args(root_field.annotation):
                if inspect.isclass(member) and issubclass(member, BaseModel):
                    names |= set(member.model_fields)
            if names:
                return names
    return set(wire_type.model_fields)


def test_every_genkit_model_links_to_wire_type() -> None:
    """Every GenkitModel/GenkitConfig across genkit.* must subclass _typing or link via _wire_type."""
    unlinked: list[str] = []
    undocumented: list[str] = []
    bad_links: list[str] = []

    genkit_models, _ = _discover_pydantic_models()
    for cls in genkit_models:
        if _subclasses_typing_model(cls) or _subclasses_linked_veneer(cls) or cls in _NO_WIRE_TYPE_MODELS:
            continue
        wire_type = cls.__dict__.get('_wire_type')
        if wire_type is None:
            unlinked.append(f'{cls.__module__}.{cls.__qualname__}')
            continue
        if (
            not inspect.isclass(wire_type)
            or not issubclass(wire_type, BaseModel)
            or wire_type.__module__ != typing_mod.__name__
        ):
            bad_links.append(f'{cls.__name__}._wire_type = {wire_type!r}')
        if cls not in _NON_SUBCLASS_VENEERS or not _NON_SUBCLASS_VENEERS[cls].strip():
            undocumented.append(f'{cls.__module__}.{cls.__qualname__}')

    assert not unlinked, (
        f'Hand-written Genkit models must subclass a genkit._core._typing model or set `_wire_type`: {sorted(unlinked)}'
    )
    assert not bad_links, f'`_wire_type` must reference a BaseModel in genkit._core._typing: {sorted(bad_links)}'
    assert not undocumented, (
        'Non-subclassing veneers must be listed in _NON_SUBCLASS_VENEERS with a reason why they '
        f'cannot subclass their _typing twin: {sorted(undocumented)}'
    )


def test_no_raw_basemodel_shadows_typing_model() -> None:
    """A raw BaseModel subclass must not silently shadow a generated _typing model."""
    typing_names = {
        name
        for name, obj in inspect.getmembers(typing_mod, inspect.isclass)
        if obj.__module__ == typing_mod.__name__ and issubclass(obj, BaseModel)
    }
    _, raw_basemodels = _discover_pydantic_models()
    shadowed: list[str] = []
    for cls in raw_basemodels:
        for candidate in (cls.__name__, f'{cls.__name__}Data'):
            if candidate in typing_names:
                shadowed.append(f'{cls.__module__}.{cls.__qualname__} -> _typing.{candidate}')
    assert not shadowed, (
        f'Use GenkitModel and subclass _typing or declare _wire_type instead of a raw BaseModel: {sorted(shadowed)}'
    )


def test_non_subclass_veneers_list_is_exact() -> None:
    """Every entry in _NON_SUBCLASS_VENEERS must actually be a non-subclassing _wire_type model."""
    stale: list[str] = []
    for cls in _NON_SUBCLASS_VENEERS:
        if _subclasses_typing_model(cls):
            stale.append(f'{cls.__name__} already subclasses a _typing model')
        elif '_wire_type' not in cls.__dict__:
            stale.append(f'{cls.__name__} does not declare _wire_type')
    assert not stale, f'Remove stale entries from _NON_SUBCLASS_VENEERS: {stale}'


def test_no_wire_type_models_have_no_typing_twin() -> None:
    """If a model in _NO_WIRE_TYPE_MODELS is later generated into _typing, link it instead."""
    unexpected: list[str] = []
    for cls in _NO_WIRE_TYPE_MODELS:
        for candidate in (cls.__name__, f'{cls.__name__}Data'):
            if hasattr(typing_mod, candidate):
                unexpected.append(f'{cls.__name__} -> _typing.{candidate}')
    assert not unexpected, f'Remove from _NO_WIRE_TYPE_MODELS and link via _wire_type: {sorted(unexpected)}'


def test_linked_veneers_have_every_wire_field() -> None:
    """Each linked veneer accepts every field its generated _wire_type defines."""
    seen_wire_types: dict[type[BaseModel], str] = {}
    missing_by_class: dict[str, list[str]] = {}
    duplicates: list[str] = []

    genkit_models, _ = _discover_pydantic_models()
    for cls in genkit_models:
        wire_type = cls.__dict__.get('_wire_type')
        if wire_type is None:
            continue
        assert inspect.isclass(wire_type) and issubclass(wire_type, BaseModel)
        if wire_type in seen_wire_types:
            duplicates.append(f'{wire_type.__name__} linked by both {seen_wire_types[wire_type]} and {cls.__name__}')
        seen_wire_types[wire_type] = cls.__name__

        missing = sorted(_wire_field_names(wire_type) - set(cls.model_fields))
        if missing:
            missing_by_class[f'{cls.__name__} (wire: {wire_type.__name__})'] = missing

    assert not duplicates, f'Duplicate _wire_type links: {duplicates}'
    assert not missing_by_class, f'Veneer models missing generated wire fields: {missing_by_class}'
