#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Conservatively fold scalar LAB affine pairs in an ONNX model.

A candidate is deliberately limited to a scalar Mul whose result has exactly
one scalar Add consumer.  With ``--expected-lab`` the discovered count must
match exactly; ``--lab-scales`` or LAB metadata can additionally identify and
validate the expected pairs.  Safe downstream folding is restricted to an
unpadded 1x1 Conv (groups=1 or groups=channels).  Unfoldable pairs are replaced
in place with an equivalent depthwise 1x1 Conv when the input is a statically
shaped NCHW tensor.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


class FoldLabError(ValueError):
    """Raised when the graph cannot be matched or transformed safely."""


@dataclass
class Pair:
    mul: onnx.NodeProto
    add: onnx.NodeProto
    source: str
    output: str
    multiplier: float
    offset: float
    mul_scalar_name: str
    add_scalar_name: str

    @property
    def key(self) -> str:
        return f"{self.mul.name or self.mul.output[0]}->{self.add.name or self.add.output[0]}"


@dataclass
class PairAction:
    pair: Pair
    kind: str
    conv: Optional[onnx.NodeProto] = None
    channels: Tuple[int, ...] = ()
    reason: str = ""


def _attrs(node: onnx.NodeProto) -> Dict[str, Any]:
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def _initializer_map(graph: onnx.GraphProto) -> Dict[str, onnx.TensorProto]:
    return {x.name: x for x in graph.initializer}


def _constant_map(graph: onnx.GraphProto) -> Dict[str, np.ndarray]:
    values: Dict[str, np.ndarray] = {
        name: numpy_helper.to_array(tensor) for name, tensor in _initializer_map(graph).items()
    }
    for node in graph.node:
        if node.op_type == "Constant" and len(node.output) == 1:
            for attr in node.attribute:
                if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
                    values[node.output[0]] = numpy_helper.to_array(attr.t)
                elif attr.name == "value_float":
                    values[node.output[0]] = np.asarray(attr.f, dtype=np.float32)
                elif attr.name == "value_int":
                    values[node.output[0]] = np.asarray(attr.i, dtype=np.int64)
    return values


def _scalar(values: Dict[str, np.ndarray], name: str) -> Optional[float]:
    value = values.get(name)
    if value is None or np.asarray(value).size != 1:
        return None
    try:
        result = float(np.asarray(value, dtype=np.float64).reshape(-1)[0])
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _is_scalar(values: Dict[str, np.ndarray], name: str) -> bool:
    return name in values and np.asarray(values[name]).size == 1


def _find_pairs(graph: onnx.GraphProto) -> Tuple[List[Pair], List[Dict[str, str]]]:
    values = _constant_map(graph)
    consumers: Dict[str, List[Tuple[onnx.NodeProto, int]]] = {}
    for node in graph.node:
        for slot, name in enumerate(node.input):
            consumers.setdefault(name, []).append((node, slot))

    pairs: List[Pair] = []
    ambiguous: List[Dict[str, str]] = []
    for mul in graph.node:
        if mul.op_type != "Mul" or len(mul.input) != 2 or len(mul.output) != 1:
            continue
        scalar_slots = [i for i, name in enumerate(mul.input) if _is_scalar(values, name)]
        if len(scalar_slots) != 1:
            # Two constants are constant arithmetic, not a runtime LAB affine.
            continue
        scalar_slot = scalar_slots[0]
        multiplier = _scalar(values, mul.input[scalar_slot])
        if multiplier is None:
            continue
        mul_out = mul.output[0]
        uses = consumers.get(mul_out, [])
        add_uses = [(node, slot) for node, slot in uses if node.op_type == "Add"]
        if len(uses) != 1 or len(add_uses) != 1:
            if add_uses:
                ambiguous.append({"mul": mul.name or mul_out,
                                  "reason": "Mul result has multiple consumers or Add consumers"})
            continue
        add, mul_slot = add_uses[0]
        if len(add.input) != 2 or len(add.output) != 1:
            continue
        if add.input[mul_slot] != mul_out:
            continue
        other_slot = 1 - mul_slot
        if not _is_scalar(values, add.input[other_slot]):
            continue
        offset = _scalar(values, add.input[other_slot])
        if offset is None:
            continue
        pairs.append(Pair(mul, add, mul.input[1 - scalar_slot], add.output[0],
                          multiplier, offset, mul.input[scalar_slot], add.input[other_slot]))
    return pairs, ambiguous


def _normalize_specs(parsed: Any) -> Optional[List[Any]]:
    """Normalize list or exporter-style mapping provenance to pair specs."""
    if isinstance(parsed, list):
        return parsed
    if not isinstance(parsed, dict):
        return None
    for key in ("pairs", "lab_pairs", "lab_scales", "lab_parameters", "parameters"):
        if key in parsed:
            nested = parsed[key]
            if key in {"pairs", "lab_pairs", "lab_scales"}:
                normalized = _normalize_specs(nested)
                if normalized is not None:
                    return normalized
            elif isinstance(nested, dict):
                parsed = nested
                break
    if not isinstance(parsed, dict):
        return None
    # Paddle export reports use {canonical_lab_name: [scale_name, bias_name]}.
    # Keep names as constraints; if ONNX uses different canonical names the
    # resulting missing match deliberately fails closed.
    result: List[Any] = []
    for canonical, value in parsed.items():
        if not isinstance(canonical, str):
            return None
        spec: Dict[str, Any] = {"canonical_name": canonical}
        if isinstance(value, dict):
            spec.update(value)
        elif isinstance(value, (list, tuple)):
            if len(value) != 2:
                return None
            if all(_finite_number(item) for item in value):
                spec.update({"scale": value[0], "offset": value[1]})
            elif all(isinstance(item, str) for item in value):
                spec.update({"mul_scale_name": value[0], "add_scale_name": value[1]})
            else:
                return None
        elif _finite_number(value):
            spec["scale"] = value
        else:
            return None
        result.append(spec)
    return result


def _metadata_pair_specs(model: onnx.ModelProto) -> Optional[List[Any]]:
    """Read explicit LAB pair specs from recognized ONNX metadata properties."""
    specs: List[Any] = []
    found = False
    for prop in model.metadata_props:
        key = prop.key.strip().lower().replace("-", "_")
        if key not in {"lab_pairs", "lab_scales", "lab_provenance", "lab_parameters"}:
            continue
        found = True
        try:
            parsed = json.loads(prop.value)
        except (TypeError, json.JSONDecodeError) as exc:
            raise FoldLabError(f"invalid ONNX metadata {prop.key!r}: expected JSON") from exc
        normalized = _normalize_specs(parsed)
        if normalized is None:
            raise FoldLabError(f"ONNX metadata {prop.key!r} has no usable LAB pair specs")
        specs.extend(normalized)
    return specs if found else None


def _load_specs(path: Optional[str]) -> Optional[List[Any]]:
    if path is None:
        return None
    try:
        with open(path, "r", encoding="utf-8") as stream:
            parsed = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise FoldLabError(f"cannot read --lab-scales JSON {path!r}: {exc}") from exc
    normalized = _normalize_specs(parsed)
    if normalized is None:
        raise FoldLabError("--lab-scales JSON must be a list or exporter-style LAB mapping")
    return normalized


def _spec_matches(spec: Any, pair: Pair) -> bool:
    """Match an explicit spec by node/tensor names and/or scalar values."""
    names = {pair.mul.name, pair.add.name, pair.mul_scalar_name, pair.add_scalar_name,
             *pair.mul.input, *pair.add.input, *pair.mul.output, *pair.add.output}
    names.discard("")
    if isinstance(spec, str):
        return spec in names
    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        return pair.multiplier == float(spec)
    if not isinstance(spec, dict):
        raise FoldLabError(f"unsupported LAB pair spec {spec!r}")

    def values(*keys: str) -> List[Any]:
        result: List[Any] = []
        for key in keys:
            if key in spec:
                value = spec[key]
                result.extend(value if isinstance(value, (list, tuple)) else [value])
        return result

    # canonical_name is provenance from the source framework and often has no
    # direct ONNX name after Paddle export. Prefer physical parameter aliases
    # when provided; require canonical names to match only when they are the
    # sole identifier in the spec.
    aliases = values("name", "canonical", "canonical_name", "tensor", "node", "aliases")
    mul_names = values("mul_node", "mul", "mul_output", "mul_tensor", "mul_name",
                       "mul_scale_name", "scale_name", "scale_tensor", "scale_initializer")
    add_names = values("add_node", "add", "add_output", "add_tensor", "add_name",
                       "add_scale_name", "offset_name", "bias_name", "bias_tensor")
    if aliases and not (mul_names or add_names or any(k in spec for k in ("scale", "mul_scale", "offset", "add_scale", "bias"))):
        if not any(isinstance(alias, str) and alias in names for alias in aliases):
            return False
    if mul_names and not any(isinstance(name, str) and
                             name in {pair.mul.name, pair.mul.output[0], pair.mul_scalar_name}
                             for name in mul_names):
        return False
    if add_names and not any(isinstance(name, str) and
                             name in {pair.add.name, pair.add.output[0], pair.add_scalar_name}
                             for name in add_names):
        return False
    scale = spec.get("mul_scale", spec.get("scale"))
    offset = spec.get("add_scale", spec.get("offset", spec.get("bias")))
    if scale is not None and (not _finite_number(scale) or pair.multiplier != float(scale)):
        return False
    if offset is not None and (not _finite_number(offset) or pair.offset != float(offset)):
        return False
    constrained = aliases or mul_names or add_names or scale is not None or offset is not None
    return bool(constrained)


def _finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _select_pairs(all_pairs: List[Pair], specs: Optional[List[Any]], expected: Optional[int]) -> List[Pair]:
    if specs is None:
        selected = list(all_pairs)
    else:
        selected = []
        used: set[int] = set()
        for spec in specs:
            matches = [i for i, pair in enumerate(all_pairs) if _spec_matches(spec, pair)]
            if len(matches) != 1:
                issue = "missing" if not matches else "ambiguous"
                raise FoldLabError(f"LAB pair spec {spec!r} is {issue}; expected exactly one structural Mul->Add pair")
            index = matches[0]
            if index in used:
                raise FoldLabError(f"LAB pair spec {spec!r} duplicates an already selected pair")
            used.add(index)
            selected.append(all_pairs[index])
        if len(used) != len(all_pairs):
            extras = [pair.key for i, pair in enumerate(all_pairs) if i not in used]
            raise FoldLabError("--lab-scales/metadata does not account for every structural scalar Mul->Add pair; "
                               f"unmatched pairs: {extras}")
    if expected is not None and len(selected) != expected:
        raise FoldLabError(f"expected exactly {expected} LAB scalar Mul->Add pairs, found {len(selected)}")
    return selected


def _shape_map(model: onnx.ModelProto) -> Dict[str, Tuple[Optional[int], ...]]:
    shapes: Dict[str, Tuple[Optional[int], ...]] = {}

    def add_value(value: onnx.ValueInfoProto) -> None:
        if not value.type.HasField("tensor_type"):
            return
        tensor_type = value.type.tensor_type
        if not tensor_type.HasField("shape"):
            return
        dims: List[Optional[int]] = []
        for dim in tensor_type.shape.dim:
            dims.append(dim.dim_value if dim.HasField("dim_value") else None)
        shapes[value.name] = tuple(dims)

    for value in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output):
        add_value(value)
    try:
        inferred = onnx.shape_inference.infer_shapes(model, strict_mode=False, data_prop=True)
        for value in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
            add_value(value)
    except (onnx.shape_inference.InferenceError, RuntimeError, ValueError, TypeError):
        pass
    return shapes


def _graph_outputs(graph: onnx.GraphProto) -> set[str]:
    return {value.name for value in graph.output}


def _element_type_map(model: onnx.ModelProto) -> Dict[str, int]:
    result: Dict[str, int] = {}

    def add_value(value: onnx.ValueInfoProto) -> None:
        if value.type.HasField("tensor_type"):
            result[value.name] = value.type.tensor_type.elem_type

    for value in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output):
        add_value(value)
    try:
        inferred = onnx.shape_inference.infer_shapes(model, strict_mode=False, data_prop=True)
        for value in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
            add_value(value)
    except (onnx.shape_inference.InferenceError, RuntimeError, ValueError, TypeError):
        pass
    return result


def _conv_inputs_for_pair(pair: Pair, graph: onnx.GraphProto,
                          consumers: Dict[str, List[Tuple[onnx.NodeProto, int]]],
                          shapes: Dict[str, Tuple[Optional[int], ...]],
                          outputs: set[str]) -> Optional[Tuple[onnx.NodeProto, Tuple[int, ...]]]:
    """Return one directly or Concat-routed 1x1 Conv and affected channel slots."""
    uses = consumers.get(pair.output, [])
    if pair.output in outputs or len(uses) != 1:
        return None
    first, first_slot = uses[0]
    if first.op_type == "Conv":
        return (first, ()) if first_slot == 0 else None
    if first.op_type != "Concat" or first_slot < 0 or first.output[0] in outputs:
        return None
    concat_attrs = _attrs(first)
    axis = int(concat_attrs.get("axis", 0))
    input_shape = shapes.get(pair.output)
    concat_shape = shapes.get(first.output[0])
    if (input_shape is None or concat_shape is None or len(input_shape) != 4 or
            len(concat_shape) != 4 or axis not in (1, -3)):
        return None
    channels = concat_shape[1]
    if channels is None or channels <= 0:
        return None
    start = 0
    slots: List[int] = []
    for index, input_name in enumerate(first.input):
        shape = shapes.get(input_name)
        if shape is None or len(shape) != 4 or shape[1] is None:
            return None
        width = int(shape[1])
        if index == first_slot:
            slots.extend(range(start, start + width))
        start += width
    if start != channels or not slots or len(set(slots)) != len(slots):
        return None
    concat_uses = consumers.get(first.output[0], [])
    if len(concat_uses) != 1:
        return None
    conv, conv_slot = concat_uses[0]
    if conv.op_type != "Conv" or conv_slot != 0:
        return None
    return conv, tuple(slots)


def _conv_eligible(conv: onnx.NodeProto, graph: onnx.GraphProto, strategy: str,
                   shapes: Dict[str, Tuple[Optional[int], ...]],
                   element_types: Dict[str, int],
                   affected: Sequence[int]) -> Tuple[bool, str, Tuple[int, ...]]:
    if len(conv.input) < 2 or len(conv.output) != 1:
        return False, "Conv lacks a weight or output", ()
    if element_types.get(conv.input[0]) != TensorProto.FLOAT:
        return False, "safe absorption is limited to FP32 Conv inputs", ()
    attrs = _attrs(conv)
    if attrs.get("auto_pad", b"NOTSET") not in (b"NOTSET", "NOTSET", b"", ""):
        return False, "Conv auto_pad is not explicitly NOTSET", ()
    pads = tuple(int(x) for x in attrs.get("pads", [0, 0, 0, 0]))
    if any(pads):
        return False, "Conv has non-zero padding", ()
    weights = _initializer_map(graph).get(conv.input[1])
    if weights is None:
        return False, "Conv weights are not an initializer", ()
    weight = numpy_helper.to_array(weights)
    if weight.ndim != 4 or tuple(weight.shape[2:]) != (1, 1):
        return False, "Conv is not a standard 1x1 convolution", ()
    groups = int(attrs.get("group", 1))
    out_channels, in_per_group = int(weight.shape[0]), int(weight.shape[1])
    in_shape = shapes.get(conv.input[0])
    if in_shape is None or len(in_shape) != 4 or in_shape[1] is None:
        return False, "Conv input channel count is not statically known NCHW", ()
    in_channels = int(in_shape[1])
    if groups <= 0 or in_channels % groups or out_channels % groups:
        return False, "Conv group/channel dimensions are inconsistent", ()
    if in_per_group != in_channels // groups:
        return False, "Conv weight and input channel dimensions disagree", ()
    if groups not in (1, in_channels):
        return False, "only groups=1 and depthwise groups=channels are supported", ()
    if strategy == "depthwise-only":
        return False, "depthwise-only strategy emits standalone group=C fallback Conv", ()
    if affected:
        channels = tuple(int(i) for i in affected)
    else:
        channels = tuple(range(in_channels))
    if not channels or any(ch < 0 or ch >= in_channels for ch in channels):
        return False, "affected Concat channel slice is outside Conv input", ()
    if groups != 1 and any(ch // (in_channels // groups) != (channels[0] // (in_channels // groups)) for ch in channels):
        # A routed slice may cross groups, but the groupwise formula below can
        # handle it; retain only depthwise as the supported grouped case.
        if groups != in_channels:
            return False, "affected channels cross unsupported Conv groups", ()
    if groups == in_channels and out_channels != in_channels:
        return False, "depthwise Conv output channels differ from input channels", ()
    return True, "", channels


def _add_initializer(graph: onnx.GraphProto, base: str, value: np.ndarray) -> str:
    names = {tensor.name for tensor in graph.initializer}
    names.update(node.output[0] for node in graph.node if node.output)
    name = base
    serial = 1
    while name in names:
        name = f"{base}_{serial}"
        serial += 1
    graph.initializer.append(numpy_helper.from_array(np.asarray(value), name=name))
    return name


def _apply_conv_folds(model: onnx.ModelProto, folded: List[PairAction]) -> None:
    graph = model.graph
    # Group by node outputs: protobuf repeated-field wrappers are not guaranteed
    # to retain Python object identity across iterations.
    by_index: Dict[int, List[PairAction]] = {}
    for action in folded:
        assert action.conv is not None
        idx = next(i for i, node in enumerate(graph.node) if tuple(node.output) == tuple(action.conv.output))
        by_index.setdefault(idx, []).append(action)

    for _, actions in sorted(by_index.items()):
        conv = actions[0].conv
        assert conv is not None
        init = _initializer_map(graph)
        weight_tensor = init[conv.input[1]]
        weight = numpy_helper.to_array(weight_tensor).astype(np.float64)
        groups = int(_attrs(conv).get("group", 1))
        out_channels, in_per_group = weight.shape[:2]
        in_channels = in_per_group * groups
        if len(conv.input) >= 3 and conv.input[2]:
            old_bias = init.get(conv.input[2])
            if old_bias is None:
                raise FoldLabError(f"Conv {conv.name or conv.output[0]} has a non-initializer bias")
            bias = numpy_helper.to_array(old_bias).astype(np.float64).copy()
        else:
            bias = np.zeros(out_channels, dtype=np.float64)
        if bias.shape != (out_channels,):
            raise FoldLabError(f"Conv {conv.name or conv.output[0]} bias shape is invalid")

        occupied: set[int] = set()
        for action in actions:
            pair = action.pair
            for channel in action.channels:
                if channel in occupied:
                    raise FoldLabError(f"multiple LAB pairs target Conv channel {channel}; refusing repeated slots")
                occupied.add(channel)
                if groups == 1:
                    # y_o = sum_i W_oi (x_i*m + a) + b_o
                    old_column = weight[:, channel, 0, 0].copy()
                    bias += old_column * np.float64(pair.offset)
                    weight[:, channel, 0, 0] = old_column * np.float64(pair.multiplier)
                else:  # group=C, so each output has exactly one matching input.
                    old_value = weight[channel, 0, 0, 0]
                    bias[channel] += old_value * np.float64(pair.offset)
                    weight[channel, 0, 0, 0] = old_value * np.float64(pair.multiplier)
        if not np.all(np.isfinite(weight)) or not np.all(np.isfinite(bias)):
            raise FoldLabError(f"folding into Conv {conv.name or conv.output[0]} produced non-finite values")
        # Keep the original initializer untouched (it may be shared); each
        # rewritten Conv receives unique, newly named tensors.
        weight_dtype = weight_tensor.data_type
        if weight_dtype not in (TensorProto.FLOAT, TensorProto.DOUBLE):
            raise FoldLabError("only FP32/FP64 Conv weights can be folded")
        np_dtype = np.float32 if weight_dtype == TensorProto.FLOAT else np.float64
        cast_weight = weight.astype(np_dtype)
        cast_bias = bias.astype(np_dtype)
        if not np.all(np.isfinite(cast_weight)) or not np.all(np.isfinite(cast_bias)):
            raise FoldLabError(f"folding into Conv {conv.name or conv.output[0]} overflows its weight dtype")
        conv.input[1] = _add_initializer(graph, f"{weight_tensor.name}_labfold", cast_weight)
        if len(conv.input) >= 3:
            if conv.input[2]:
                bias_name = conv.input[2]
                bias_dtype = init[bias_name].data_type
                if bias_dtype not in (TensorProto.FLOAT, TensorProto.DOUBLE):
                    raise FoldLabError("only FP32/FP64 Conv biases can be folded")
                bias = bias.astype(np.float32 if bias_dtype == TensorProto.FLOAT else np.float64)
                if not np.all(np.isfinite(bias)):
                    raise FoldLabError("folded Conv bias overflows its dtype")
                conv.input[2] = _add_initializer(graph, f"{bias_name}_labfold", bias)
            else:
                conv.input[2] = _add_initializer(graph, f"{conv.name or conv.output[0]}_labfold_bias", cast_bias)
        else:
            conv.input.append(_add_initializer(graph, f"{conv.name or conv.output[0]}_labfold_bias", cast_bias))


def _fallback_action(pair: Pair, shapes: Dict[str, Tuple[Optional[int], ...]],
                     element_types: Dict[str, int], outputs: set[str]) -> PairAction:
    if pair.output in outputs or pair.mul.output[0] in outputs:
        return PairAction(pair, "unchanged", reason="Mul/Add output is observable as a graph output")
    if element_types.get(pair.source) != TensorProto.FLOAT:
        return PairAction(pair, "unchanged", reason="fallback is limited to FP32 tensors")
    shape = shapes.get(pair.source)
    if shape is None or len(shape) != 4 or shape[1] is None or shape[1] <= 0:
        return PairAction(pair, "unchanged", reason="fallback requires statically shaped NCHW input")
    channels = int(shape[1])
    return PairAction(pair, "depthwise-fallback", channels=tuple(range(channels)),
                      reason="no provably safe downstream Conv absorption")


def _remove_folded_pairs(model: onnx.ModelProto, actions: List[PairAction]) -> None:
    folded = [action for action in actions if action.kind == "conv-fold"]
    if not folded:
        return
    graph = model.graph
    consumers = _consumers(graph)
    removed_outputs = set()
    for action in folded:
        pair = action.pair
        uses = consumers.get(pair.output, [])
        if len(uses) != 1:
            raise FoldLabError(f"LAB output fanout changed while folding {pair.key}")
        downstream, slot = uses[0]
        if downstream.op_type == "Conv":
            if slot != 0:
                raise FoldLabError(f"LAB output is used in an unsupported Conv slot for {pair.key}")
        elif downstream.op_type != "Concat":
            raise FoldLabError(f"LAB output no longer reaches its validated Concat for {pair.key}")
        downstream.input[slot] = pair.source
        removed_outputs.add(pair.mul.output[0])
        removed_outputs.add(pair.output)
    remaining = [node for node in graph.node if not any(out in removed_outputs for out in node.output)]
    del graph.node[:]
    graph.node.extend(remaining)


def _replace_fallbacks(model: onnx.ModelProto, actions: List[PairAction],
                       shapes: Dict[str, Tuple[Optional[int], ...]]) -> None:
    fallback_actions = [action for action in actions if action.kind == "depthwise-fallback"]
    if not fallback_actions:
        return
    graph = model.graph
    replacement: Dict[str, onnx.NodeProto] = {}
    removed_outputs = set()
    for action in fallback_actions:
        pair = action.pair
        channels = len(action.channels)
        weight = np.full((channels, 1, 1, 1), pair.multiplier, dtype=np.float32)
        bias = np.full((channels,), pair.offset, dtype=np.float32)
        if not np.all(np.isfinite(weight)) or not np.all(np.isfinite(bias)):
            raise FoldLabError(f"fallback for {pair.key} has non-finite FP32 constants")
        wname = _add_initializer(graph, f"{pair.add.name or pair.output}_lab_dw_weight", weight)
        bname = _add_initializer(graph, f"{pair.add.name or pair.output}_lab_dw_bias", bias)
        node = helper.make_node("Conv", [pair.source, wname, bname], [pair.output],
                                name=(pair.add.name or pair.output) + "_lab_depthwise",
                                group=channels, kernel_shape=[1, 1], pads=[0, 0, 0, 0])
        replacement[pair.output] = node
        removed_outputs.add(pair.mul.output[0])
        removed_outputs.add(pair.output)
    updated = []
    for node in graph.node:
        output_key = node.output[0] if len(node.output) == 1 else None
        if output_key in replacement:
            updated.append(replacement[output_key])
        elif any(out in removed_outputs for out in node.output):
            continue
        else:
            updated.append(node)
    del graph.node[:]
    graph.node.extend(updated)


def _consumers(graph: onnx.GraphProto) -> Dict[str, List[Tuple[onnx.NodeProto, int]]]:
    result: Dict[str, List[Tuple[onnx.NodeProto, int]]] = {}
    for node in graph.node:
        for slot, name in enumerate(node.input):
            result.setdefault(name, []).append((node, slot))
    return result


def fold_model(model: onnx.ModelProto, expected_lab: Optional[int] = None,
               lab_scales: Optional[List[Any]] = None, strategy: str = "safe",
               discover_only: bool = False) -> Tuple[onnx.ModelProto, Dict[str, Any]]:
    """Discover and optionally fold LAB pairs; returns a new model and audit."""
    if strategy not in ("safe", "depthwise-only"):
        raise FoldLabError("strategy must be 'safe' or 'depthwise-only'")
    if expected_lab is not None and expected_lab < 0:
        raise FoldLabError("--expected-lab must be non-negative")
    original = copy.deepcopy(model)
    all_pairs, ambiguous = _find_pairs(original.graph)
    metadata_specs = _metadata_pair_specs(original)
    if lab_scales is not None and metadata_specs is not None:
        raise FoldLabError("both --lab-scales and LAB metadata are present; refusing ambiguous provenance")
    specs = lab_scales if lab_scales is not None else metadata_specs
    if not discover_only and expected_lab is None and specs is None and all_pairs:
        raise FoldLabError("--expected-lab is required for a mutating fold unless LAB provenance is supplied")
    selected = _select_pairs(all_pairs, specs, expected_lab)
    audit: Dict[str, Any] = {
        "expected_lab": expected_lab,
        "discovered_structural_pairs": len(all_pairs),
        "selected_pairs": len(selected),
        "strategy": strategy,
        "metadata_specs": metadata_specs is not None,
        "explicit_lab_scales": lab_scales is not None,
        "ambiguous_candidates": ambiguous,
        "pairs": [],
        "changed": False,
    }
    for pair in selected:
        audit["pairs"].append({"mul_node": pair.mul.name, "mul_output": pair.mul.output[0],
                               "add_node": pair.add.name, "output": pair.output,
                               "multiplier": pair.multiplier, "offset": pair.offset,
                               "action": "discovered"})
    if discover_only or not selected:
        return original, audit

    graph = original.graph
    outputs = _graph_outputs(graph)
    shapes = _shape_map(original)
    element_types = _element_type_map(original)
    consumers = _consumers(graph)
    actions: List[PairAction] = []
    claimed: Dict[Tuple[int, int], Pair] = {}
    for pair in selected:
        if pair.mul.output[0] in outputs or pair.output in outputs:
            action = PairAction(pair, "unchanged", reason="Mul/Add output is observable as a graph output")
            actions.append(action)
            continue
        target = _conv_inputs_for_pair(pair, graph, consumers, shapes, outputs)
        if target is not None:
            conv, affected = target
            ok, reason, channels = _conv_eligible(conv, graph, strategy, shapes, element_types, affected)
            if ok:
                node_index = next(i for i, node in enumerate(graph.node) if node is conv)
                for channel in channels:
                    key = (node_index, channel)
                    if key in claimed:
                        ok, reason = False, "another LAB pair targets the same Conv input slot"
                        break
                if ok:
                    for channel in channels:
                        claimed[(node_index, channel)] = pair
                    actions.append(PairAction(pair, "conv-fold", conv, channels))
                    continue
        else:
            reason = "LAB output does not have one exclusive direct/Concat Conv path"
        action = _fallback_action(pair, shapes, element_types, outputs)
        if action.kind == "unchanged":
            action.reason = reason + "; " + action.reason
        else:
            action.reason = reason
        actions.append(action)

    for action, record in zip(actions, audit["pairs"]):
        record["action"] = action.kind
        record["reason"] = action.reason
        if action.conv is not None:
            record["conv"] = action.conv.name or action.conv.output[0]
            record["channels"] = list(action.channels)
    if any(action.kind == "unchanged" for action in actions):
        reasons = [f"{a.pair.key}: {a.reason}" for a in actions if a.kind == "unchanged"]
        raise FoldLabError("cannot safely rewrite every selected LAB pair: " + "; ".join(reasons))

    # Apply to a private copy only after every pair has a validated action.
    _apply_conv_folds(original, [a for a in actions if a.kind == "conv-fold"])
    _remove_folded_pairs(original, actions)
    _replace_fallbacks(original, actions, shapes)
    try:
        onnx.checker.check_model(original)
    except (onnx.checker.ValidationError, ValueError, TypeError, RuntimeError) as exc:
        raise FoldLabError(f"rewritten ONNX model failed validation: {exc}") from exc
    audit["changed"] = True
    audit["folded_into_conv"] = sum(a.kind == "conv-fold" for a in actions)
    audit["depthwise_fallbacks"] = sum(a.kind == "depthwise-fallback" for a in actions)
    return original, audit


def _write_audit(path: Optional[str], audit: Dict[str, Any]) -> None:
    text = json.dumps(audit, indent=2, sort_keys=True) + "\n"
    if path:
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(text)
    else:
        print(text, end="")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="input ONNX model")
    parser.add_argument("destination", nargs="?", help="output ONNX model; omitted for --discover-only")
    parser.add_argument("--expected-lab", type=int,
                        help="require exactly N structurally matched scalar Mul->Add pairs")
    parser.add_argument("--lab-scales", help="JSON LAB pair provenance/specification file")
    parser.add_argument("--audit", help="write discovery/folding audit JSON to this path (stdout if omitted)")
    parser.add_argument("--discover-only", action="store_true", help="inspect candidates without changing/saving the model")
    strategy = parser.add_mutually_exclusive_group()
    strategy.add_argument("--strategy", choices=("safe", "depthwise-only"), default="safe",
                          help="safe absorbs into supported 1x1 Conv; depthwise-only emits group=C fallback Conv")
    strategy.add_argument("--depthwise-only", dest="strategy", action="store_const", const="depthwise-only",
                          help="alias for --strategy depthwise-only")
    strategy.add_argument("--safe-folding", dest="strategy", action="store_const", const="safe",
                          help="alias for --strategy safe")
    args = parser.parse_args(argv)

    if not args.discover_only and not args.destination:
        parser.error("DESTINATION is required unless --discover-only is specified")
    if args.discover_only and args.destination:
        parser.error("DESTINATION must be omitted with --discover-only")
    if args.expected_lab is None and not args.discover_only:
        parser.error("--expected-lab is required when writing a converted model")
    try:
        model = onnx.load(args.source)
        specs = _load_specs(args.lab_scales)
        converted, audit = fold_model(model, args.expected_lab, specs, args.strategy, args.discover_only)
        _write_audit(args.audit, audit)
        if not args.discover_only:
            onnx.save(converted, args.destination)
        return 0
    except (OSError, FoldLabError, onnx.checker.ValidationError,
            onnx.shape_inference.InferenceError, RuntimeError, ValueError, TypeError) as exc:
        print(f"fold_lab: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
