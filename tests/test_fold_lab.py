import copy
import sys
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "conversion"))
from fold_lab import FoldLabError, fold_model


def _tensor(name, value):
    return numpy_helper.from_array(np.asarray(value, dtype=np.float32), name=name)


def _model(nodes, initializers, inputs, outputs, value_info=()):
    graph = helper.make_graph(nodes, "fold_lab_test", inputs, outputs,
                              initializer=initializers, value_info=list(value_info))
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = min(model.ir_version, 10)
    onnx.checker.check_model(model)
    return model


def _pair_nodes(source="X", mul_out="scaled", output="lab", scale=2.0, offset=1.0,
                mul_name="lab_mul", add_name="lab_add", scale_name="lab_scale",
                offset_name="lab_offset"):
    return [
        helper.make_node("Mul", [source, scale_name], [mul_out], name=mul_name),
        helper.make_node("Add", [mul_out, offset_name], [output], name=add_name),
    ], [_tensor(scale_name, scale), _tensor(offset_name, offset)]


def _run(model, values):
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return session.run(None, values)


class FoldLabTests(unittest.TestCase):
    def test_direct_1x1_fold_preserves_fp32_logits(self):
        pair_nodes, pair_inits = _pair_nodes()
        nodes = pair_nodes + [helper.make_node("Conv", ["lab", "W", "B"], ["logits"],
                                               name="classifier", kernel_shape=[1, 1])]
        model = _model(nodes, pair_inits + [
            _tensor("W", [[[ [1.0]], [[3.0]] ], [[[2.0]], [[-1.0]] ]]),
            _tensor("B", [1.0, -2.0]),
        ], [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2, 1, 1])],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2, 1, 1])])
        source = copy.deepcopy(model)
        values = {"X": np.asarray([[[[1.0]], [[2.0]]]], dtype=np.float32)}
        expected = _run(source, values)[0]

        converted, audit = fold_model(model, expected_lab=1)
        actual = _run(converted, values)[0]
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(audit["folded_into_conv"], 1)
        self.assertEqual(audit["depthwise_fallbacks"], 0)
        self.assertFalse(any(node.op_type in ("Mul", "Add") for node in converted.graph.node))
        self.assertEqual(numpy_helper.to_array(next(i for i in converted.graph.initializer if i.name == "W")).shape,
                         (2, 2, 1, 1))

    def test_concat_channel_slices_fold_independently(self):
        first, first_inits = _pair_nodes("X", "x_scaled", "x_lab", 2.0, 1.0,
                                         "mul_x", "add_x", "scale_x", "offset_x")
        second, second_inits = _pair_nodes("Y", "y_scaled", "y_lab", 4.0, -1.0,
                                           "mul_y", "add_y", "scale_y", "offset_y")
        nodes = first + second + [
            helper.make_node("Concat", ["x_lab", "y_lab"], ["joined"], axis=1),
            helper.make_node("Conv", ["joined", "W", "B"], ["logits"], kernel_shape=[1, 1]),
        ]
        model = _model(nodes, first_inits + second_inits + [
            _tensor("W", [[[[1.0]], [[2.0]]]]), _tensor("B", [3.0]),
        ], [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1, 1, 1]),
            helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1, 1, 1])],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1, 1, 1])])
        values = {"X": np.asarray([[[[2.0]]]], dtype=np.float32),
                  "Y": np.asarray([[[[3.0]]]], dtype=np.float32)}
        expected = _run(model, values)[0]

        converted, audit = fold_model(model, expected_lab=2)
        actual = _run(converted, values)[0]
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(audit["folded_into_conv"], 2)
        self.assertEqual([pair["channels"] for pair in audit["pairs"]], [[0], [1]])

    def test_unsupported_consumer_uses_depthwise_fallback(self):
        pair_nodes, pair_inits = _pair_nodes()
        nodes = pair_nodes + [helper.make_node("Relu", ["lab"], ["logits"])]
        model = _model(nodes, pair_inits,
                       [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2, 1, 2])],
                       [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2, 1, 2])])
        values = {"X": np.asarray([[[[-1.0, 0.5]], [[2.0, -2.0]]]], dtype=np.float32)}
        expected = _run(model, values)[0]

        converted, audit = fold_model(model, expected_lab=1)
        actual = _run(converted, values)[0]
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(audit["depthwise_fallbacks"], 1)
        fallback = next(node for node in converted.graph.node if node.name == "lab_add_lab_depthwise")
        self.assertEqual(fallback.op_type, "Conv")
        self.assertEqual(next(a.i for a in fallback.attribute if a.name == "group"), 2)

    def test_depthwise_only_leaves_standard_conv_for_fallback(self):
        pair_nodes, pair_inits = _pair_nodes()
        nodes = pair_nodes + [helper.make_node("Conv", ["lab", "W"], ["logits"],
                                               kernel_shape=[1, 1])]
        model = _model(nodes, pair_inits + [_tensor("W", [[[[1.0]], [[2.0]]]])],
                       [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2, 1, 1])],
                       [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1, 1, 1])])
        converted, audit = fold_model(model, expected_lab=1, strategy="depthwise-only")
        self.assertEqual(audit["folded_into_conv"], 0)
        self.assertEqual(audit["depthwise_fallbacks"], 1)
        self.assertTrue(any(node.op_type == "Conv" and node.input[0] == "X"
                            for node in converted.graph.node))

    def test_non_lab_graph_and_expected_zero_are_unchanged(self):
        nodes = [helper.make_node("Add", ["X", "bias"], ["logits"])]
        model = _model(nodes, [_tensor("bias", 1.0)],
                       [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1])],
                       [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1])])
        converted, audit = fold_model(model, expected_lab=0)
        self.assertEqual(converted.SerializeToString(), model.SerializeToString())
        self.assertFalse(audit["changed"])
        self.assertEqual(audit["selected_pairs"], 0)

    def test_shared_conv_weight_initializer_is_not_mutated(self):
        pair_nodes, pair_inits = _pair_nodes()
        nodes = pair_nodes + [
            helper.make_node("Conv", ["lab", "W"], ["folded_out"], kernel_shape=[1, 1], name="folded"),
            helper.make_node("Conv", ["X", "W"], ["plain_out"], kernel_shape=[1, 1], name="plain"),
        ]
        model = _model(nodes, pair_inits + [_tensor("W", [[[[1.0]], [[2.0]]]])],
                       [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2, 1, 1])],
                       [helper.make_tensor_value_info("folded_out", TensorProto.FLOAT, [1, 1, 1, 1]),
                        helper.make_tensor_value_info("plain_out", TensorProto.FLOAT, [1, 1, 1, 1])])
        values = {"X": np.asarray([[[[1.0]], [[2.0]]]], dtype=np.float32)}
        expected = _run(model, values)
        converted, audit = fold_model(model, expected_lab=1)
        actual = _run(converted, values)
        for got, want in zip(actual, expected):
            np.testing.assert_array_equal(got, want)
        convs = {node.name: node for node in converted.graph.node if node.op_type == "Conv"}
        self.assertNotEqual(convs["folded"].input[1], "W")
        self.assertEqual(convs["plain"].input[1], "W")
        self.assertEqual(audit["folded_into_conv"], 1)

    def test_repeated_concat_slot_falls_back_without_double_folding(self):
        pair_nodes, pair_inits = _pair_nodes()
        nodes = pair_nodes + [
            helper.make_node("Concat", ["lab", "lab"], ["joined"], axis=1),
            helper.make_node("Conv", ["joined", "W"], ["logits"], kernel_shape=[1, 1]),
        ]
        model = _model(nodes, pair_inits + [_tensor("W", [[[[1.0]], [[2.0]]]])],
                       [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1, 1, 1])],
                       [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1, 1, 1])])
        values = {"X": np.asarray([[[[2.0]]]], dtype=np.float32)}
        expected = _run(model, values)[0]
        converted, audit = fold_model(model, expected_lab=1)
        np.testing.assert_array_equal(_run(converted, values)[0], expected)
        self.assertEqual(audit["depthwise_fallbacks"], 1)

    def test_observable_lab_output_is_rejected(self):
        pair_nodes, pair_inits = _pair_nodes()
        model = _model(pair_nodes, pair_inits,
                       [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2, 1, 1])],
                       [helper.make_tensor_value_info("lab", TensorProto.FLOAT, [1, 2, 1, 1])])
        before = model.SerializeToString()
        with self.assertRaisesRegex(FoldLabError, "observable"):
            fold_model(model, expected_lab=1)
        self.assertEqual(model.SerializeToString(), before)

    def test_lab_scale_spec_must_match_uniquely_and_completely(self):
        pair_nodes, pair_inits = _pair_nodes()
        model = _model(pair_nodes + [helper.make_node("Relu", ["lab"], ["logits"])], pair_inits,
                       [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2, 1, 1])],
                       [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2, 1, 1])])
        with self.assertRaisesRegex(FoldLabError, "missing"):
            fold_model(model, expected_lab=1, lab_scales=[{"mul_node": "not_present"}])
        with self.assertRaisesRegex(FoldLabError, "does not account"):
            fold_model(model, expected_lab=1, lab_scales=[])
        converted, audit = fold_model(model, expected_lab=1,
                                      lab_scales=[{"mul_node": "lab_mul", "add_node": "lab_add",
                                                   "scale": 2.0, "offset": 1.0}])
        self.assertTrue(audit["changed"])

    def test_discovery_only_does_not_mutate_model(self):
        pair_nodes, pair_inits = _pair_nodes()
        model = _model(pair_nodes + [helper.make_node("Relu", ["lab"], ["logits"])], pair_inits,
                       [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2, 1, 1])],
                       [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2, 1, 1])])
        before = model.SerializeToString()
        discovered, audit = fold_model(model, discover_only=True)
        self.assertEqual(discovered.SerializeToString(), before)
        self.assertEqual(audit["selected_pairs"], 1)
        self.assertFalse(audit["changed"])

    def test_onnx_lab_metadata_selects_and_validates_pairs(self):
        pair_nodes, pair_inits = _pair_nodes()
        model = _model(pair_nodes + [helper.make_node("Relu", ["lab"], ["logits"])], pair_inits,
                       [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2, 1, 1])],
                       [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2, 1, 1])])
        prop = model.metadata_props.add()
        prop.key = "lab_pairs"
        prop.value = '[{"mul_node":"lab_mul","add_node":"lab_add","scale":2.0,"offset":1.0}]'
        converted, audit = fold_model(model, expected_lab=1)
        self.assertTrue(audit["metadata_specs"])
        self.assertTrue(audit["changed"])
        self.assertFalse(any(node.op_type in ("Mul", "Add") for node in converted.graph.node))

    def test_source_canonical_name_and_exported_physical_names_coexist(self):
        pair_nodes, pair_inits = _pair_nodes()
        model = _model(pair_nodes + [helper.make_node("Relu", ["lab"], ["logits"])], pair_inits,
                       [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2, 1, 1])],
                       [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2, 1, 1])])
        specs = [{"canonical_name": "stages.0.blocks.0.lab.scale",
                  "mul_scale_name": "lab_scale", "add_scale_name": "lab_offset"}]
        converted, audit = fold_model(model, expected_lab=1, lab_scales=specs)
        self.assertTrue(audit["changed"])
        self.assertEqual(audit["selected_pairs"], 1)


if __name__ == "__main__":
    unittest.main()
