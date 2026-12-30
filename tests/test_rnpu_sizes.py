"""
Tests that RNPU works with any number of activation and readout electrodes, and
that the 'vec' and 'for' forward passes give the same output layout:
(batch_size, node_no * readout_electrode_no), with columns grouped by node.
"""
import unittest
import warnings

import numpy as np
import torch

from brainspy.processors.processor import Processor
from brainspy.processors.rnpu import RNPU
from brainspy.processors import dnpu
from brainspy.processors.modules import bn, conv

ACTIVATION_NOS = [2, 3, 5, 8, 12, 16]
READOUT_NOS = [1, 2, 3]
NODE_NOS = [1, 2, 3]
BATCH = 5


def make_processor(activation_no, readout_no, plateau_length=1,
                   average_plateaus=True):
    configs = {
        "processor_type": "simulation",
        "electrode_effects": {"clipping_value": None},
        "driver": {},
        "waveform": {"plateau_length": plateau_length, "slope_length": 0},
    }
    info = {
        "model_structure": {
            "hidden_sizes": [16, 16],
            "D_in": activation_no,
            "D_out": readout_no,
            "activation": "relu",
        },
        "electrode_info": {
            "electrode_no": activation_no + readout_no,
            "activation_electrodes": {
                "electrode_no": activation_no,
                "voltage_ranges": np.array([[-1.0, 1.0]] * activation_no),
            },
            "output_electrodes": {
                "electrode_no": readout_no,
                "amplification": [1.0] * readout_no,
                "clipping_value": None,
            },
        },
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Processor(configs, info, average_plateaus=average_plateaus)


def input_indices(activation_no, node_no):
    # Use one data input electrode, plus a second one when the device has enough
    # electrodes to leave at least one control electrode.
    per_node = [0] if activation_no < 3 else [0, activation_no - 1]
    return [per_node] * node_no


class RNPUSizeTest(unittest.TestCase):
    def run_both(self, model, x):
        model.set_forward_pass("for")
        y_for = model(x)
        model.set_forward_pass("vec")
        y_vec = model(x)
        return y_for, y_vec

    def test_any_electrode_number(self):
        torch.manual_seed(0)
        for activation_no in ACTIVATION_NOS:
            for readout_no in READOUT_NOS:
                for node_no in NODE_NOS:
                    with self.subTest(activation_no=activation_no,
                                      readout_no=readout_no,
                                      node_no=node_no):
                        indices = input_indices(activation_no, node_no)
                        model = RNPU(make_processor(activation_no, readout_no),
                                     data_input_indices=indices)
                        x = torch.rand(BATCH, len(indices[0]) * node_no) * 0.5
                        y_for, y_vec = self.run_both(model, x)
                        expected = (BATCH, node_no * readout_no)
                        self.assertEqual(tuple(y_for.shape), expected)
                        self.assertEqual(tuple(y_vec.shape), expected)
                        self.assertTrue(torch.allclose(y_for, y_vec, atol=1e-5))

    def test_columns_grouped_by_node(self):
        torch.manual_seed(0)
        node_no, readout_no = 3, 2
        model = RNPU(make_processor(7, readout_no),
                     data_input_indices=input_indices(7, node_no))
        x = torch.rand(BATCH, 2 * node_no) * 0.5
        y = model(x)
        # Each node on its own must give the columns that output_index points to.
        for node in range(node_no):
            single = model.forward_single(
                x[:, 2 * node:2 * node + 2],
                model.control_voltages[node],
                model.data_input_indices[node],
                model.control_indices[node],
            )
            for output in range(readout_no):
                column = model.output_index(node, output)
                self.assertEqual(column, node * readout_no + output)
                self.assertTrue(
                    torch.allclose(y[:, column], single[:, output], atol=1e-5))
        # Reshaping gives (batch, node, readout electrode).
        self.assertTrue(
            torch.allclose(y.reshape(BATCH, node_no, readout_no)[:, 1, 0],
                           y[:, model.output_index(1, 0)]))
        with self.assertRaises(IndexError):
            model.output_index(node_no, 0)
        with self.assertRaises(IndexError):
            model.output_index(0, readout_no)
        self.assertEqual(model.get_readout_electrode_no(), readout_no)

    def test_hardware_layout(self):
        # Pretend the simulation processor is hardware, to check the reshape used
        # for hardware measurements, with and without plateau averaging.
        torch.manual_seed(0)
        for average_plateaus in (True, False):
            for readout_no in READOUT_NOS:
                for node_no in NODE_NOS:
                    with self.subTest(average_plateaus=average_plateaus,
                                      readout_no=readout_no, node_no=node_no):
                        processor = make_processor(
                            6, readout_no, plateau_length=4,
                            average_plateaus=average_plateaus)
                        model = RNPU(processor,
                                     data_input_indices=input_indices(6, node_no))
                        x = torch.rand(BATCH, 2 * node_no) * 0.5
                        model.set_forward_pass("for")
                        y_for = model(x)
                        processor.is_hardware = lambda: True
                        model.set_forward_pass("vec")
                        y_vec = model(x)
                        rows = BATCH if average_plateaus else BATCH * 4
                        self.assertEqual(tuple(y_vec.shape),
                                         (rows, node_no * readout_no))
                        self.assertTrue(torch.allclose(y_for, y_vec, atol=1e-5))


class AliasTest(unittest.TestCase):
    def test_dnpu_alias(self):
        processor = make_processor(7, 1)
        with self.assertWarns(FutureWarning):
            model = dnpu.DNPU(processor, data_input_indices=[[0, 1]])
        self.assertIsInstance(model, RNPU)

    def test_rnpu_does_not_warn(self):
        processor = make_processor(7, 1)
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            RNPU(processor, data_input_indices=[[0, 1]])

    def test_module_aliases(self):
        processor = make_processor(7, 1)
        with self.assertWarns(FutureWarning):
            model = bn.DNPUBatchNorm(processor, data_input_indices=[[0, 1]])
        self.assertIsInstance(model, bn.RNPUBatchNorm)
        with self.assertWarns(FutureWarning):
            model = conv.DNPUConv2d(processor, data_input_indices=[[0, 1], [2, 3]],
                                    in_channels=1, out_channels=1, kernel_size=2)
        self.assertIsInstance(model, conv.RNPUConv2d)


class ModuleOutputTest(unittest.TestCase):
    def test_modules_reject_several_readouts(self):
        processor = make_processor(7, 2)
        with self.assertRaises(NotImplementedError):
            bn.RNPUBatchNorm(processor, data_input_indices=[[0, 1]])
        with self.assertRaises(NotImplementedError):
            conv.RNPUConv2d(processor, data_input_indices=[[0, 1], [2, 3]],
                            in_channels=1, out_channels=1, kernel_size=2)


if __name__ == "__main__":
    unittest.main()
