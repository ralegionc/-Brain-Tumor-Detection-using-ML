"""nnU-Net trainers for rounds 9 and 10, copied into nnunetv2/training/nnUNetTrainer/ by the notebooks
(with gated_unet3d.py beside them).

nnUNetTrainer_BTA (round 9 arm N, round 10 N1 and N2): a fixed number of epochs (BTA_EPOCHS, 100),
a checkpoint every 5 epochs, no fold validation at the end (the test sets are scored separately).
nnUNetTrainer_BTAG (round 10 arm NG): the same with an attention gate on every skip connection.
"""
import os

from nnunetv2.training.nnUNetTrainer.gated_unet3d import add_gates
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_BTA(nnUNetTrainer):
    # nnU-Net records its constructor's arguments by name, so __init__ is left alone; the epoch count
    # is set before initialize() builds the learning-rate schedule from it
    def initialize(self):
        self.num_epochs = int(os.environ.get("BTA_EPOCHS", "100"))
        self.save_every = 5
        super().initialize()

    def perform_actual_validation(self, save_probabilities=False):
        self.print_to_log_file("fold validation skipped")


class nnUNetTrainer_BTAG(nnUNetTrainer_BTA):
    # nnunetv2 2.8 inspects this signature for 'plans_manager' (training and inference alike) to pick
    # the argument list, so it must be spelled out rather than taken as *args
    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=True):
        return add_gates(nnUNetTrainer.build_network_architecture(
            plans_manager, configuration_manager, num_input_channels, num_output_channels,
            enable_deep_supervision))
