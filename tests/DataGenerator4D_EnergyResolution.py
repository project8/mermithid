import unittest
import argparse
import sys

from morpho.utilities import morphologging

logger = morphologging.getLogger(__name__)

import matplotlib.pyplot as plt
import numpy as np

from mermithid.processors.DataGenerator4D import DataGenerator4D

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument(
    "--peak",
    type=float,
    default=18550.0,
    help="Peak energy for the monoenergetic source (eV)",
)
args, remaining_argv = parser.parse_known_args()

specGen_config = {
    # ROI configurations
    "ke_min": 18400,  # eV
    "ke_max": 18700,  # eV
    "ke_bins": 300,
    "theta_edges": np.concatenate([
        np.array([0.48, 0.483]) * np.pi,
        np.linspace(0.485, 0.515, 108 + 1) * np.pi,
        np.array([0.517, 0.52]) * np.pi,
    ]),
    "r_max": 0.007,  # m
    "r_bins": 1400,
    "phi_bins": 360,
    # Monoenergetic rate configurations
    "source_types": ["mono"],
    "mono_energy": args.peak,  # eV
    "mono_rate": 1,  # (1/s)
    "mono_binned_mode": False,
    # Spatial model configurations
    "spatial_binned_mode": True,
    "spatial_model": "uniform_cylinder",
    "uniform_cylinder_radius": 0.006,  # (m)
    # Cavity field configurations
    "cavity_field_option": "numeric",
    "cavity_field_map_path": "./DataGenerator4D_helpers/cavity_field_map/CCA_Trap_V45.npz",
    # Detection efficiency map
    "detection_efficiency_enabled": True,
    "detection_efficiency_path": "./DataGenerator4D_helpers/adil_resources/detection_efficiency_formatted.npy",
    "detection_efficiency_nan_fill_value": 0.0,
    # Energy error map
    "energy_error_enabled": True,
    "energy_error_map_path": "./DataGenerator4D_helpers/adil_resources/energy_error_map_formatted.npy",
    "energy_error_nan_fill_value": 0.0,
    # Operational metadata
    "channel_runtimes": [1000.0],  # s
}

specGen = DataGenerator4D("specGen")
specGen.Configure(specGen_config)
specGen.Run()
results = specGen.results

for key in results[0].keys():
    msg = f"{key:10s}: "
    msg += f"{results[0][key].shape} "

    logger.info(msg)

file_name = f"DataGenerator4D_EnergyResolution_{args.peak:.1f}.npz"

np.savez(file_name, **results[0])
