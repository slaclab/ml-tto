from unittest.mock import create_autospec, patch, Mock, MagicMock
import os
import matplotlib.pyplot as plt

import numpy as np
import pytest
import torch
from cheetah import Segment, Quadrupole, Drift, ParameterBeam

from cheetah.accelerator import screen
from slac_devices.magnet import Magnet, MagnetMetadata
from slac_devices.screen import Screen
from slac_measurements.image.processing import ImageProcessor
from slac_devices.bpm import BPM
from slac_devices.reader import create_device
from slac_model.virtual_accelerator.device_backend import lume_device
from ml_tto.io import H5Saver
from slac_measurements.emittance_measurement import (
    QuadScanEmittanceResult,
)
from slac_db.device import build_device
from ml_tto.automatic_emittance.automatic_emittance import (
    MLQuadScanEmittance,
)
from slac_measurements.screen_profile import (
    ScreenBeamProfileMeasurement,
    ScreenBeamProfileMeasurementResult,
)
from slac_measurements.image.fit import ImageProjectionFit
from ml_tto.automatic_emittance.plotting import plot_emittance_measurement
from ml_tto.automatic_emittance.transmission import TransmissionMeasurement
from ml_tto.automatic_emittance.utils import quad_scan_result_from_dict

from slac_model.models.cu import get_cu_hxr_cheetah_va


TEST_FILE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOT_EMITTANCE_FIXTURE = os.path.join(
    TEST_FILE_DIR, "fixtures", "test_plot_emittance_measurement_data.npz"
)
H5_FIXTURE = os.path.join(TEST_FILE_DIR, "fixtures", "test_emittance_result.h5")

    
class MockBeamline:
    def __init__(self, initial_beam: ParameterBeam):
        """create mock beamline, powered by cheetah"""
        self.beamline = Segment(
            [
                Quadrupole(name="Q0", length=torch.tensor(0.1)),
                Drift(length=torch.tensor(1.0)),
            ]
        )

        # set random seed for reproducibility of the mock beamsize measurements
        np.random.seed(0)

        self.magnet = MagicMock(spec=Magnet)

        # add a property to the magnet to control the quad strength
        type(self.magnet).bctrl = property(self.get_bctrl, self.set_bctrl)
        type(self.magnet).bact = property(self.get_bact)

        self.magnet.metadata = MagnetMetadata(
            area="test", beam_path=["test"], sum_l_meters=None, l_eff=0.1
        )
        self.magnet.name = "Q0"

        self.screen_resolution = 10.0  # resolution of the screen in um / px
        self.beamsize_measurement = MagicMock(spec=ScreenBeamProfileMeasurement)
        self.beamsize_measurement.beam_profile_device = MagicMock(spec=Screen)
        self.beamsize_measurement.beam_profile_device.name = "TestScreen"
        self.beamsize_measurement.beam_profile_device.resolution = (
            self.screen_resolution
        )
        self.beamsize_measurement.image_processor = MagicMock()
        self.beamsize_measurement.beam_fit = ImageProjectionFit()
        self.beamsize_measurement.measure = MagicMock(
            side_effect=self.get_beamsize_measurement
        )

        self.initial_beam = initial_beam

    def get_bctrl(self, *args):
        return self.beamline.Q0.k1.numpy()

    def get_bact(self, *args):
        return self.beamline.Q0.k1.numpy()

    def set_bctrl(self, *args):
        # NOTE: this is a bit of a hack since the first argument is the MagicMock object
        self.beamline.Q0.k1 = torch.tensor(args[1])

    def get_beamsize_measurement(self, *args):
        """define a mock beamsize measurement for the
        ScreenBeamProfileMeasurement -- returns image fit result in microns"""
        outgoing_beam = self.beamline.track(self.initial_beam)

        # return beam sizes in microns
        sigma_x = (
            outgoing_beam.sigma_x.reshape(1) * 1e6
        )
        sigma_y = (
            outgoing_beam.sigma_y.reshape(1) * 1e6
        )

        result = MagicMock(ScreenBeamProfileMeasurementResult)
        result.rms_sizes_all = np.stack([sigma_x, sigma_y]).T
        result.rms_sizes = np.stack([sigma_x, sigma_y]).T.flatten()
        result.centroids = 1000.0 * np.ones((1, 2))
        result.signal_to_noise_ratios = np.ones(2) * 10.0

        # simulate the beam losing intensity on the edges
        intensity = 10 ** (6.0 - 0.5 * np.abs(self.beamline.Q0.k1.numpy()))
        # intensity = 1e6

        result.total_intensities = np.ones(1) * intensity
        result.metadata = MagicMock()
        result.metadata.image_processor = MagicMock()

        return result

@pytest.mark.skipif(
    not os.environ.get("LCLS_LATTICE"), reason="LCLS_LATTICE not set"
)
class TestAutomaticEmittanceVA:
    @pytest.mark.parametrize("n_shots, use_design_twiss", [(1, False), (5, True)])
    def test_auto_emit_scan_virtual_accelerator(self, n_shots, use_design_twiss):
        """
        Run the automatic emittance scan end to end against the Cheetah virtual
        accelerator (QE04 scanned onto OTR2) and compare with the simulated beam.
        """
        # seed the beam sampling so the scan is reproducible
        torch.manual_seed(0)
        cheetah_va = get_cu_hxr_cheetah_va(start_element="QE01", end_element="OTR2")
        magnet = lume_device(create_device("QE04"), cheetah_va)
        screen = lume_device(create_device("OTR2"), cheetah_va)
        meas = ScreenBeamProfileMeasurement(beam_profile_device=screen, n_shots=n_shots)

        simulator = cheetah_va.simulator
        energy = float(simulator.energies["qe04"])

        # transport from the exit of QE04 to OTR2; Segment.first_order_transfer_map
        # returns None for this slice (screens aren't skippable), so chain the elements
        species = simulator.beam_distribution.species
        R = torch.eye(7)
        for element in simulator.segment.subcell(
            start="qe04", end="otr2", include_start=False
        ).elements:
            R = element.first_order_transfer_map(torch.tensor(energy), species) @ R
        R = R.detach().numpy()
        rmat = np.stack([R[0:2, 0:2], R[2:4, 2:4]])

        # use the simulated twiss at OTR2 for the starting quad setting as the design
        if use_design_twiss:
            beam_at_screen = simulator.track()
            design_twiss = {
                "beta_x": float(beam_at_screen.beta_x),
                "alpha_x": float(beam_at_screen.alpha_x),
                "beta_y": float(beam_at_screen.beta_y),
                "alpha_y": float(beam_at_screen.alpha_y),
            }
        else:
            design_twiss = None

        initial_bctrl = magnet.bctrl
        quad_scan = MLQuadScanEmittance(
            energy=energy,
            magnet=magnet,
            beamsize_measurement=meas,
            rmat=rmat,
            design_twiss=design_twiss,
            # BCTRL (kG-m): both waists sit near -0.3; past this range the beam
            # overfills OTR2 in y and the clipped image underestimates its size
            max_scan_range=[-1.0, 0.4],
            # beams are mm-scale here, so the default 100 um cutoff crops the scan to the waist
            min_beamsize_cutoff=2000,
            n_initial_points=3,
            n_iterations=3,
            wait_time=1e-3,
        )
        result = quad_scan.measure()

        # check against the emittance of the simulated beam (geometric in mm-mrad)
        beam = simulator.beam_distribution
        assert np.allclose(
            np.ravel(result.geometric_emittance),
            [float(beam.emittance_x) * 1e6, float(beam.emittance_y) * 1e6],
            rtol=1.5e-1,
        )
        assert np.allclose(
            np.ravel(result.emittance),
            [float(beam.normalized_emittance_x) * 1e6, float(beam.normalized_emittance_y) * 1e6],
            rtol=1.5e-1,
        )

        if use_design_twiss:
            assert result.bmag is not None
            assert np.all(np.isfinite(result.bmag))
        else:
            assert result.bmag is None

        # make sure that we return the initial quadrupole setting at the end
        assert np.isclose(magnet.bctrl, initial_bctrl, atol=1e-3)


class TestAutomaticEmittance:
    @pytest.mark.parametrize("n_shots, use_design_twiss", [(1, False), (5, True)])
    def test_automatic_emit_scan_with_mocked_beamsize_measurement(self, n_shots, use_design_twiss):
        """
        Test to verify correct emittance calculation based on data generated from a
        basic cheetah simulation of a quad and drift element
        """
        rmat = np.array([[[1, 1.0], [0, 1]], [[1, 1.0], [0, 1]]])
        design_twiss = {
            "beta_x": 0.2452,
            "alpha_x": -0.1726,
            "beta_y": 0.5323,
            "alpha_y": -1.0615,
        }
        if use_design_twiss:
            design_twiss_ele = design_twiss
        else:
            design_twiss_ele = None


        initial_beam = ParameterBeam.from_twiss(
            beta_x=torch.tensor(5.0),
            alpha_x=torch.tensor(5.0),
            emittance_x=torch.tensor(1e-8),
            beta_y=torch.tensor(3.0),
            alpha_y=torch.tensor(3.0),
            emittance_y=torch.tensor(1e-7),
        )

        mock_beamline = MockBeamline(initial_beam)
        initial_bctrl = np.random.randn()
        mock_beamline.magnet.bctrl = initial_bctrl

        # Instantiate the QuadScanEmittance object
        beamsize_measurement = mock_beamline.beamsize_measurement
        quad_scan = MLQuadScanEmittance(
            energy=1e9 * 299.792458 / 1e3,
            magnet=mock_beamline.magnet,
            beamsize_measurement=beamsize_measurement,
            wait_time=1e-3,
            rmat=rmat,
            design_twiss=design_twiss_ele,
            n_initial_points=3,
            n_iterations=3,
            max_scan_range=[-10, 10],
        )

        # Call the measure method
        result = quad_scan.measure()

        # plot_quad_scan_result(result)

        quad_scan.X.generator.visualize_model(
            exponentiate=True,
            show_feasibility=True,
        )
        quad_scan.X.data.plot(y="k")

        fig, ax = plot_emittance_measurement(result)
        #fig.savefig("test_emittance_plot.png", dpi=300)

        # check resulting calculations against cheetah simulation ground truth
        assert np.allclose(
            result.geometric_emittance,
            np.array([1.0e-2, 1.0e-1]).reshape(2, 1),
            rtol=1.5e-1,
        )
        assert np.allclose(
            result.beam_matrix,
            np.array([[5.0e-2, -5.0e-2, 5.2e-2], [0.3, -0.3, 0.33333328]]),
            rtol=2.0e-1,
        )

        # make sure that we return the initial quadrupole setting at the end
        assert mock_beamline.magnet.bctrl == initial_bctrl

    def test_file_dump(self, tmp_path):
        initial_beam = ParameterBeam.from_twiss(
            beta_x=torch.tensor(5.0),
            alpha_x=torch.tensor(5.0),
            emittance_x=torch.tensor(1e-8),
            beta_y=torch.tensor(3.0),
            alpha_y=torch.tensor(3.0),
            emittance_y=torch.tensor(1e-7),
        )

        mock_beamline = MockBeamline(initial_beam)

        rmat = np.array([[[1, 1.0], [0, 1]], [[1, 1.0], [0, 1]]])
        design_twiss = {
            "beta_x": 0.2452,
            "alpha_x": -0.1726,
            "beta_y": 0.5323,
            "alpha_y": -1.0615,
        }

        screen = MagicMock(Screen)

        # create a mock Screen device
        def mock_get_image(*args):
            image = np.zeros((100, 100))
            image[40:60, 40:60] = 255
            return image

        type(screen).image = property(mock_get_image)
        screen.resolution = 10.0

        image_processor = ImageProcessor()
        screen_measurement = ScreenBeamProfileMeasurement(
            beam_profile_device=screen,
            image_processor=image_processor,
        )

        # Instantiate the QuadScanEmittance object
        quad_scan = MLQuadScanEmittance(
            energy=1e9 * 299.792458 / 1e3,
            magnet=mock_beamline.magnet,
            beamsize_measurement=screen_measurement,
            wait_time=1e-3,
            rmat=rmat,
            design_twiss=design_twiss,
            n_initial_points=1,
            n_iterations=1,
            max_scan_range=[-10, 10],
            save_location=".",
        )

        # Call the measure method
        result = quad_scan.measure()

        # Save results to file
        result_dict = result.model_dump()
        saver = H5Saver()
        saver.dump(result_dict, tmp_path / "emittance_test.h5")

        # Load results from file
        loaded_dict = saver.load(tmp_path / "emittance_test.h5")

        # Check if the loaded dictionary is the same as the original
        assert result_dict.keys() == loaded_dict.keys()

        # check quad_scan serialization
        quad_scan_dict = quad_scan.model_dump()
        quad_scan_saver = H5Saver()
        quad_scan_saver.dump(quad_scan_dict, tmp_path / "quad_scan_test.h5")

        # Load quad_scan from file
        loaded_quad_scan_dict = quad_scan_saver.load(tmp_path / "quad_scan_test.h5")
        assert quad_scan_dict.keys() == loaded_quad_scan_dict.keys()

    def test_evaluate_callback(self):
        initial_beam = ParameterBeam.from_twiss(
            beta_x=torch.tensor(5.0),
            alpha_x=torch.tensor(5.0),
            emittance_x=torch.tensor(1e-8),
            beta_y=torch.tensor(3.0),
            alpha_y=torch.tensor(3.0),
            emittance_y=torch.tensor(1e-7),
        )

        mock_beamline = MockBeamline(initial_beam)

        rmat = np.array([[[1, 1.0], [0, 1]], [[1, 1.0], [0, 1]]])
        design_twiss = {
            "beta_x": 0.2452,
            "alpha_x": -0.1726,
            "beta_y": 0.5323,
            "alpha_y": -1.0615,
        }

        screen = MagicMock(Screen)

        # create a mock Screen device
        def mock_get_image(*args):
            image = np.zeros((100, 100))
            image[40:60, 40:60] = 255
            return image

        type(screen).image = property(mock_get_image)
        screen.resolution = 10.0

        image_processor = ImageProcessor()
        screen_measurement = ScreenBeamProfileMeasurement(
            beam_profile_device=screen,
            image_processor=image_processor,
        )

        def test_callback(inputs, fit_result):
            """
            Example callback function to evaluate additional metrics.
            This function can be customized to return any additional metrics
            based on the inputs and fit_result.
            """
            # For demonstration, we return the k value and the beam size
            return {
                "my_callback_k": inputs["k"],
                "my_callback_x_rms_micron": fit_result.rms_sizes_all[0, 0],
                "my_callback_y_rms_micron": fit_result.rms_sizes_all[0, 1],
            }

        # Instantiate the QuadScanEmittance object
        quad_scan = MLQuadScanEmittance(
            energy=1e9 * 299.792458 / 1e3,
            magnet=mock_beamline.magnet,
            beamsize_measurement=screen_measurement,
            wait_time=1e-3,
            rmat=rmat,
            design_twiss=design_twiss,
            n_iterations=1,
            max_scan_range=[-10, 10],
            save_location=".",
            evaluate_callback=test_callback,  # Set the callback function
        )

        quad_scan.measure()

        # make sure that the callback is called
        assert "my_callback_k" in quad_scan.X.data.columns
        assert "my_callback_x_rms_micron" in quad_scan.X.data.columns
        assert "my_callback_y_rms_micron" in quad_scan.X.data.columns

    def test_transmission(self):
        initial_beam = ParameterBeam.from_twiss(
            beta_x=torch.tensor(5.0),
            alpha_x=torch.tensor(5.0),
            emittance_x=torch.tensor(1e-8),
            beta_y=torch.tensor(3.0),
            alpha_y=torch.tensor(3.0),
            emittance_y=torch.tensor(1e-7),
        )

        mock_beamline = MockBeamline(initial_beam)

        rmat = np.array([[[1, 1.0], [0, 1]], [[1, 1.0], [0, 1]]])
        design_twiss = {
            "beta_x": 0.2452,
            "alpha_x": -0.1726,
            "beta_y": 0.5323,
            "alpha_y": -1.0615,
        }

        screen = MagicMock(Screen)

        upstream = create_autospec(BPM, instance=True)
        downstream = create_autospec(BPM, instance=True)
        upstream.tmit = 10.0
        downstream.tmit = 9.5
        transmission_meas = TransmissionMeasurement(
            upstream_bpm=upstream, downstream_bpm=downstream
        )

        # create a mock Screen device
        def mock_get_image(*args):
            image = np.zeros((100, 100))
            image[40:60, 40:60] = 255
            return image

        type(screen).image = property(mock_get_image)
        screen.resolution = 10.0

        image_processor = ImageProcessor()
        screen_measurement = ScreenBeamProfileMeasurement(
            beam_profile_device=screen,
            image_processor=image_processor,
        )

        # Instantiate the QuadScanEmittance object
        quad_scan = MLQuadScanEmittance(
            energy=1e9 * 299.792458 / 1e3,
            magnet=mock_beamline.magnet,
            beamsize_measurement=screen_measurement,
            wait_time=1e-3,
            rmat=rmat,
            design_twiss=design_twiss,
            n_iterations=1,
            max_scan_range=[-10, 10],
            save_location=".",
            transmission_measurement=transmission_meas,
        )

        quad_scan.measure()

    def test_plot_emittance_measurement_shows_cropped_points(self):
        assert os.path.exists(PLOT_EMITTANCE_FIXTURE)

        with np.load(PLOT_EMITTANCE_FIXTURE) as fixture_data:
            scan_values = np.array(fixture_data["k"])
            emittance_result = {
                "metadata": {
                    "beamsize_cutoff_max": float(fixture_data["beamsize_cutoff_max"]),
                    "min_beamsize_cutoff": float(fixture_data["min_beamsize_cutoff"]),
                    "X": {
                        "data": {
                            "k": scan_values,
                            "x_rms_micron_sq": np.array(fixture_data["x_rms_micron_sq"]),
                            "y_rms_micron_sq": np.array(fixture_data["y_rms_micron_sq"]),
                        }
                    },
                }
            }

        # Inject one large endpoint value so we can deterministically verify cropping.
        x_sq = np.array(emittance_result["metadata"]["X"]["data"]["x_rms_micron_sq"])
        y_sq = np.array(emittance_result["metadata"]["X"]["data"]["y_rms_micron_sq"])
        x_sq[-1] = np.nanmax(x_sq) * 2.0
        y_sq[-1] = np.nanmax(y_sq) * 2.0
        emittance_result["metadata"]["X"]["data"]["x_rms_micron_sq"] = x_sq
        emittance_result["metadata"]["X"]["data"]["y_rms_micron_sq"] = y_sq

        fig, axes = plot_emittance_measurement(emittance_result)

        assert len(axes) == 2
        total_cropped = 0
        for ax in axes:
            collections_by_label = {ele.get_label(): ele for ele in ax.collections}

            assert "raw" in collections_by_label
            assert "retained" in collections_by_label
            assert "cropped" in collections_by_label

            raw_count = collections_by_label["raw"].get_offsets().shape[0]
            retained_count = collections_by_label["retained"].get_offsets().shape[0]
            cropped_count = collections_by_label["cropped"].get_offsets().shape[0]

            assert raw_count == len(scan_values)
            assert retained_count + cropped_count <= raw_count
            total_cropped += cropped_count

            assert any(line.get_label() == "cutoff" for line in ax.lines)

        assert total_cropped >= 1

        plt.close(fig)

    def test_plot_emittance_measurement_from_h5_roundtrip(self, tmp_path):
        assert os.path.exists(PLOT_EMITTANCE_FIXTURE)

        with np.load(PLOT_EMITTANCE_FIXTURE) as fixture_data:
            scan_values = np.array(fixture_data["k"], dtype=float)
            x_rms_micron_sq = np.array(fixture_data["x_rms_micron_sq"], dtype=float)
            y_rms_micron_sq = np.array(fixture_data["y_rms_micron_sq"], dtype=float)

            result = quad_scan_result_from_dict({
                "emittance": np.array([[1.0e-8], [2.0e-8]]),
                "bmag": np.array([1.0, 1.0]),
                "twiss": np.array([[5.0, -1.0], [6.0, 1.0]]),
                "rms_beamsizes": np.array([
                    np.sqrt(np.clip(x_rms_micron_sq, a_min=0.0, a_max=None)) * 1e-6,
                    np.sqrt(np.clip(y_rms_micron_sq, a_min=0.0, a_max=None)) * 1e-6,
                ]),
                "beam_matrix": np.array([[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]]),
                "quadrupole_focusing_strengths": [scan_values, scan_values],
                "quadrupole_pv_values": [scan_values, scan_values],
                "metadata": {
                    "energy": 125e6,
                    "beamsize_cutoff_max": float(fixture_data["beamsize_cutoff_max"]),
                    "min_beamsize_cutoff": float(fixture_data["min_beamsize_cutoff"]),
                    "X": {
                        "data": {
                            "k": scan_values,
                            "x_rms_micron_sq": x_rms_micron_sq,
                            "y_rms_micron_sq": y_rms_micron_sq,
                        }
                    },
                },
            })

        h5_path = tmp_path / "plot_emittance_result.h5"
        saver = H5Saver()
        saver.dump(result.model_dump(), str(h5_path))
        loaded_dict = saver.load(str(h5_path))
        loaded_result = QuadScanEmittanceResult(**loaded_dict)

        fig, axes = plot_emittance_measurement(loaded_result)

        assert len(axes) == 2
        for ax in axes:
            collections_by_label = {ele.get_label(): ele for ele in ax.collections}
            assert "raw" in collections_by_label
            assert "retained" in collections_by_label
            assert "cropped" in collections_by_label

        plt.close(fig)

    def test_visualization_from_file(self):
        saver = H5Saver()
        info = saver.load(H5_FIXTURE)
        info.pop("environment_variables", None)
        result = quad_scan_result_from_dict(info)

        fig, _ = plot_emittance_measurement(result)
        plt.close(fig)
