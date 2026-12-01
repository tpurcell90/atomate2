"""Molecular-IR workflow tests (no FHI-aims execution)."""

from dataclasses import dataclass

import numpy as np
import pytest
from jobflow import Flow, Response, job
from monty.json import MSONable
from pymatgen.core import Molecule
from pymatgen.io.aims.inputs import AimsGeometryIn

from atomate2.aims.jobs.molecular_ir import (
    MolecularIRSettings,
    molecular_ir_job,
    run_molecular_displacements,
)
from atomate2.aims.jobs.phonons import PhononDisplacementMakerSocket
from atomate2.aims.schemas.molecular_ir import MolecularIRTaskDoc, SpectrumSettings


@dataclass
class MockImage(MSONable):
    properties: dict


@dataclass
class MockOutput(MSONable):
    all_forces: list
    trajectory: list


@dataclass
class MockTaskDoc(MSONable):
    output: MockOutput
    dir_name: str


@dataclass
class MockIRResult(MSONable):
    frequencies_cm_1: list


def _execute_function(job_object):
    """Run the Python body of a Jobflow job without launching its replacement jobs."""
    return job_object.function(*job_object.function_args, **job_object.function_kwargs)


@pytest.fixture(params=["ethene", "ammonia"])
def molecular_case(request, ref_path):
    """Load an existing reference molecule for each maker unit test."""
    molecule_id = request.param
    geometry = (
        ref_path
        / "molecular_ir"
        / molecule_id
        / "cycle_00"
        / "relaxation"
        / "inputs"
        / "geometry.in"
    )
    if not geometry.is_file():
        geometry = geometry.with_suffix(".in.gz")
    if not geometry.is_file():
        pytest.skip(f"Missing {molecule_id} reference geometry")

    molecule = AimsGeometryIn.from_file(geometry).structure
    assert isinstance(molecule, Molecule)
    return molecule_id, molecule


def test_socket_displacements_are_generated_in_one_job(molecular_case, monkeypatch):
    molecule_id, molecule = molecular_case
    settings = MolecularIRSettings()
    submitted = []

    @job
    def fake_socket_calculation():
        return None

    def fake_make(self, structures):
        submitted.extend(structures)
        return fake_socket_calculation()

    monkeypatch.setattr(PhononDisplacementMakerSocket, "make", fake_make)
    generator = run_molecular_displacements(
        molecule, PhononDisplacementMakerSocket(), settings, molecule_id
    )
    response = _execute_function(generator)

    assert isinstance(response, Response)
    assert isinstance(response.replace, Flow)
    assert len(response.replace.jobs) == 1
    assert len(submitted) == 6 * len(molecule)

    # Same order used by the central-difference IR analysis: +x, -x, +y, -y, +z, -z.
    initial = molecule.cart_coords
    for index, displaced in enumerate(submitted):
        atom, remainder = divmod(index, 6)
        axis, side = divmod(remainder, 2)
        expected = np.zeros_like(initial)
        expected[atom, axis] = (1 if side == 0 else -1) * settings.displacement
        np.testing.assert_allclose(
            displaced.cart_coords - initial, expected, atol=1e-12
        )


def test_analysis_uses_all_socket_images(molecular_case, monkeypatch):
    molecule_id, molecule = molecular_case
    count = 6 * len(molecule)
    forces = np.zeros((count, len(molecule), 3)).tolist()
    images = [MockImage(properties={"dipole": [i, 0, 0]}) for i in range(count)]
    task_doc = MockTaskDoc(
        output=MockOutput(all_forces=forces, trajectory=images),
        dir_name="test-host:/tmp/fake-socket-job",
    )
    captured = {}
    result = MockIRResult(frequencies_cm_1=[100.0])

    def fake_analyze(**kwargs):
        captured.update(kwargs)
        return result

    monkeypatch.setattr(MolecularIRTaskDoc, "from_displacements", fake_analyze)
    analysis = molecular_ir_job(
        molecule=molecule,
        responses={"task_doc": task_doc, "uuid": "socket-calculation-uuid"},
        displacement_maker=PhononDisplacementMakerSocket(),
        relax_maker=None,
        spectrum_settings=SpectrumSettings(),
        settings=MolecularIRSettings(),
        molecule_id=molecule_id,
    )
    assert _execute_function(analysis) is result
    assert captured["forces"] == forces
    assert captured["dipoles"] == [[i, 0, 0] for i in range(count)]
    assert captured["calculation_uuids"] == ["socket-calculation-uuid"] * count


def test_analysis_rejects_missing_socket_image(molecular_case):
    molecule_id, molecule = molecular_case
    task_doc = MockTaskDoc(
        output=MockOutput(all_forces=[[]], trajectory=[MockImage(properties={})]),
        dir_name="test-host:/tmp/fake-socket-job",
    )
    analysis = molecular_ir_job(
        molecule=molecule,
        responses={"task_doc": task_doc, "uuid": "socket-calculation-uuid"},
        displacement_maker=PhononDisplacementMakerSocket(),
        relax_maker=None,
        spectrum_settings=SpectrumSettings(),
        settings=MolecularIRSettings(),
        molecule_id=molecule_id,
    )
    expected_count = 6 * len(molecule)
    with pytest.raises(
        ValueError, match=f"Expected {expected_count} socket displacement images"
    ):
        _execute_function(analysis)
