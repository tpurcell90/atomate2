"""Parametrized molecular IR socket-flow regression tests."""

import gzip
import json
import shutil

import numpy as np
import pytest
from jobflow import run_locally
from pymatgen.core import Molecule
from pymatgen.io.aims.inputs import AimsGeometryIn

from atomate2.aims.flows.molecular_ir import MolecularIRMaker
from atomate2.aims.jobs.molecular_ir import MolecularIRSettings
from atomate2.aims.schemas.molecular_ir import MolecularIRTaskDoc
from atomate2.aims.schemas.task import AimsTaskDoc


@pytest.mark.parametrize(
    ("molecule_id", "corrections"),
    [("ethene", 0), ("ammonia", 1)],
)
def test_molecular_ir_socket_flow(
    molecule_id, corrections, mock_aims, monkeypatch, tmp_path, ref_path, species_dir
):
    """Replay saved 6N-image socket cycles and check the IR result."""
    root = ref_path / "molecular_ir" / molecule_id
    initial = root / "cycle_00" / "relaxation" / "inputs"
    geometry = initial / "geometry.in"
    if not geometry.is_file():
        geometry = initial / "geometry.in.gz"

    reference_file = root / f"{molecule_id}_ir_results.json"
    outputs = []
    relaxation_fixtures = {}
    for cycle in range(corrections + 1):
        cycle_name = f"cycle_{cycle:02d}"
        directory = root / cycle_name / "displacements" / "outputs"
        gz_output = directory / "aims.out.gz"
        outputs.append(gz_output if gz_output.is_file() else directory / "aims.out")
        job_name = (
            f"{molecule_id} relaxation.cycle_00"
            if cycle == 0
            else f"{molecule_id} Relaxation calculation correction {cycle}"
        )
        relaxation_fixtures[job_name] = (
            f"molecular_ir/{molecule_id}/{cycle_name}/relaxation"
        )

    if not all(path.is_file() for path in (geometry, reference_file, *outputs)):
        pytest.skip(f"Missing {molecule_id} socket reference fixtures")

    molecule = AimsGeometryIn.from_file(geometry).structure
    assert isinstance(molecule, Molecule)
    parameters = json.loads((initial / "parameters.json").read_text())
    settings = MolecularIRSettings(
        user_params={"xc": parameters["xc"], "species_dir": str(species_dir)}
    )
    mock_aims(relaxation_fixtures)
    batch_sizes = []

    def replay_socket(structures, **_kwargs):
        cycle = len(batch_sizes)
        assert cycle < len(outputs), "Unexpected extra correction cycle"
        batch_sizes.append(len(structures))
        source = outputs[cycle]
        source_open = gzip.open if source.suffix == ".gz" else open
        with source_open(source, "rb") as src, open("aims.out", "wb") as dst:
            shutil.copyfileobj(src, dst)

    monkeypatch.setattr("atomate2.aims.jobs.core.run_aims_socket", replay_socket)
    flow = MolecularIRMaker(
        settings=settings, socket_species_dir=str(species_dir)
    ).make(molecule, molecule_id=molecule_id)
    monkeypatch.chdir(tmp_path)
    responses = run_locally(flow, create_folders=True, ensure_success=True)
    documents = [
        response.output
        for attempts in responses.values()
        for response in attempts.values()
    ]
    task_docs = [doc for doc in documents if isinstance(doc, AimsTaskDoc)]
    ir_docs = [doc for doc in documents if isinstance(doc, MolecularIRTaskDoc)]
    assert len(ir_docs) == 1
    assert len(batch_sizes) == corrections + 1

    for cycle, size in enumerate(batch_sizes):
        relaxed_name = list(relaxation_fixtures)[cycle]
        relaxed = next(
            doc.output.structure for doc in task_docs if doc.task_label == relaxed_name
        )
        assert size == 6 * len(relaxed)
        socket_doc = next(
            doc
            for doc in task_docs
            if doc.task_label == f"{molecule_id} socket displacements cycle {cycle}"
        )
        assert len(socket_doc.output.all_forces) == size
        assert len(socket_doc.output.trajectory) == size
        assert all(
            image.properties.get("dipole") is not None
            for image in socket_doc.output.trajectory
        )

    result = ir_docs[0]
    history = result.imaginary_mode_correction_history
    assert len(history) == corrections
    assert all(
        item.frequency_cm_1 < settings.imaginary_threshold_cm_1 for item in history
    )
    assert min(result.frequencies_cm_1) >= settings.imaginary_threshold_cm_1
    assert result.n_displacements == batch_sizes[-1]

    reference = json.loads(reference_file.read_text())
    expected = reference.get("output", reference)
    for field, rtol, atol in (
        ("frequencies_cm_1", 1e-5, 0.1),
        ("ir_intensities_km_mol", 1e-3, 0.01),
        ("hessian_ev_angstrom_2", 1e-5, 1e-5),
    ):
        np.testing.assert_allclose(
            getattr(result, field), expected[field], rtol=rtol, atol=atol
        )

    if expected.get("postprocessing") is not None:
        for field in (
            "wavenumbers_cm_1",
            "epsilon_l_mol_1_cm_1",
            "transmission_percent",
        ):
            np.testing.assert_allclose(
                getattr(result.postprocessing, field),
                expected["postprocessing"][field],
                rtol=1e-3,
                atol=1e-6,
            )
