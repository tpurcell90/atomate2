"""FHI-aims jobs for molecular infrared spectra."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from jobflow import Flow, Response, job
from monty.json import MSONable

from atomate2.aims.schemas.molecular_ir import (
    ImaginaryModeCorrection,
    MolecularIRTaskDoc,
)

if TYPE_CHECKING:
    from pymatgen.core import Molecule

    from atomate2.aims.jobs.base import BaseAimsMaker
    from atomate2.aims.jobs.phonons import PhononDisplacementMakerSocket
    from atomate2.aims.schemas.molecular_ir import SpectrumSettings


@dataclass(frozen=True)
class MolecularIRSettings(MSONable):
    """Molecular IR settings and common FHI-aims parameters."""

    displacement: float = 0.0025
    imaginary_threshold_cm_1: float = -20.0
    imaginary_displacement_angstrom: float = 0.10
    max_imaginary_cycles: int = 3
    user_params: dict[str, Any] = field(
        default_factory=lambda: {"xc": "b3lyp", "species_dir": "tight"}
    )


def displace_imaginary_mode(
    document: MolecularIRTaskDoc, maximum_displacement: float, mode_index: int
) -> Molecule:
    """Displace the molecule along a normal mode, scaled by its largest atom shift."""
    mode = np.asarray(document.normal_modes[mode_index], dtype=float)
    scale = np.max(np.linalg.norm(mode, axis=1))
    if not np.isfinite(scale) or scale <= 0 or maximum_displacement <= 0:
        raise ValueError("Invalid imaginary-mode displacement")
    displaced = document.molecule.copy()
    for atom, vector in enumerate(maximum_displacement * mode / scale):
        displaced.translate_sites([atom], vector)
    return displaced


@job
def run_molecular_displacements(
    molecule: Molecule,
    displacement_maker: PhononDisplacementMakerSocket,
    settings: MolecularIRSettings,
    molecule_id: str,
    correction_cycle: int = 0,
) -> Response:
    """Generate and run the 6N positive/negative Cartesian displacements."""
    molecules = []
    for atom in range(len(molecule)):
        for axis in range(3):
            for sign in (1, -1):
                displaced = molecule.copy()
                shift = np.zeros(3)
                shift[axis] = sign * settings.displacement
                displaced.translate_sites([atom], shift)
                molecules.append(displaced)

    maker = deepcopy(displacement_maker)
    maker.name = f"{molecule_id} socket displacements cycle {correction_cycle}"
    calc = maker.make(molecules)
    calc.metadata["molecular_ir"] = {
        "kind": "displacements",
        "molecule_id": molecule_id,
        "cycle": correction_cycle,
        "displacement": settings.displacement,
    }
    return Response(
        replace=Flow(
            [calc],
            output={"task_doc": calc.output, "uuid": calc.uuid},
            name=f"{molecule_id} socket displacements",
        )
    )


@job
def molecular_ir_job(
    molecule: Molecule,
    responses: dict[str, Any],
    displacement_maker: PhononDisplacementMakerSocket,
    relax_maker: BaseAimsMaker | None,
    spectrum_settings: SpectrumSettings,
    settings: MolecularIRSettings,
    molecule_id: str,
    correction_history: list[ImaginaryModeCorrection] | None = None,
) -> MolecularIRTaskDoc | Response:
    """Analyze IR results and mandatorily correct significant imaginary modes."""
    history = list(correction_history or [])
    task_doc = responses["task_doc"]
    images = task_doc.output.trajectory
    forces = task_doc.output.all_forces
    count = 6 * len(molecule)
    if images is None or forces is None or len(images) != count or len(forces) != count:
        raise ValueError(f"Expected {count} socket displacement images")

    document = MolecularIRTaskDoc.from_displacements(
        molecule=molecule,
        forces=forces,
        dipoles=[image.properties["dipole"] for image in images],
        displacement=settings.displacement,
        spectrum_settings=spectrum_settings,
        calculation_uuids=[responses["uuid"]] * count,
        calculation_dirs=[task_doc.dir_name] * count,
        imaginary_mode_threshold_cm_1=settings.imaginary_threshold_cm_1,
        imaginary_mode_correction_history=history,
    )

    frequencies = document.frequencies_cm_1
    if frequencies is None or len(frequencies) == 0:
        return document
    mode_index = int(np.argmin(frequencies))
    lowest_frequency = frequencies[mode_index]
    if lowest_frequency >= settings.imaginary_threshold_cm_1:
        return document
    if relax_maker is None or len(history) >= settings.max_imaginary_cycles:
        raise RuntimeError(
            "Significant imaginary modes remain; correction unavailable or exhausted"
        )

    cycle = len(history) + 1
    displaced = displace_imaginary_mode(
        document, settings.imaginary_displacement_angstrom, mode_index
    )
    history.append(
        ImaginaryModeCorrection(
            cycle=cycle,
            frequency_cm_1=lowest_frequency,
            maximum_atomic_displacement_angstrom=settings.imaginary_displacement_angstrom,
        )
    )
    maker = deepcopy(relax_maker)
    maker.name = f"relaxation.cycle_{cycle:02d}"
    relaxation = maker.make(displaced)
    relaxation.metadata["molecular_ir"] = {
        "kind": "relaxation",
        "molecule_id": molecule_id,
        "cycle": cycle,
    }
    relaxation.name = f"{molecule_id} {relax_maker.name} correction {cycle}"

    displacements = run_molecular_displacements(
        relaxation.output.structure,
        displacement_maker,
        settings,
        molecule_id,
        correction_cycle=cycle,
    )
    repeated = molecular_ir_job(
        molecule=relaxation.output.structure,
        responses=displacements.output,
        displacement_maker=displacement_maker,
        relax_maker=relax_maker,
        spectrum_settings=spectrum_settings,
        settings=settings,
        molecule_id=molecule_id,
        correction_history=history,
    )
    return Response(
        replace=Flow(
            [relaxation, displacements, repeated],
            output=repeated.output,
            name=f"{molecule_id} imaginary-mode correction {cycle}",
        )
    )
