"""Generate 20 periodic water snapshots with ASE/OpenMX, then pack their EFSH labels."""

import argparse
import os
import re
import shlex
import subprocess
from pathlib import Path

import numpy as np
from ase import units
from ase.build import molecule
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.openmx import OpenMX
from ase.calculators.openmx.reader import get_results, read_file
from ase.io import read, write
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet

HERE = Path(__file__).resolve().parent
STEPS = 20


class OpenMX4(OpenMX):
    """Use ASE's text readers for EFS and keep the version-3 scfout for ΔH."""

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        Calculator.calculate(self, atoms, properties, system_changes)
        self.write_input(self.atoms, properties=["energy", "forces", "stress"])
        folder = Path(self.directory)
        log = folder / "water.log"
        with log.open("w") as stream:
            subprocess.run(
                [*shlex.split(self.command), "water.dat"],
                cwd=folder,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
        output = log.read_text()
        residuals = re.findall(r"NormRD\s*=\s*(\S+)\s+Criterion\s*=\s*(\S+)", output)
        if not residuals or "The calculation was normally finished." not in output:
            raise RuntimeError(f"Incomplete OpenMX calculation: {log}")
        residual, criterion = map(float, residuals[-1])
        if not residual <= criterion:
            raise RuntimeError(f"SCF did not converge: {log}")
        # ASE's binary reader expects an older layout. ASE parses EFS and converts
        # units from Ha and bohr using only the text files.
        empty = {"restart_data": {}, "scfout_data": {}, "dat_data": {}, "band_data": {}}
        results = get_results(
            read_file(str(folder / "water.out")), read_file(str(log)), **empty
        )
        self.results = {key: results[key] for key in ("energy", "forces", "stress")}


def generate(work, data_path):
    from cathamip.openmx.records import check_atomic_data

    species = {"H": ("H6.0-s2p1", "H_PBE19"), "O": ("O6.0-s2p2d1", "O_PBE19")}
    check_atomic_data(species, data_path)
    atoms = molecule("H2O")
    atoms.set_cell([10.0] * 3)
    atoms.center()
    atoms.pbc = True
    MaxwellBoltzmannDistribution(
        atoms, temperature_K=1200, rng=np.random.default_rng(42)
    )
    Stationary(atoms)
    command = os.environ["OPENMX_COMMAND"]
    calc = OpenMX4(
        label=str(work / "step-00" / "water"),
        command=command,
        data_path=str(data_path),
        dft_data_year=19,
        system_currentdirectory="./",
        xc="PBE",
        spinpol=True,
        kpts=(1, 1, 1),
        eigensolver="Band",
        scf_energycutoff=400,
        scf_electronictemperature=300,
        scf_criterion=1e-6,
        maxiter=200,
        scf_mixing_type="Rmm-Diisv",
        definition_of_atomic_species=[[s, *values] for s, values in species.items()],
        md_type="nomd",
        level_of_stdout=1,
        level_of_fileout=0,
        hs_fileout=True,
    )
    atoms.calc = calc
    dynamics = VelocityVerlet(atoms, timestep=0.5 * units.fs)
    forces = atoms.get_forces()  # initial force only; step 0 is excluded
    for step in range(1, STEPS + 1):
        folder = work / f"step-{step:02d}"
        calc.label = str(folder / "water")
        forces = dynamics.step(forces)
        write(folder / "water.traj", atoms)
        print(f"MD {step}/{STEPS}", flush=True)


def collect(work, data, data_path):
    import torch

    from cathamip.openmx.records import OpenMXRecordReader

    torch.set_num_threads(2)
    reader = OpenMXRecordReader(data_path)
    data.mkdir(parents=True, exist_ok=True)
    for step in range(1, STEPS + 1):
        folder = work / f"step-{step:02d}"
        record = reader.read(read(folder / "water.traj"), folder / "water.scfout")
        record.save(data / f"water-{step:02d}.npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--md-only", action="store_true")
    stage.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    data_path = Path(os.environ["OPENMX_DATA_PATH"]).resolve()
    work = args.work.resolve()
    if not args.collect_only:
        work.mkdir(parents=True, exist_ok=True)
        if any(work.glob("step-*")):
            raise FileExistsError(f"Choose a new MD directory: {work}")
        generate(work, data_path)
    if not args.md_only:
        collect(work, args.data, data_path)


if __name__ == "__main__":
    main()
