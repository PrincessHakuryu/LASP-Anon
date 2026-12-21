"""ASE factory for the LASP-Anon article-10 NequIP example."""
import os
from pathlib import Path


def make_calc():
    """Load one compiled model per worker, after GPU selection."""
    if not os.environ.get("NEQUIP_MODEL"):
        raise RuntimeError("Set NEQUIP_MODEL to the ASE-compiled .nequip.pt2 file.")
    model = Path(os.environ["NEQUIP_MODEL"]).expanduser().resolve(strict=True)
    if not model.is_file() or not model.name.endswith(".nequip.pt2"):
        raise ValueError(f"Expected an ASE-compiled .nequip.pt2 file, got {model}")

    import torch._inductor.codecache  # Initialize the PyTorch 2.7 AOT loader.
    from nequip.integrations.ase import NequIPCalculator

    return NequIPCalculator.from_compiled_model(
        str(model), device="cuda", chemical_species_to_atom_type_map=True
    )
