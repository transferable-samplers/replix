"""Constants shared across the package."""

# Boltzmann constant, kJ/(mol K): openmm.unit.MOLAR_GAS_CONSTANT_R
KB = 8.31446261815324e-3

# dtype -> (float32-side, float64-side) precision of a spec. "mixed" mirrors OpenMM CUDA Precision=mixed.
# Force terms read the pair as (compute, energy accumulation): every term and the whole gradient in the first, the
# energy summed in the second. The integrator reads it as (noise, state): Gaussian noise drawn in the first;
# positions, velocities, integration and constraints in the second.
PRECISIONS = {"float32": ("float32", "float32"), "mixed": ("float32", "float64"), "float64": ("float64", "float64")}

# Ghost (padding) atoms: massless, so never moved, and placed (``system.batch.place_ghosts``) on a line far from the
# molecule, GHOST_DISTANCE from its centroid and GHOST_SPACING apart (nm), where they contribute exactly zero energy
# and force (``kernels.nonbonded.GHOST_OFFSET_RADIUS``).
GHOST_DISTANCE, GHOST_SPACING = 100.0, 1.0
