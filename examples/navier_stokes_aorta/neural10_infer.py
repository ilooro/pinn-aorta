"""Historical inference entry point for spline checkpoints."""
from examples.aorta_three_branch_pinn import neural10_infer

if __name__ == "__main__":
    neural10_infer.main("examples.navier_stokes_aorta.neural10_model:load_model")
else:
    import sys

    sys.modules[__name__] = neural10_infer
