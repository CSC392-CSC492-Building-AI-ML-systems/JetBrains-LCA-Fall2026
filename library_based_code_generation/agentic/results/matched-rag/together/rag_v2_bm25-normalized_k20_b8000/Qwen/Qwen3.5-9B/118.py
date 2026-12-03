from psyclone.psyGen import PSyFactory
from psyclone.transformations import RedundantComputationTrans, AsyncHaloExchangeTrans, OMPColouringTrans, IntrinsicTrans
from psyclone.errors import TransformationError

def apply_transformations(psy, apply_redundant_computation=True, apply_async_halo_exchange=True, apply_omp_colouring=True, apply_intrinsic_inlining=True):
    """
    Applies a series of transformations to a given PSy object.
    
    Parameters:
    - psy: The PSy object to transform.
    - apply_redundant_computation: Boolean flag for redundant computation transformation.
    - apply_async_halo_exchange: Boolean flag for asynchronous halo exchange transformation.
    - apply_omp_colouring: Boolean flag for OpenMP colouring transformation.
    - apply_intrinsic_inlining: Boolean flag for intrinsic inlining transformation.
    
    Returns:
    - The transformed PSy object.
    """
    try:
        for invoke in psy.invokes.invokeList:
            if apply_redundant_computation:
                invoke.apply(RedundantComputationTrans())
            if apply_async_halo_exchange:
                invoke.apply(AsyncHaloExchangeTrans())
            if apply_omp_colouring:
                invoke.apply(OMPColouringTrans())
            if apply_intrinsic_inlining:
                invoke.apply(IntrinsicTrans())
        return psy
    except TransformationError as e:
        print(f"TransformationError occurred: {e}")
        raise