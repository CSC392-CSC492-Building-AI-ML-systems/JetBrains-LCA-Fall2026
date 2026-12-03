from psyclone.configuration import Config
from psyclone.psyGen import PSyFactory
from psyclone.transformations import RedundantComputationTrans, OMPColouringTrans, IntrinsicInlineTrans, AsyncHaloExchangeTrans
from psyclone.errors import TransformationError

def apply_transformations(psy, apply_redundant_comp=True, apply_async_halo=True, apply_omp_colouring=True, apply_intrinsic_inline=True):
    """
    Applies a series of transformations to the given PSy object based on boolean flags.
    
    Parameters:
    - psy: The PSy object to transform.
    - apply_redundant_comp: Boolean flag for redundant computation transformation.
    - apply_async_halo: Boolean flag for asynchronous halo exchange transformation.
    - apply_omp_colouring: Boolean flag for OpenMP colouring transformation.
    - apply_intrinsic_inline: Boolean flag for intrinsic inlining transformation.
    
    Returns:
    - The transformed PSy object.
    """
    try:
        # Iterate over all invokes in the psy object
        for invoke in psy.invokes.invokeList:
            # Apply Redundant Computation Transformation
            if apply_redundant_comp:
                try:
                    invoke.apply(RedundantComputationTrans())
                except TransformationError as e:
                    print(f"Redundant Computation Transformation failed: {e}")
            
            # Apply Asynchronous Halo Exchange Transformation
            if apply_async_halo:
                try:
                    invoke.apply(AsyncHaloExchangeTrans())
                except TransformationError as e:
                    print(f"Asynchronous Halo Exchange Transformation failed: {e}")
            
            # Apply OpenMP Colouring Transformation
            if apply_omp_colouring:
                try:
                    invoke.apply(OMPColouringTrans())
                except TransformationError as e:
                    print(f"OpenMP Colouring Transformation failed: {e}")
            
            # Apply Intrinsic Inlining Transformation
            if apply_intrinsic_inline:
                try:
                    invoke.apply(IntrinsicInlineTrans())
                except TransformationError as e:
                    print(f"Intrinsic Inlining Transformation failed: {e}")
        
        return psy
    
    except Exception as e:
        print(f"An unexpected error occurred during transformation: {e}")
        raise