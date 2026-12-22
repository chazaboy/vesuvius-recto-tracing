"""Optional two-axis check for geometry in one common, registered primary chart."""
from typing import NamedTuple
import numpy as np

class AxisReview(NamedTuple):
    accepted:np.ndarray
    opposed:np.ndarray
    unknown:np.ndarray
    secondary_missing:np.ndarray
    secondary_inconclusive:np.ndarray
    secondary_opposition:np.ndarray
    original_opposition:np.ndarray

def axis_review(request,primary_support,primary_conflict,comparisons,matches,conflicts):
    """Restrict existing support to positions witnessed from a second set of directions.

    Inputs use the same primary grid and a common acquisition. The caller must have
    registered the secondary starts and excluded coincident seeds. A count of zero
    represents a missing observation. Positive and opposing votes may coexist at
    one site; an opposing vote always has priority. Counts must come from complete
    secondary coverage of the requested fits. This is not an assertion of sheet ID.
    """
    masks=[np.asarray(x)for x in (request,primary_support,primary_conflict)]
    votes=[np.asarray(x)for x in (comparisons,matches,conflicts)]
    shape=masks[0].shape
    if len(shape)!=2 or any(x.shape!=shape for x in masks+votes):
        raise ValueError("Use one common two-dimensional grid")
    if any(x.dtype!=np.bool_ for x in masks):raise TypeError("Boolean masks required")
    if any(x.dtype.kind not in "iu" or np.any(x<0) for x in votes):
        raise ValueError("Observation counts must be nonnegative integers")
    use,passed,disputed=masks
    seen,agreed,against=votes
    if np.any(agreed>seen) or np.any(against>seen) or np.any(agreed>seen-against):
        raise ValueError("Agreement and conflict counts exceed observed votes")
    # Negative evidence is retained even at sites which did not previously pass.
    original=use&disputed
    other=use&(against>0)
    opposed=original|other
    accepted=use&passed&~opposed&(agreed>0)
    unknown=use&~(accepted|opposed)
    missing=use&passed&unknown&(seen==0)
    inconclusive=use&passed&unknown&(seen>0)
    return AxisReview(accepted,opposed,unknown,missing,inconclusive,other,original)

