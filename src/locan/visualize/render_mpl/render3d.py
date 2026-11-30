"""

This module provides functions for rendering `LocData` objects in 3D.

"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from matplotlib import pyplot as plt

from locan.data.validation import _check_loc_properties

if TYPE_CHECKING:
    import matplotlib as mpl

    from locan.data import LocData

__all__: list[str] = ["scatter_3d_mpl"]

logger = logging.getLogger(__name__)


def scatter_3d_mpl(
    locdata: LocData,
    ax: mpl.axes.Axes | None = None,
    index: bool = True,
    text_kwargs: dict[str, Any] | None = None,
    loc_properties: list[str] | None = None,
    **kwargs: Any,
) -> mpl.axes.Axes:
    """
    Scatter plot of locdata elements with text marker for each element.

    Parameters
    ----------
    locdata
       Localization data.
    ax
       The axes on which to show the plot
    index
       Flag indicating if element indices are shown.
    text_kwargs
       Keyword arguments for :func:`matplotlib.axes.Axes.text`.
    loc_properties
       Localization properties to be plotted on the x-, y- and z-axis.
       If None, the coordinates of `locdata` are used.
    kwargs
       Other parameters passed to :func:`matplotlib.axes.Axes.scatter`.

    Returns
    -------
    matplotlib.axes.Axes3D
       Axes object with the image.

    Raises
    ------
    ValueError
       If `loc_properties` are not valid properties in `locdata` or
       their number is not 3.
    """
    if text_kwargs is None:
        text_kwargs = {}

    # Provide matplotlib.axes.Axes if not provided
    if ax is None:
        ax = plt.gca()

    # return ax if no or single point in locdata
    if len(locdata) < 2:
        if len(locdata) == 1:
            logger.warning("Locdata carries a single localization.")
        return ax

    labels = _check_loc_properties(locdata, loc_properties)
    if len(labels) != 3:
        raise ValueError(
            f"`scatter_3d_mpl` requires 3 `loc_properties`, got {len(labels)}."
        )
    coordinates = locdata.data[labels].to_numpy()
    scatter_kwargs: dict[str, Any] = {"marker": "+", "color": "grey"}
    ax.scatter(*coordinates.T, **(scatter_kwargs | kwargs))

    # plot element number
    if index:
        for centroid, marker in zip(coordinates, locdata.data.index.values):
            ax.text(  # type: ignore
                *centroid,
                marker,  # pyrefly: ignore [bad-argument-count]
                **dict({"color": "grey", "size": 20}, **text_kwargs),
            )

    ax.set(xlabel=labels[0], ylabel=labels[1], zlabel=labels[2])

    return ax
