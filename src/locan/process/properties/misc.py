"""
Functions to compute locdata properties.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import cdist, pdist
from shapely.geometry import Point

from locan.data.locdata import LocData
from locan.data.locdata_utils import _check_loc_properties
from locan.data.regions.region import Region2D, RoiRegion

if TYPE_CHECKING:
    from locan.data.regions.region import Region

__all__: list[str] = [
    "distance_to_point",
    "distance_to_region",
    "distance_to_region_boundary",
    "max_distance",
    "inertia_moments",
]

logger = logging.getLogger(__name__)

# Up to this number of points computing all pairwise distances is faster than
# reducing the points to their convex hull (a Qhull call costs about 0.5 ms).
_N_POINTS_BRUTE_FORCE: int = 500
# Above this number of points the n * (n - 1) / 2 pairwise distances are
# computed in blocks of at most _N_DISTANCES_PER_BLOCK to bound memory.
_N_POINTS_PDIST: int = 2000
_N_DISTANCES_PER_BLOCK: int = 2**22


class InertiaMoments(NamedTuple):
    eigenvalues: npt.NDArray[Any]
    eigenvectors: npt.NDArray[Any]
    variance_explained: list[float]
    orientation: float
    eccentricity: float


def _get_points_of_dimension(
    locdata: LocData, loc_properties: list[str] | None, dimension: int | None
) -> npt.NDArray[Any]:
    """
    Return the values of `loc_properties` as points with shape
    (n_localizations, dimension).

    Parameters
    ----------
    locdata
        Localization data
    loc_properties
        The LocData properties to be used as coordinates.
        If None, `locdata.coordinates` will be used.
    dimension
        The required number of `loc_properties`, i.e. the region dimension.

    Returns
    -------
    npt.NDArray[Any]
        Points with shape (n_localizations, dimension).
        The shape is (0, 0) for empty locdata.

    Raises
    ------
    ValueError
        If the number of `loc_properties` is not `dimension`.
    """
    if len(locdata) == 0:
        return np.empty((0, 0))
    loc_properties = _check_loc_properties(locdata, loc_properties)
    if len(loc_properties) != dimension:
        raise ValueError(
            f"The dimension of `region` ({dimension}) does not match the number "
            f"of `loc_properties` ({len(loc_properties)})."
        )
    points: npt.NDArray[Any] = locdata.data[loc_properties].to_numpy()
    return points


def distance_to_point(
    locdata: LocData | npt.ArrayLike,
    point: npt.ArrayLike,
    loc_properties: list[str] | None = None,
) -> npt.NDArray[np.float64]:
    """
    Determine the distance to the given point for all
    localizations.

    Parameters
    ----------
    locdata
        Localizations for which distances are determined.

    point
        Single point.

    loc_properties
        The LocData properties to be used as coordinates.
        If None, `locdata.coordinates` will be used.
        Requires `locdata` to be a LocData object.

    Returns
    --------
    npt.NDArray[np.float64]
        Distance for each localization.

    Raises
    ------
    TypeError
        If `loc_properties` is given for `locdata` that is not a LocData
        object.
    """
    if isinstance(locdata, LocData):
        loc_properties = _check_loc_properties(locdata, loc_properties)
        points = locdata.data[loc_properties].to_numpy()
    elif loc_properties is not None:
        raise TypeError("`loc_properties` requires `locdata` to be a LocData object.")
    else:
        points = np.asarray(locdata)
    point = np.asarray(point)
    distances: npt.NDArray[np.float64] = np.linalg.norm(points - point, axis=-1)
    return distances


def distance_to_region(
    locdata: LocData, region: Region, loc_properties: list[str] | None = None
) -> npt.NDArray[np.float64]:
    """
    Determine the distance to the nearest point within `region` for all
    localizations.
    Returns zero if localization is within the region.

    Parameters
    ----------
    locdata
        Localizations for which distances are determined.

    region
        Region from which the closest point is selected.

    loc_properties
        The LocData properties to be used as coordinates.
        If None, `locdata.coordinates` will be used.

    Returns
    --------
    npt.NDArray[np.float64]
        Distance for each localization.

    Raises
    ------
    ValueError
        If the number of `loc_properties` is not the dimension of `region`.
    """
    distances = np.full(len(locdata), 0.0)
    if isinstance(region, Region2D | RoiRegion):
        points = _get_points_of_dimension(
            locdata, loc_properties, dimension=region.dimension
        )
        # todo: vectorize with shapely.distance (also in
        #  distance_to_region_boundary)
        for i, point in enumerate(points):
            distances[i] = Point(point).distance(region.shapely_object)
    else:
        raise NotImplementedError("Region must be Region2D object.")

    return distances


def distance_to_region_boundary(
    locdata: LocData, region: Region, loc_properties: list[str] | None = None
) -> npt.NDArray[np.float64]:
    """
    Determine the distance to the nearest region boundary for all
    localizations.
    Returns a positive value regardless of weather the point is within or
    outside the region.

    Parameters
    ----------
    locdata
        Localizations for which distances are determined.

    region
        Region from which the closest point is selected.

    loc_properties
        The LocData properties to be used as coordinates.
        If None, `locdata.coordinates` will be used.

    Returns
    --------
    npt.NDArray[np.float64]
        Distance for each localization.

    Raises
    ------
    ValueError
        If the number of `loc_properties` is not the dimension of `region`.
    """
    distances = np.full(len(locdata), 0.0)
    if isinstance(region, Region2D | RoiRegion):
        points = _get_points_of_dimension(
            locdata, loc_properties, dimension=region.dimension
        )
        for i, point in enumerate(points):
            distances[i] = Point(point).distance(region.shapely_object.boundary)
    else:
        raise NotImplementedError("Region must be Region2D object.")

    return distances


def _max_distance(points: npt.NDArray[np.float64]) -> float:
    """
    Return maximum of all distances between any two points.

    Parameters
    ----------
    points
        Coordinates of input points with shape (n_points, n_dims).

    Returns
    -------
    float
        The maximum distance or nan for fewer than two points or no
        dimension.
    """
    n_points, dimension = points.shape
    if n_points < 2 or dimension == 0:
        return float("nan")
    if dimension == 1:
        return float(points.max() - points.min())

    if n_points > _N_POINTS_BRUTE_FORCE:
        # the two points farthest apart are vertices of the convex hull
        try:
            hull = ConvexHull(points)
        except QhullError:
            # points without a full-dimensional hull (collinear, coplanar,
            # identical) need joggled input
            hull = ConvexHull(points, qhull_options="QJ")
        points = points[hull.vertices]

    if len(points) <= _N_POINTS_PDIST:
        return float(pdist(points).max())

    block_size = max(1, _N_DISTANCES_PER_BLOCK // len(points))
    max_squared_distance = 0.0
    for start in range(0, len(points), block_size):
        squared_distances = cdist(
            points[start : start + block_size], points[start:], "sqeuclidean"
        )
        max_squared_distance = max(max_squared_distance, squared_distances.max())
    return float(np.sqrt(max_squared_distance))


def max_distance(
    locdata: LocData, loc_properties: list[str] | None = None
) -> dict[str, float]:
    """
    Return maximum of all distances between any two localizations in locdata.

    Parameters
    ----------
    locdata
        Localization data

    loc_properties
        The LocData properties to be used as coordinates.
        If None, `locdata.coordinates` will be used.

    Returns
    -------
    dict[str, float]
        A dict with key `max_distance` and the corresponding value being the
        maximum distance.
        The key does not depend on `loc_properties`.
        The value is nan for fewer than two localizations.

    Raises
    ------
    ValueError
        If the values of `loc_properties` are not all finite.
    """
    loc_properties = _check_loc_properties(locdata, loc_properties)
    points = locdata.data[loc_properties].to_numpy(dtype=np.float64)
    if not np.isfinite(points).all():
        raise ValueError("The values of `loc_properties` must be finite.")
    return {"max_distance": _max_distance(points)}


def inertia_moments(points: npt.ArrayLike) -> InertiaMoments:
    """
    Return inertia moments (or principal components) and related properties
    for the given points.
    Inertia moments are represented by eigenvalues (and corresponding
    eigenvectors) of the covariance matrix.
    Variance_explained represents the eigenvalues normalized to the sum of all
    eigenvalues.
    For 2-dimensional data, orientation is the angle (in degrees) between the
    principal axis with the largest variance and the x-axis.
    Also, for 2-dimensional data, eccentricity is computed as
    e=Sqrt(1-M_min/M_max).

    Parameters
    ----------
    points
        Coordinates of input points with shape (npoints, ndim).

    Returns
    -------
    InertiaMoments
        A tuple with eigenvalues, eigenvectors, variance_explained,
        orientation, eccentricity

    Raises
    ------
    TypeError
        If fewer than 2 points are given.

    Note
    ----
    The data is not standardized.
    """
    points = np.asarray(points)
    if len(points) < 2:
        raise TypeError("inertia_moments needs at least 2 points as input.")
    covariance_matrix = np.cov(points.T)
    eigen_values, eigen_vectors = np.linalg.eig(covariance_matrix)
    variance_explained = [
        eigen_value / sum(eigen_values) for eigen_value in eigen_values
    ]
    index_max_eigen_value = np.argmax(eigen_values)

    if np.shape(points)[1] == 2:
        orientation = float(
            np.degrees(
                np.arctan2(
                    np.real_if_close(eigen_vectors[1][index_max_eigen_value]),
                    np.real_if_close(eigen_vectors[0][index_max_eigen_value]),
                )
            )
        )
        eccentricity = np.sqrt(1 - np.min(eigen_values) / np.max(eigen_values))
    else:  # todo implement for 3d
        logger.warning(
            "Orientation and eccentricity have not yet been implemented for 3D."
        )
        orientation = np.nan
        eccentricity = np.nan

    inertia_moments_ = InertiaMoments(
        eigen_values, eigen_vectors, variance_explained, orientation, eccentricity
    )
    return inertia_moments_
