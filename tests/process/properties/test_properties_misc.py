import logging
import warnings
from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist
from shapely import affinity
from shapely.geometry import MultiPoint
from sklearn.preprocessing import normalize

from locan import (
    Ellipse,
    LocData,
    Rectangle,
    RoiRegion,
    distance_to_point,
    distance_to_region,
    distance_to_region_boundary,
    inertia_moments,
    max_distance,
    regions_union,
    scatter_2d_mpl,
)
from locan.simulation import make_cluster, make_uniform


def test_distance_to_region_RoiRegion(locdata_2d):
    region = RoiRegion(region_type="rectangle", region_specs=((1, 1), 3, 3, 0))
    # visualize
    ax = scatter_2d_mpl(locdata_2d, index=True, marker="o", color="g")
    ax.add_patch(region.as_artist(fill=False))
    # plt.show()
    distances = distance_to_region(locdata_2d, region)
    assert np.array_equal(distances[:-1], np.array([0, 1, 0, 2, 0]))

    region_2 = RoiRegion(region_type="rectangle", region_specs=((3, 3), 3, 3, 0))
    distances = distance_to_region(locdata_2d, regions_union([region, region_2]))
    assert np.array_equal(distances[:-1], np.array([0, 1, 0, 0, 0]))

    plt.close("all")


def test_distance_to_region(locdata_2d):
    region = Rectangle((1, 1), 3, 3, 0)
    # visualize
    ax = scatter_2d_mpl(locdata_2d, index=True, marker="o", color="g")
    ax.add_patch(region.as_artist(fill=False))
    # plt.show()
    distances = distance_to_region(locdata_2d, region)
    assert np.array_equal(distances[:-1], np.array([0, 1, 0, 2, 0]))

    region_2 = Rectangle((3, 3), 3, 3, 0)
    distances = distance_to_region(locdata_2d, regions_union([region, region_2]))
    assert np.array_equal(distances[:-1], np.array([0, 1, 0, 0, 0]))

    plt.close("all")


def test_distance_to_region_boundary_RoiRegion(locdata_2d):
    region = RoiRegion(region_type="rectangle", region_specs=((1, 1), 3, 3, 0))
    # visualize
    # ax = scatter_2d_mpl(locdata_2d, index=True, marker='o', color='g')
    # ax.add_patch(region.as_artist(fill=False))
    # plt.show()
    distances = distance_to_region_boundary(locdata_2d, region)
    assert np.array_equal(distances[:-1], np.array([0, 1, 1, 2, 0]))

    region_2 = RoiRegion(region_type="rectangle", region_specs=((3.5, 3.5), 3, 3, 0))
    distances = distance_to_region(locdata_2d, regions_union([region, region_2]))
    assert np.array_equal(distances[:-1], np.array([0, 1, 0, 0.5, 0]))

    plt.close("all")


def test_distance_to_region_boundary(locdata_2d):
    region = Rectangle((1, 1), 3, 3, 0)
    # visualize
    # ax = scatter_2d_mpl(locdata_2d, index=True, marker='o', color='g')
    # ax.add_patch(region.as_artist(fill=False))
    # plt.show()
    distances = distance_to_region_boundary(locdata_2d, region)
    assert np.array_equal(distances[:-1], np.array([0, 1, 1, 2, 0]))

    region_2 = RoiRegion(region_type="rectangle", region_specs=((3.5, 3.5), 3, 3, 0))
    distances = distance_to_region(locdata_2d, regions_union([region, region_2]))
    assert np.array_equal(distances[:-1], np.array([0, 1, 0, 0.5, 0]))

    plt.close("all")


@pytest.mark.parametrize(
    "function, expected",
    [
        (distance_to_region, [0, 1, 1, 2, 0, 1]),
        (distance_to_region_boundary, [0, 1, 1, 2, 1, 1]),
    ],
)
def test_distance_to_region_loc_properties(locdata_3d, function, expected):
    region = Rectangle((1, 1), 3, 3, 0)
    distances = function(
        locdata_3d, region, loc_properties=["position_y", "position_z"]
    )
    assert np.array_equal(distances, expected)


@pytest.mark.parametrize("function", [distance_to_region, distance_to_region_boundary])
def test_distance_to_region_dimension_mismatch(locdata_3d, function):
    region = Rectangle((1, 1), 3, 3, 0)
    with pytest.raises(ValueError, match="dimension of `region`"):
        function(locdata_3d, region)


@pytest.mark.parametrize("function", [distance_to_region, distance_to_region_boundary])
def test_distance_to_region_empty_locdata(locdata_empty, function):
    distances = function(locdata_empty, Rectangle((1, 1), 3, 3, 0))
    assert distances.shape == (0,)


def test_max_distance_2d(locdata_2d):
    locdata_2d = deepcopy(locdata_2d)
    mdist = max_distance(locdata=locdata_2d)
    assert mdist == {"max_distance": 5.656854249492381}


def test_max_distance_3d(locdata_3d):
    locdata_3d = deepcopy(locdata_3d)
    mdist = max_distance(locdata=locdata_3d)
    assert mdist == {"max_distance": 6.164414002968976}


@pytest.mark.parametrize(
    "loc_properties, expected",
    [
        (["position_x", "position_y"], np.sqrt(32)),
        (["frame"], 5),
        (["position_x", "frame"], np.sqrt(41)),
    ],
)
def test_max_distance_loc_properties(locdata_3d, loc_properties, expected):
    mdist = max_distance(locdata=locdata_3d, loc_properties=loc_properties)
    assert mdist == {"max_distance": pytest.approx(expected)}


def test_max_distance_small_integer_type():
    dataframe = pd.DataFrame(
        {"position_x": [0.0, 1.0], "value": np.array([-100, 100], dtype=np.int8)}
    )
    locdata = LocData.from_dataframe(dataframe=dataframe)
    mdist = max_distance(locdata=locdata, loc_properties=["value"])
    assert mdist == {"max_distance": 200}


def test_max_distance_collinear_localizations():
    locdata = LocData.from_coordinates([(0, 0), (1, 1), (2, 2), (3, 3)])
    mdist = max_distance(locdata=locdata)
    assert mdist == {"max_distance": pytest.approx(3 * np.sqrt(2))}


@pytest.mark.parametrize(
    "make_points",
    [
        lambda rng: rng.normal(size=(1000, 2)),
        lambda rng: rng.normal(size=(1000, 3)),
        lambda rng: np.column_stack([rng.normal(size=(1000, 2)), np.zeros(1000)]),
        lambda rng: normalize(rng.normal(size=(3000, 2))),
    ],
    ids=["2_columns", "3_columns", "constant_column", "on_circle"],
)
def test_max_distance_many_localizations(make_points):
    points = make_points(np.random.default_rng(seed=1))
    loc_properties = [f"property_{i}" for i in range(points.shape[1])]
    dataframe = pd.DataFrame(points, columns=loc_properties)
    locdata = LocData.from_dataframe(dataframe=dataframe)
    mdist = max_distance(locdata=locdata, loc_properties=loc_properties)
    assert mdist == {"max_distance": pytest.approx(pdist(points).max())}


@pytest.mark.parametrize(
    "fixture_name", ["locdata_empty", "locdata_single_localization"]
)
def test_max_distance_too_few_localizations(request, fixture_name):
    locdata = request.getfixturevalue(fixture_name)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mdist = max_distance(locdata=locdata)
    assert np.isnan(mdist["max_distance"])


def test_max_distance_without_coordinates():
    locdata = LocData.from_dataframe(dataframe=pd.DataFrame({"frame": [1, 2, 3]}))
    mdist = max_distance(locdata=locdata)
    assert np.isnan(mdist["max_distance"])


def test_max_distance_non_finite_values():
    locdata = LocData.from_coordinates([(0, 0), (1, np.nan), (2, 2)])
    with pytest.raises(ValueError, match="must be finite"):
        max_distance(locdata=locdata)


@pytest.mark.visual
def test_compute_inertia_moments_visual():
    rng = np.random.default_rng(seed=1)
    offspring = [make_uniform(n_samples=10, region=Ellipse((0, 0), 1, 1), seed=rng)] * 2
    points, _, _, _ = make_cluster(
        centers=([0, 0], [10, 0]),
        region=((0, 10), (0, 10)),
        offspring=offspring,
        clip=False,
        seed=rng,
    )

    _fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(10, 5))
    for angle in np.linspace(0, 180, 20):
        rotated_points = affinity.rotate(
            MultiPoint(points), angle, origin=[0, 0], use_radians=False
        )
        rotated_points = np.array([rpts.coords[0] for rpts in rotated_points.geoms])
        axes[0].scatter(*rotated_points.T)
        inertia_moments_ = inertia_moments(rotated_points)
        axes[1].scatter(angle, inertia_moments_.orientation)
    plt.show()


def test_compute_inertia_moments():
    rng = np.random.default_rng(seed=1)
    offspring = [
        make_uniform(n_samples=100, region=Ellipse((0, 0), 1, 1), seed=rng)
    ] * 2
    points, _, _, _ = make_cluster(
        centers=([0, 0], [10, 0]),
        region=((0, 10), (0, 10)),
        offspring=offspring,
        clip=False,
        seed=rng,
    )
    for angle in np.linspace(0, 180, 5):
        rotated_points = affinity.rotate(
            MultiPoint(points), angle, origin=[0, 0], use_radians=False
        )
        rotated_points = np.array([rpts.coords[0] for rpts in rotated_points.geoms])
        inertia_moments_ = inertia_moments(rotated_points)
        assert len(inertia_moments_.eigenvalues) == 2
        assert len(inertia_moments_.eigenvectors) == 2
        assert len(inertia_moments_.variance_explained) == 2

        assert (inertia_moments_.orientation + 180) % 180 == pytest.approx(
            (angle + 180.000001) % 180, abs=0.01
        )
        assert (inertia_moments_.orientation + 180) % 180 == pytest.approx(
            (angle + 180.000001) % 180, abs=0.01
        )
        assert inertia_moments_.eccentricity == pytest.approx(0.98, abs=0.1)


def test_compute_inertia_moments_3d(caplog):
    rng = np.random.default_rng(seed=1)
    offspring = [rng.normal(size=(100, 3), scale=1)] * 2
    points, _, _, _ = make_cluster(
        centers=([0, 0, 0], [10, 0, 0]),
        region=((0, 10), (0, 10), (0, 10)),
        offspring=offspring,
        clip=False,
        seed=rng,
    )

    inertia_moments_ = inertia_moments(np.array(points))
    assert len(inertia_moments_.eigenvalues) == 3
    assert np.isnan(inertia_moments_.orientation)
    assert np.isnan(inertia_moments_.eccentricity)
    assert caplog.record_tuples == [
        (
            "locan.process.properties.misc",
            logging.WARNING,
            "Orientation and eccentricity have not yet been implemented for 3D.",
        )
    ]


@pytest.mark.parametrize("n_points", [0, 1])
def test_compute_inertia_moments_for_too_few_points(n_points):
    with pytest.raises(TypeError, match="at least 2 points"):
        inertia_moments(np.zeros((n_points, 2)))


def test_distance_to_point(locdata_2d, locdata_3d):
    distances = distance_to_point(locdata=locdata_2d, point=locdata_2d.centroid)
    assert distances.shape == (len(locdata_2d),)
    distances = distance_to_point(
        locdata=locdata_2d.coordinates[:2], point=locdata_2d.centroid
    )
    assert distances.shape == (2,)
    distances = distance_to_point(locdata=locdata_3d, point=locdata_3d.centroid)
    assert distances.shape == (len(locdata_3d),)
    with pytest.raises(ValueError):
        distance_to_point(locdata=locdata_3d, point=locdata_2d.centroid)


def test_distance_to_point_loc_properties(locdata_3d):
    loc_properties = ["position_x", "position_y"]
    distances = distance_to_point(
        locdata=locdata_3d, point=(1, 1), loc_properties=loc_properties
    )
    assert distances == pytest.approx(np.sqrt([0, 16, 5, 29, 10, 32]))
    with pytest.raises(TypeError, match="LocData"):
        distance_to_point(
            locdata=locdata_3d.coordinates, point=(1, 1), loc_properties=loc_properties
        )
