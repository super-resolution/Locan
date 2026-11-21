import matplotlib.pyplot as plt  # this import is needed for interactive tests
import numpy as np
import pytest

from locan import scatter_3d_mpl


def test_scatter_3d_mpl(locdata_3d):
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    scatter_3d_mpl(locdata_3d, ax=ax, text_kwargs=dict(color="r"), color="r")
    # plt.show()

    plt.close("all")


def test_scatter_3d_mpl_empty(locdata_empty):
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    scatter_3d_mpl(locdata_empty, ax=ax)
    # plt.show()

    plt.close("all")


def test_scatter_3d_mpl_single(locdata_single_localization, caplog):
    fig = plt.figure()
    fig.add_subplot(projection="3d")
    scatter_3d_mpl(locdata_single_localization)
    log_msg = (
        "locan.visualize.render_mpl.render3d",
        30,
        "Locdata carries a single localization.",
    )
    assert log_msg in caplog.record_tuples
    # plt.show()

    plt.close("all")


def test_scatter_3d_mpl_loc_properties(locdata_3d):
    loc_properties = ["position_y", "frame", "intensity"]
    expected = locdata_3d.data[loc_properties].to_numpy()
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    scatter_3d_mpl(locdata_3d, ax=ax, loc_properties=loc_properties)
    assert np.array_equal([text.get_position_3d() for text in ax.texts], expected)
    assert [ax.get_xlabel(), ax.get_ylabel(), ax.get_zlabel()] == loc_properties
    # plt.show()

    plt.close("all")


@pytest.mark.parametrize(
    "fixture_name, loc_properties",
    [
        ("locdata_3d", ["position_x", "position_y"]),
        ("locdata_2d", None),
    ],
)
def test_scatter_3d_mpl_wrong_number_of_loc_properties(
    request, fixture_name, loc_properties
):
    locdata = request.getfixturevalue(fixture_name)
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    with pytest.raises(ValueError, match="requires 3 `loc_properties`"):
        scatter_3d_mpl(locdata, ax=ax, loc_properties=loc_properties)

    plt.close("all")
