import plotly.figure_factory
import plotly.graph_objects as go

from multipinn.visualization.figures_2d import plot_2d_scatter
from multipinn.visualization.figures_3d import plot_3d_scatter


def save_2Dpoints_html(data, file_name):
    fig = plot_2d_scatter(data[:, 0], data[:, 1], {})
    fig.write_html(file_name + ".html")


def save_3Dpoints_html(data, file_name):
    fig = plot_3d_scatter(data[:, 0], data[:, 1], data[:, 2], {})
    fig.write_html(file_name + ".html")


def save_2Dnormals_html(data, geometry, file_name):
    normals = geometry.boundary_normal(data)
    fig = plotly.figure_factory.create_quiver(
        data[:, 0], data[:, 1], normals[:, 0], normals[:, 1], 1
    )
    style = {
        "layout_xaxis": dict(scaleanchor="y", scaleratio=1),
        "layout_yaxis": dict(scaleanchor="x", scaleratio=1),
    }
    fig.update(style)
    fig.write_html(file_name + ".html")
