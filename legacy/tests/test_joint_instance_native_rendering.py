"""Native forward rules that differ from the idealised EWA reference."""
from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from category_priors.joint_instance.native_rendering import (
    _native_ndc_to_pixel, _native_tile_rectangle, _transform_points,
    camera_at_reconstruction_resolution, native_camera_matrices,
    rasterize_native_gaussians,
)
from category_priors.joint_instance.rendering import PinholeCamera, project_memberships


def _camera(size=9):
    return PinholeCamera(torch.eye(4),
        torch.tensor([[size/2, 0., size/2], [0., size/2, size/2], [0., 0., 1.]]), size, size)


def _rays(xyz, opacity, *, camera=None, pixels=None, covariance=None, chunk=4096):
    xyz = torch.tensor(xyz, dtype=torch.float32)
    covariance = torch.eye(3).repeat(len(xyz), 1, 1)*.01 if covariance is None else covariance
    camera = _camera() if camera is None else camera
    pixels = torch.tensor([[4, 4]]) if pixels is None else torch.tensor(pixels)
    return rasterize_native_gaussians(xyz, covariance, torch.tensor(opacity, dtype=torch.float32),
        [camera], [pixels], principal_point_shift=False, gaussian_chunk_size=chunk)


def test_transform_matches_native_fma_rounding_before_depth_sort():
    # Actual scene0025_01/frame-000000 counterexample at sampled pixel 1119,726:
    # source Gaussian IDs 104185 and 1060785 become a false tie under separate
    # float32 multiply/add. That changes rendered random RGB by 3.13e-4 while
    # visible mass still agrees to 2.7e-6. Preserve the native depth ordering.
    points = torch.tensor([[.9385530948638916, 1.1671525239944458, .261502742767334],
                           [.8959575295448303, 1.2442378997802734, .30110377073287964]])
    depth_row = torch.tensor([[.6438795328140259, .5998182892799377,
                               -.47501277923583984, .44739505648612976]])
    depth = _transform_points(points, depth_row)[:, 0]
    torch.testing.assert_close(depth, torch.tensor([1.6275725364685059, 1.6275722980499268]),
                               atol=0., rtol=0.)
    assert torch.argsort(depth, stable=True).tolist() == [1, 0]


def test_near_plane_culls_centres_at_point_two_but_not_just_beyond():
    rays = _rays([[0., 0., .2], [0., 0., .2001]], [.5, .5])
    assert rays.gaussian_index.tolist() == [1]
    torch.testing.assert_close(rays.weight, torch.tensor([.5]))
    torch.testing.assert_close(rays.residual, torch.tensor([.5]))


@pytest.mark.parametrize("opacity,expected", [(.0039, 0.), (1/255, 1/255), (1., .99)])
def test_native_alpha_cutoff_and_cap(opacity, expected):
    rays = _rays([[0., 0., 1.]], [opacity])
    mass = project_memberships(rays, torch.ones(1, 1))[0, 0]
    torch.testing.assert_close(mass, torch.tensor(expected))
    torch.testing.assert_close(rays.residual[0], torch.tensor(1-expected))


@pytest.mark.parametrize("chunk", [1, 2, 8])
def test_termination_discards_triggering_splat_and_keeps_previous_transmittance(chunk):
    # The second .99 splat would lower T just below 1e-4 in float32.
    # An intervening below-cutoff splat must not alter the result.
    rays = _rays([[0., 0., z] for z in (1., 2., 3., 4.)], [1., 0., 1., .5], chunk=chunk)
    assert rays.gaussian_index.tolist() == [0]
    torch.testing.assert_close(rays.weight, torch.tensor([.99]))
    torch.testing.assert_close(rays.residual, 1-torch.tensor([.99]))


def test_equal_depth_order_is_source_order_and_all_accepted_splats_remain():
    rays = _rays([[0., 0., 1.]]*3, [.6, .2, .8], chunk=1)
    assert rays.gaussian_index.tolist() == [0, 1, 2]
    torch.testing.assert_close(rays.weight, torch.tensor([.6, .08, .256]))
    torch.testing.assert_close(rays.residual, torch.tensor([.064]))


def test_native_half_pixel_centre_and_covariance_low_pass():
    rays = _rays([[0., 0., 1.]], [.5], camera=_camera(10), pixels=[[4, 4], [5, 5]])
    expected = .5*math.exp(-.5*(.5*.5+.5*.5)/(25*.01+.3))
    torch.testing.assert_close(rays.weight, torch.full((2,), expected), atol=2e-7, rtol=1e-6)


def test_ndc_conversion_uses_double_expression_before_float_return():
    values = torch.tensor([[-.9999, -.12345678], [.12345678, .9999]])
    size = torch.tensor([[1296., 968.]])
    expected = torch.tensor([[((float(v)+1.)*float(s)-1.)*.5 for v, s in zip(row, size[0])]
                             for row in values])
    torch.testing.assert_close(_native_ndc_to_pixel(values, size), expected, atol=0., rtol=0.)


def test_tile_rectangle_native_rounding_and_clipping():
    centers = torch.tensor([[14., 14.], [15., 15.], [-16., -16.], [40., 40.]])
    minimum, maximum = _native_tile_rectangle(centers, torch.tensor([2., 2., 1., 2.]), torch.tensor([2, 2]))
    assert minimum.tolist() == [[0, 0], [0, 0], [0, 0], [2, 2]]
    assert maximum.tolist() == [[1, 1], [2, 2], [0, 0], [2, 2]]
    # +16 then -1 can round differently from +15 at a tile boundary.
    edge = torch.nextafter(torch.tensor(15.), torch.tensor(-float("inf")))
    edge = torch.nextafter(edge, torch.tensor(-float("inf")))
    _, rounded_maximum = _native_tile_rectangle(torch.stack((edge, edge))[None],
                                                torch.tensor([2.]), torch.tensor([2, 2]))
    assert rounded_maximum.tolist() == [[2, 2]]


def test_covariance_is_rotated_into_camera_space_and_consumes_upper_triangle():
    camera = _camera(11)
    camera.world_to_camera[:3, :3] = torch.tensor([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
    covariance = torch.tensor([[[.04, .006, 0.], [9., .01, 0.], [8., 7., .02]]])
    rays = _rays([[0., 0., 1.]], [.7], camera=camera, pixels=[[6, 6]], covariance=covariance)
    # R [[.04,.006],[.006,.01]] R^T = [[.01,-.006],[-.006,.04]].
    screen = torch.tensor([[30.25*.01+.3, -30.25*.006], [-30.25*.006, 30.25*.04+.3]])
    expected = .7*torch.exp(-.5*(torch.ones(2) @ torch.linalg.inv(screen) @ torch.ones(2)))
    torch.testing.assert_close(rays.weight[0], expected, atol=2e-7, rtol=1e-6)


def test_offscreen_centre_keeps_native_tile_support_and_clamps_covariance_jacobian():
    covariance = torch.diag(torch.tensor([.01, .01, .1]))[None]
    rays = _rays([[2., 0., 1.]], [.8], pixels=[[8, 4]], covariance=covariance)
    # Screen centre x is ~13 (outside the image). The covariance Jacobian uses
    # x/z=1.3, while the projected centre is never clamped to the FoV.
    center_x = ((torch.tensor(2.)/(torch.tensor(1.)+1e-7)).double()+1.)*4.5-.5
    variance_x = 4.5**2*(.01+1.3**2*.1)+.3
    expected = .8*math.exp(-.5*(float(center_x.float())-8)**2/variance_x)
    assert rays.gaussian_index.tolist() == [0]
    torch.testing.assert_close(rays.weight[0], torch.tensor(expected), atol=2e-7, rtol=2e-6)


def test_reconstruction_resize_preserves_fov_and_original_principal_point_policy():
    camera = _camera(100)
    camera.intrinsics[0, 2], camera.intrinsics[1, 2] = 41., 47.
    resized = camera_at_reconstruction_resolution(camera, {"resolution": 2})
    assert (resized.width, resized.height) == (50, 50)
    assert resized.intrinsics[0, 0] == 25.
    assert resized.intrinsics[0, 2] == 41.
    _, centered, _, _ = native_camera_matrices(resized, principal_point_shift=False)
    _, shifted, _, _ = native_camera_matrices(resized, principal_point_shift=True)
    assert centered[0, 2] == 0.
    torch.testing.assert_close(shifted[0, 2], torch.tensor(2*(41-25)/50))
