"""Keep the native fixed-contribution outputs across four/six-value bindings."""
from __future__ import annotations


def contributor_outputs(values):
    if len(values) == 6:
        # The installed extension adds historical diagnostic IDs/weights at
        # positions 3/4. Positions 1/2 remain the fixed alpha*T_previous result.
        color, point_ids, weights, _, _, radii = values
        return color, point_ids, weights, radii
    if len(values) == 4:
        return values
    raise ValueError(f"Unsupported contributor rasterizer return count: {len(values)}")


def install():
    """Adapt only this process's legacy renderer call, without changing assets."""
    import gaussian_renderer
    from category_priors.object_verification.artifacts import file_digest

    original = gaussian_renderer.GaussianRasterizerMaxContributor
    if original is None:
        raise ImportError("The native contributor rasterizer is unavailable")
    if not getattr(original, "_observation_return_adapter", False):
        class ContributorRasterizer(original):
            _observation_return_adapter = True

            def forward(self, *args, **kwargs):
                return contributor_outputs(super().forward(*args, **kwargs))

        gaussian_renderer.GaussianRasterizerMaxContributor = ContributorRasterizer
    return {
        "source": __file__, "sha256": file_digest(__file__),
        "rule": "fixed_color_ids_weights_and_final_radii_drop_historical_diagnostics",
    }
