import torch

from category_priors.joint_instance.rendering import PinholeCamera
from category_priors.joint_instance.types import RayBundle
from category_priors.instance_formation.gaussians import GaussianState
from category_priors.instance_formation.model import GaussianMembershipDecoder
from category_priors.instance_formation.rendering import concatenate_rays, lift_features, pixel_grid, sample_image_features
from category_priors.instance_formation.streaming import StreamingMembershipAccumulator


def test_streamed_two_views_match_full_lifting_scores_and_unobserved_decode():
    """Given CPU contributor tables exercise accumulation, not the CUDA backend."""
    torch.manual_seed(3)
    state = GaussianState(torch.tensor([[0., 0., 1.], [.1, 0, 1.], [0, .1, 1.],
                                        [.2, .2, 1.], [.4, .3, 1.]]),
                          torch.zeros(5, 3), torch.tensor([[1., 0, 0, 0]] * 5),
                          torch.zeros(5), torch.zeros(5, 1, 3))
    cameras = [PinholeCamera(torch.eye(4), torch.eye(3), 3, 2, index) for index in range(2)]
    maps = [torch.arange(18, dtype=torch.float32).reshape(3, 2, 3) / 10,
            torch.arange(18, dtype=torch.float32).flip(0).reshape(3, 2, 3) / 7]
    bundles = [
        RayBundle(torch.tensor([0, 0, 1, 2, 2, 3, 4, 5]),
                  torch.tensor([0, 1, 1, 2, 3, 0, 2, 3]),
                  torch.tensor([.6, .2, .5, .4, .3, .7, .2, .8]),
                  torch.tensor([.2, .5, .3, .3, .8, .2]), torch.zeros(6, dtype=torch.long)),
        RayBundle(torch.tensor([0, 0, 1, 1, 2, 3, 4, 4, 5]),
                  torch.tensor([0, 2, 1, 3, 2, 3, 0, 3, 1]),
                  torch.tensor([.1, .5, .2, .4, .4, .6, .2, .5, .7]),
                  torch.tensor([.4, .4, .6, .4, .3, .3]), torch.ones(6, dtype=torch.long)),
    ]

    class GivenContributions:
        def __init__(self):
            self.prepared = []
            self.blocks = []

        def prepare_contributions(self, state, camera):
            self.prepared.append(camera.view_index)
            return camera.view_index

        def contributions(self, state, camera, pixels, *, projection):
            assert projection == camera.view_index
            self.blocks.append(pixels.clone())
            original = bundles[projection]
            pixel_ids = pixels[:, 1] * camera.width + pixels[:, 0]
            reverse = torch.full((6,), -1, dtype=torch.long)
            reverse[pixel_ids] = torch.arange(len(pixel_ids))
            selected = reverse[original.ray_index] >= 0
            return RayBundle(reverse[original.ray_index[selected]], original.gaussian_index[selected],
                             original.weight[selected], original.residual[pixel_ids], original.view_index[pixel_ids])

    renderer = GivenContributions()
    loaded = []
    accumulator = StreamingMembershipAccumulator(5, 3, storage_device="cpu", edge_chunk_size=3)
    for index, camera in enumerate(cameras):
        def provide(index=index):
            loaded.append(index)
            return maps[index]
        accumulator.add_view(state, camera, provide, renderer=renderer, pixel_chunk_size=2)
    assert renderer.prepared == loaded == [0, 1]
    assert all(len(block) <= 2 for block in renderer.blocks)
    assert accumulator.num_pixels == 12
    all_features = torch.cat([sample_image_features(f, pixel_grid(c), c.width, c.height)
                              for f, c in zip(maps, cameras)])
    ids, features, support = lift_features(concatenate_rays(bundles), all_features, 5)
    expected_features = torch.zeros(5, 3)
    expected_support = torch.zeros(5)
    expected_features[ids], expected_support[ids] = features, support
    torch.testing.assert_close(accumulator.support, expected_support)
    torch.testing.assert_close(accumulator.feature_sum,
                               expected_features * expected_support[:, None])

    decoder = GaussianMembershipDecoder(mask_dim=3, geometry_dim=4)
    embeddings = torch.randn(5, 3)
    class_logits = torch.randn(1, 5, 4)
    evidence = torch.zeros(5, 5)
    evidence[4, 4] = 6  # An unobserved Gaussian can be explained by shape evidence.
    decoded_ids = []

    def shape_block(ids):
        decoded_ids.extend(ids.tolist())
        return evidence[ids]

    result = accumulator.decode(state, decoder, embeddings, class_logits,
                                shape_evidence=shape_block, gaussian_chunk_size=2, topk=4)
    assert decoded_ids == list(range(5))
    dense = decoder(state, torch.arange(5), expected_features, expected_support,
                    embeddings, shape_evidence=evidence).softmax(-1)
    confidence, owners = dense.max(-1)
    top_values, top_owners = dense.topk(4, dim=-1)
    torch.testing.assert_close(result.confidence, confidence)
    assert torch.equal(result.owners, owners)
    assert torch.equal(result.topk_owners, top_owners)
    torch.testing.assert_close(result.topk_probabilities, top_values)
    assert result.topk_probabilities.shape == (5, 4)
    assert result.observed_gaussians == 4
    assert result.owners[4] == 5 and result.support[4] == 0
    scores, classes = class_logits[0].sigmoid().max(-1)
    expected_scores = torch.zeros(5)
    for query in range(5):
        assigned = owners == query + 1
        if assigned.any():
            expected_scores[query] = scores[query] * confidence[assigned].mean()
    torch.testing.assert_close(result.instance_scores, expected_scores)
    torch.testing.assert_close(result.probability_sums, dense.sum(0))
    assert torch.equal(result.owner_counts, torch.bincount(owners, minlength=6))
    assert torch.equal(result.class_ids, classes)

    unknown = accumulator.decode(state, decoder, embeddings, class_logits,
                                 shape_evidence=evidence, gaussian_chunk_size=2, unobserved="unknown")
    assert unknown.owners[4] == 0 and unknown.confidence[4] == 1
    v1_logits = torch.cat((class_logits, torch.ones(1, 5, 1) * 10), -1)
    v1 = accumulator.decode(state, decoder, embeddings, v1_logits,
                            gaussian_chunk_size=2, label_mode="softmax")
    torch.testing.assert_close(v1.class_scores, v1_logits[0].softmax(-1)[:, :-1].max(-1).values)
