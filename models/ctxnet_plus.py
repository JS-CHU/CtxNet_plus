import math

import torch
from pytorch3d.common.workaround import symeig3x3
from pytorch3d.ops import knn_points, sample_farthest_points
from torch import nn
from torch.nn import functional as F


PATCH_SIZE = 32
NORMAL_K = 16
MATCH_COUNT = 32
SIGMA = 0.01
NEWTON_EPS = 1e-6
LATENT_DIM = 512
CONTEXT_WIDTHS = (64, 128, 256)
CONTEXT_DIM = sum(CONTEXT_WIDTHS)

VIPC_REFINER_CONFIG = {
    "fap_width": 192,
    "fac_width": 256,
    "bilinear_rank": 12,
    "cue_gain": 48.0,
    "pisn_width_factor": 2,
    "pisn_patch_width_factor": 2,
    "pisn_decoder_widths": (3072, 1792, 576),
    "context_width_factor": 2,
    "refinement_width_factor": 4,
    "rigid_gain": 8.0,
}


def gather(points, indices):
    batch = torch.arange(points.shape[0], device=points.device)
    return points[batch.view(-1, *([1] * (indices.ndim - 1))), indices]


def squared_distances(x, y):
    x2 = x.square().sum(-1, keepdim=True)
    y2 = y.square().sum(-1, keepdim=True).transpose(1, 2)
    return torch.baddbmm(x2 + y2, x, y.transpose(1, 2), alpha=-2).clamp_min_(0)


@torch.no_grad()
def patch_indices_and_normals(points):
    with torch.autocast("cuda", enabled=False):
        indices = knn_points(points, points, K=PATCH_SIZE).idx
        neighbors = gather(points, indices[..., :NORMAL_K])
        centered = neighbors - neighbors.mean(dim=-2, keepdim=True)
        covariance = centered.transpose(-2, -1) @ centered / NORMAL_K
        variance = covariance.diagonal(dim1=-2, dim2=-1).sum(-1)

        covariance = covariance / variance.clamp_min(1e-20)[..., None, None]
        _, eigenvectors = symeig3x3(covariance)
        normal = eigenvectors[..., 0]
        direction = normal.new_tensor([0.0, 0.0, 1.0])
        normal = torch.where((variance > 1e-20).unsqueeze(-1), normal, direction)
        outward = points - points.mean(dim=1, keepdim=True)
        oriented = torch.where((normal * outward).sum(-1, keepdim=True) < 0, -normal, normal)
    return indices, normal, oriented


def skew_symmetric(axis):
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).unflatten(-1, (3, 3))


def align_normal_to_z(normal):
    z = normal.new_tensor([0.0, 0.0, 1.0])
    cross = torch.linalg.cross(normal, z.expand_as(normal))
    sin_theta = cross.norm(dim=-1, keepdim=True)
    axis = torch.where(
        sin_theta > 1e-7,
        cross / sin_theta.clamp_min(1e-7),
        normal.new_tensor([1.0, 0.0, 0.0]),
    )
    cos_theta = normal[..., 2, None, None].clamp(-1, 1)
    identity = torch.eye(3, dtype=normal.dtype, device=normal.device)
    return (
        cos_theta * identity
        + (1 - cos_theta) * axis.unsqueeze(-1) * axis.unsqueeze(-2)
        + sin_theta.unsqueeze(-1) * skew_symmetric(axis)
    )


def rotation_around_z(angle):
    cos, sin = angle.cos(), angle.sin()
    zero, one = torch.zeros_like(cos), torch.ones_like(cos)
    return torch.stack((cos, -sin, zero, sin, cos, zero, zero, zero, one), dim=-1).unflatten(
        -1, (3, 3)
    )


def reflect_in_plane(points, angle):
    normal = torch.stack((angle.cos(), angle.sin(), torch.zeros_like(angle)), dim=-1)
    normal = normal.unsqueeze(-2)
    return points - 2 * (points * normal).sum(-1, keepdim=True) * normal


def truncated_offsets(points):
    erf_max = math.erf(3 / math.sqrt(2))
    uniform = torch.empty_like(points[..., :1]).uniform_(-erf_max, erf_max)
    return uniform.erfinv_() * (math.sqrt(2) * SIGMA)


class PatchEncoder(nn.Module):
    def __init__(self, width_factor=1):
        super().__init__()
        first, second, third = (c * width_factor for c in (32, 64, 128))
        self.layer1 = nn.Linear(3, first)
        self.layer2 = nn.Linear(first, second)
        self.layer3 = nn.Linear(second, third)
        self.output = nn.Linear(first + second + third, third)

    def forward(self, patch):
        first = F.leaky_relu(self.layer1(patch), 0.2)
        second = F.leaky_relu(self.layer2(first), 0.2)
        third = F.leaky_relu(self.layer3(second).max(dim=-2).values, 0.2)
        pooled = torch.cat((first.max(dim=-2).values, second.max(dim=-2).values, third), dim=-1)
        return self.output(pooled)


class NeuralField(nn.Module):
    def __init__(self, width_factor=1):
        super().__init__()
        first, second, third = (c * width_factor for c in (128, 64, 32))
        self.query = nn.Linear(3, first, bias=False)
        self.condition = nn.Linear(first, first)
        self.decoder = nn.Sequential(
            nn.LeakyReLU(0.2),
            nn.Linear(first, second),
            nn.LeakyReLU(0.2),
            nn.Linear(second, third),
            nn.LeakyReLU(0.2),
            nn.Linear(third, 1),
        )

    def forward(self, points, features):
        return self.decoder(self.query(points) + self.condition(features).unsqueeze(-2))


class DisplacementMLP(nn.Module):
    def __init__(self, input_dim, width_factor=1, hidden_widths=None):
        super().__init__()
        widths = (512 * width_factor, 256 * width_factor, 64 * width_factor) if hidden_widths is None else hidden_widths
        if len(widths) != 3 or any(width < 4 or width % 4 for width in widths):
            raise ValueError("each displacement width must be a positive multiple of four")
        wide, middle, narrow = widths
        self.layers = nn.Sequential(
            nn.Conv1d(input_dim, wide, 1, bias=False),
            nn.GroupNorm(4, wide),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Conv1d(wide, middle, 1, bias=False),
            nn.GroupNorm(4, middle),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            nn.Conv1d(middle, narrow, 1, bias=False),
            nn.GroupNorm(4, narrow),
            nn.LeakyReLU(0.2),
            nn.Conv1d(narrow, 3, 1),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features):
        return self.layers(features.transpose(1, 2)).transpose(1, 2).float()


class EdgeConv(nn.Module):


    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.linear = nn.Linear(2 * in_channels, out_channels, bias=False)
        self.norm = nn.GroupNorm(4, out_channels)

    def pool(self, edges):
        normalized = self.norm(edges.permute(0, 3, 1, 2))
        return F.leaky_relu(normalized.max(dim=-1).values.transpose(1, 2), 0.2)

    def forward(self, points, indices):
        delta, center = self.linear.weight.chunk(2, dim=-1)
        neighbor_projection = F.linear(points, delta)
        center_projection = F.linear(points, center - delta)
        edges = gather(neighbor_projection, indices) + center_projection.unsqueeze(-2)
        return self.pool(edges)


class DGCNN(nn.Module):
    def __init__(self, input_dim, widths):
        super().__init__()
        self.first = EdgeConv(input_dim, widths[0])
        self.second = EdgeConv(widths[0], widths[1])
        self.last = EdgeConv(widths[1], widths[2])

    def forward(self, points, indices, canonical_patches=None):
        if canonical_patches is None:
            first = self.first(points, indices)
        else:

            delta, center = self.first.linear.weight.chunk(2, dim=-1)
            projected = F.linear(canonical_patches, delta) + F.linear(points, center).unsqueeze(-2)
            first = self.first.pool(projected)
        second = self.second(first, indices)
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            graph = second.float()

            updated = squared_distances(graph, graph).topk(
                PATCH_SIZE, largest=False, sorted=False
            ).indices
        last = self.last(second, updated)
        return torch.cat((first, second, last), dim=-1)


class PISN(nn.Module):
    def __init__(
        self, fusion_width, cue_gain, width_factor, context_dim, bilinear_rank, patch_width_factor, decoder_widths,
    ):
        super().__init__()
        self.fusion_width = fusion_width
        self.bilinear_rank = bilinear_rank
        self.cue_gain = cue_gain
        self.patch_encoder = PatchEncoder(patch_width_factor)
        self.field = NeuralField(patch_width_factor)
        shape_widths = tuple(c * width_factor for c in (32, 64, 160))
        shape_dim = sum(shape_widths)
        self.shape_encoder = DGCNN(7, shape_widths)
        self.proj_implicit = nn.Linear(128 * patch_width_factor, shape_dim)
        self.proj_shape = nn.Linear(shape_dim, fusion_width * bilinear_rank)
        self.proj_global = nn.Linear(LATENT_DIM, fusion_width * bilinear_rank)
        self.proj_observed = nn.Linear(context_dim, fusion_width * bilinear_rank, bias=False)
        nn.init.zeros_(self.proj_observed.weight)
        self.shape_decoder = DisplacementMLP(shape_dim + fusion_width, hidden_widths=decoder_widths)

    @staticmethod
    def canonical_patches(points, indices, center_normals):
        centered = gather(points, indices) - points.unsqueeze(-2)
        radius = centered.norm(dim=-1, keepdim=True).amax(dim=-2, keepdim=True).clamp_min(1e-8)
        alignment = align_normal_to_z(center_normals)
        return centered @ alignment.transpose(-2, -1) / radius, radius, alignment

    def surface_loss(self, partial, indices, normals, oriented):
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            canonical, _, alignment = self.canonical_patches(partial, indices, oriented)
            neighbors = gather(normals, indices)
            agrees = (neighbors * oriented.unsqueeze(-2)).sum(-1, keepdim=True) >= 0
            neighbors = torch.where(agrees, neighbors, -neighbors)
            neighbors = neighbors @ alignment.transpose(-2, -1)
            angles = torch.rand_like(canonical[..., 0, 0]) * (2 * math.pi)
            rotation = rotation_around_z(angles).transpose(-2, -1)
            planes = torch.rand_like(angles) * math.pi
            canonical = reflect_in_plane(canonical @ rotation, planes)
            normals = reflect_in_plane(neighbors @ rotation, planes)
            offsets = truncated_offsets(canonical)
            queries = canonical + offsets * normals
        sdf = self.field(queries, self.patch_encoder(canonical))
        return F.mse_loss(sdf.float(), offsets)

    def coarse_cues(self, coarse, indices, oriented):
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            canonical, radius, alignment = self.canonical_patches(coarse, indices, oriented)
        with torch.no_grad():
            features = self.patch_encoder(canonical)
        with torch.enable_grad():
            query = canonical.detach().requires_grad_(True)
            sdf = self.field(query, features.detach()).float()
            gradient, = torch.autograd.grad(sdf, query, torch.ones_like(sdf))

        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            gradient = gradient.float()
            step = -sdf * gradient / (gradient.square().sum(-1, keepdim=True) + NEWTON_EPS)
            step = step * (3 * SIGMA / step.norm(dim=-1, keepdim=True).clamp_min(3 * SIGMA))
            vectors = (step @ alignment) * radius
            values = torch.cat((sdf * radius, vectors), dim=-1).flatten(1, 2)
            flat_indices = indices.flatten(1).unsqueeze(-1)
            counts = coarse.new_zeros((*coarse.shape[:2], 1))
            counts.scatter_add_(1, flat_indices, torch.ones_like(flat_indices, dtype=coarse.dtype))
            cues = coarse.new_zeros((*coarse.shape[:2], 4)).scatter_add(
                1, flat_indices.expand_as(values), values
            )
            cues = cues / counts.clamp_min(1)
        return features, cues

    def forward(self, partial, coarse, latent, partial_geometry, partial_features):
        surface = self.surface_loss(partial, *partial_geometry) if self.training else None
        indices, _, normal = patch_indices_and_normals(coarse)
        implicit, cues = self.coarse_cues(coarse, indices, normal)

        spatial = self.shape_encoder(torch.cat((coarse, cues * self.cue_gain), dim=-1), indices)

        interacted = self.proj_shape(spatial * self.proj_implicit(implicit))


        observed = partial_features.amax(dim=1)
        global_partial = self.proj_global(latent) + self.proj_observed(observed)
        augmented = interacted * global_partial.unsqueeze(1)
        pooled = augmented.unflatten(-1, (self.fusion_width, self.bilinear_rank)).sum(dim=-1)
        corrected = coarse + self.shape_decoder(torch.cat((pooled, spatial), dim=-1))
        return corrected, surface


class RigidPatchTransform(nn.Module):
    def __init__(self, gain=1.0):
        super().__init__()
        self.gain = gain
        self.shared = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 256))
        self.rotation = self.angle_head()
        self.symmetry = self.angle_head()

    @staticmethod
    def angle_head():
        return nn.Sequential(
            nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 16), nn.ReLU(), nn.Linear(16, 1)
        )

    def encode_patch(self, points):
        return F.relu(self.shared(points * self.gain).max(dim=-2).values)

    def angle(self, patch, head):
        return head(self.encode_patch(patch)).squeeze(-1).float() * self.gain

    def forward(self, points, indices, normal):
        with torch.autocast("cuda", enabled=False):
            alignment = align_normal_to_z(normal)
            patch = gather(points, indices) - points.unsqueeze(-2)
            patch = patch @ alignment.transpose(-2, -1)
        phi = self.angle(patch, self.rotation)
        with torch.autocast("cuda", enabled=False):
            rotation = rotation_around_z(phi)
            patch = patch @ rotation.transpose(-2, -1)
        psi = self.angle(patch, self.symmetry)
        return reflect_in_plane(patch, psi), alignment, rotation


class CRef(nn.Module):
    def __init__(self, fusion_width, rigid_gain, context_width_factor, refinement_width_factor, bilinear_rank):
        super().__init__()
        self.fusion_width = fusion_width
        self.bilinear_rank = bilinear_rank
        self.rigid = RigidPatchTransform(rigid_gain)
        widths = tuple(width * context_width_factor for width in CONTEXT_WIDTHS)
        context_dim = sum(widths)
        self.encoder = DGCNN(3, widths)
        self.proj_q = nn.Linear(context_dim, fusion_width * bilinear_rank)
        self.proj_k = nn.Linear(context_dim, fusion_width * bilinear_rank)
        self.refinement = DisplacementMLP(context_dim + fusion_width + LATENT_DIM, refinement_width_factor)

    def encode_partial(self, partial, geometry):
        neighbors, _, normal = geometry
        patch, _, _ = self.rigid(partial, neighbors, normal)
        return self.encoder(partial, neighbors, patch)

    @staticmethod
    @torch.no_grad()
    def match(query, partial, fq, fp):
        with torch.autocast("cuda", enabled=False):
            scores = squared_distances(query, partial).neg_().exp_()
            cosine = F.normalize(fq.float(), dim=-1) @ F.normalize(fp.float(), dim=-1).transpose(1, 2)
            scores.add_(cosine.exp_())
            return scores.topk(MATCH_COUNT, sorted=False).indices

    def forward(self, partial, adapted, latent, fp):
        merged = torch.cat((partial, adapted), dim=1)
        with torch.no_grad():
            _, indices = sample_farthest_points(merged, K=adapted.shape[1])
        query = gather(merged, indices)
        movable = indices >= partial.shape[1]

        query_neighbors, _, query_normal = patch_indices_and_normals(query)
        q_patch, alignment, rotation = self.rigid(query, query_neighbors, query_normal)
        fq = self.encoder(query, query_neighbors, q_patch)

        matches = self.match(query, partial, fq, fp)
        projected_query = self.proj_q(fq).unflatten(-1, (self.fusion_width, self.bilinear_rank))
        offsets = torch.arange(len(fp), device=fp.device) * fp.shape[1]
        bags = (matches + offsets[:, None, None]).flatten(0, 1)
        mean_features = F.embedding_bag(bags, fp.flatten(0, 1), mode="mean")
        reference = self.proj_k(mean_features.unflatten(0, query.shape[:2]))
        reference = reference.unflatten(-1, (self.fusion_width, self.bilinear_rank))
        augmentation = (projected_query * reference).sum(dim=-1)
        global_feature = latent.unsqueeze(1).expand(-1, query.shape[1], -1)
        decoder_input = torch.cat((augmentation, fq, global_feature), dim=-1)
        displacement = self.refinement(decoder_input)
        with torch.autocast("cuda", enabled=False):
            displacement = (displacement.unsqueeze(-2) @ rotation @ alignment).squeeze(-2)
        return torch.where(movable.unsqueeze(-1), query + displacement, query)


class CtxNetPlus(nn.Module):
    def __init__(
        self, fap_width, fac_width, bilinear_rank, cue_gain, pisn_width_factor, context_width_factor,
        refinement_width_factor, rigid_gain, pisn_patch_width_factor, pisn_decoder_widths,
    ):
        super().__init__()
        self.pisn = PISN(
            fap_width, cue_gain, pisn_width_factor, CONTEXT_DIM * context_width_factor,
            bilinear_rank, pisn_patch_width_factor, pisn_decoder_widths,
        )
        self.cref = CRef(fac_width, rigid_gain, context_width_factor, refinement_width_factor, bilinear_rank)

    def forward(self, partial, coarse, latent):
        partial_geometry = patch_indices_and_normals(partial)
        partial_features = self.cref.encode_partial(partial, partial_geometry)
        adapted, surface = self.pisn(partial, coarse, latent, partial_geometry, partial_features)
        refined = self.cref(partial, adapted, latent, partial_features)
        return refined, adapted, surface
