import torch
from torch import Tensor, nn
from torch.nn import functional as F


def task_edges(task_features: Tensor, descriptor_dim: int, k_task: int) -> tuple[Tensor, Tensor]:
    """Symmetric KNN edges with cosine similarity and condition distance."""
    if k_task < 0:
        raise ValueError("k_task cannot be negative")
    z = task_features[:, :descriptor_dim]
    conditions = task_features[:, descriptor_dim:]
    norm = z.norm(dim=1)
    similarity = (z @ z.T) / (norm[:, None] * norm[None, :] + 1e-12)
    similarity.fill_diagonal_(-torch.inf)
    k = min(k_task, max(0, len(z) - 1))
    neighbors = similarity.argsort(dim=1, descending=True, stable=True)[:, :k]
    adjacent = torch.zeros_like(similarity, dtype=torch.bool)
    adjacent.scatter_(1, neighbors, True)
    src, dst = (adjacent | adjacent.T).nonzero(as_tuple=True)
    distance = (conditions[src] - conditions[dst]).norm(dim=1)
    attrs = torch.stack((similarity[src, dst], distance), dim=1)
    return torch.stack((src, dst)), attrs


def _incoming_softmax(score: Tensor, dst: Tensor, nodes: int) -> Tensor:
    # Normalize independently for each receiver and attention head.
    shape = (nodes, score.shape[1])
    maxima = score.new_full(shape, -torch.inf)
    maxima.scatter_reduce_(0, dst[:, None].expand_as(score), score.detach(), reduce="amax")
    weights = (score - maxima[dst]).exp()
    totals = score.new_zeros(shape).index_add_(0, dst, weights)
    return weights / totals[dst]


class RelationAttention(nn.Module):
    def __init__(self, width: int, heads: int, edge_dim: int):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.sender = nn.Linear(width, width, bias=False)
        self.receiver = nn.Linear(width, width, bias=False)
        self.edge = nn.Linear(edge_dim, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.attention = nn.Parameter(torch.empty(heads, 3 * self.head_dim))
        nn.init.xavier_uniform_(self.attention)

    def forward(self, source: Tensor, target: Tensor, links: Tensor, attrs: Tensor) -> Tensor:
        src, dst = links
        output = torch.zeros_like(target)
        if src.numel() == 0:
            return output
        shape = (-1, self.heads, self.head_dim)
        # Split the linear score to avoid duplicating node features per edge.
        a_t, a_s, a_e = self.attention.chunk(3, dim=-1)
        recv = (self.receiver(target).view(shape) * a_t).sum(-1)
        send = (self.sender(source).view(shape) * a_s).sum(-1)
        edge = (self.edge(attrs).view(shape) * a_e).sum(-1)
        score = F.leaky_relu(recv[dst] + send[src] + edge, negative_slope=0.2)
        weights = _incoming_softmax(score, dst, len(target))
        messages = self.value(source).view(shape)[src] * weights.unsqueeze(-1)
        return output.index_add_(0, dst, messages.flatten(1))


class GraphLayer(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.self_map = nn.Linear(width, width, bias=False)
        self.task_task = RelationAttention(width, heads, 2)
        self.task_operator = RelationAttention(width, heads, 5)
        self.operator_task = RelationAttention(width, heads, 5)

    def forward(
        self, tasks: Tensor, operators: Tensor, tt_links: Tensor, tt_attrs: Tensor,
        links: Tensor, edge_attr: Tensor,
    ) -> tuple[Tensor, Tensor]:
        tt = self.task_task(tasks, tasks, tt_links, tt_attrs)
        to = self.task_operator(tasks, operators, links, edge_attr)
        ot = self.operator_task(operators, tasks, links.flip(0), edge_attr)
        return F.elu(self.self_map(tasks) + tt + ot), F.elu(self.self_map(operators) + to)


def _head(inputs: int, width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, width), nn.ELU(), nn.Linear(width, 1))


class GraphSelector(nn.Module):
    """Use the last task and its final n_candidates links for the two readouts."""

    def __init__(
        self, descriptor_dim: int, condition_dim: int = 8, width: int = 64,
        heads: int = 4, temperature: float = 1.0,
    ):
        super().__init__()
        if width < 1 or heads < 1 or width % heads:
            raise ValueError("Graph width must be a positive multiple of the head count")
        if temperature <= 0:
            raise ValueError("Temperature must be positive")
        self.descriptor_dim = descriptor_dim
        self.temperature = temperature
        self.task_projection = nn.Linear(descriptor_dim + condition_dim, width)
        self.operator_projection = nn.Linear(descriptor_dim + 5, width)
        self.layers = nn.ModuleList([GraphLayer(width, heads) for _ in range(2)])
        self.inheritance = _head(2 * width + 5, width)
        self.consolidation = _head(2 * width + 6, width)

    def forward(
        self, task_features: Tensor, operator_features: Tensor, links: Tensor,
        edge_attr: Tensor, k_task: int = 20, n_candidates: int = 4,
    ) -> tuple[Tensor, Tensor]:
        if links.shape != (2, len(edge_attr)) or edge_attr.shape != (len(edge_attr), 5):
            raise ValueError("Expected links [2, E] and edge_attr [E, 5]")
        if not 1 <= n_candidates <= min(len(edge_attr), len(operator_features)):
            raise ValueError("Invalid number of candidates")
        selected = slice(-n_candidates, None)
        if not (links[0, selected] == len(task_features) - 1).all():
            raise ValueError("Candidate edges must originate at the last task")
        tt_links, tt_attrs = task_edges(task_features, self.descriptor_dim, k_task)
        tasks = F.elu(self.task_projection(task_features))
        operators = F.elu(self.operator_projection(operator_features))
        for layer in self.layers:
            tasks, operators = layer(tasks, operators, tt_links, tt_attrs, links, edge_attr)
        joint = torch.cat((
            tasks[-1].expand(n_candidates, -1),
            operators[links[1, selected]],
            edge_attr[selected],
        ), dim=1)
        logits = self.inheritance(joint).squeeze(-1)
        alpha = torch.softmax(logits / self.temperature, dim=0)
        gate_input = torch.cat((joint, alpha[:, None]), dim=1)
        beta = self.consolidation(gate_input).squeeze(-1).sigmoid()
        return alpha, beta
