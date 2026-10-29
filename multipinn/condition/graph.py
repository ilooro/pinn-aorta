import torch


class InsufficientPointsError(ValueError):
    def __init__(self, minimum, *args):
        super().__init__(args)
        self.minimum = minimum


def lambda_edge_index(k):
    return lambda nodes: create_edge_index(nodes, k)


def create_edge_index(nodes, k):
    nodes = nodes.detach()
    num_nodes = nodes.shape[0]
    if num_nodes < k + 1:
        raise InsufficientPointsError(k + 1, f"Need at least {k + 1} points")
    # distances = torch.cdist(nodes, nodes)  # Shape: (num_nodes, num_nodes)
    # nearest_indices = torch.argsort(distances, dim=1)[:, 1 : k + 1]
    # cdist take N^2 memory. So we use slower approach, that use N*k + N memory
    nearest_indices = []
    for i in range(num_nodes):
        distances = torch.norm(nodes - nodes[i], dim=1)
        # Get the indices of the k nearest neighbors (excluding the node itself)
        nearest_indices.append(torch.argsort(distances)[1 : k + 1])
        del distances
    nearest_indices = torch.stack(nearest_indices)
    # Shape: (num_nodes, k)
    source_nodes = torch.arange(num_nodes).view(-1, 1).expand(-1, k)
    # Shape: (num_nodes, k)
    edge_index = torch.stack((source_nodes.flatten(), nearest_indices.flatten()), dim=0)
    # Shape: (2, num_nodes * k)
    return edge_index


def __check_graph(edge_index):
    # edge_index = edge_index[:, torch.argsort(edge_index[0])]
    k = edge_index[0].bincount()  # Count occurrences of each node in the edges
    k = k[edge_index[1]]  # Get the count for each neighbor
    return torch.max(k) == torch.min(k)


def __construct_matrix(edge_index, arg):
    num_nodes = torch.max(edge_index) + 1  # Get the number of nodes
    # Create a mask to gather neighbors for each node
    source_indices = edge_index[0]
    target_indices = edge_index[1]
    delta_arg = arg[target_indices] - arg[source_indices]
    # Shape: (num_edges, variables_dim)
    # Now we need to reshape delta_arg to (V, k, variables_dim)
    result = delta_arg.view(num_nodes, -1, arg.shape[1])
    return result


def graph_diff_stacked(edge_index, arg, value_stacked):
    A = __construct_matrix(edge_index, arg)
    B = __construct_matrix(edge_index, value_stacked)
    grad, residuals, rank, s = torch.linalg.lstsq(A, B)
    return grad


def graph_diff(edge_index, arg, *values):
    value_stacked = torch.stack(values, dim=1)
    grad = graph_diff_stacked(edge_index, arg, value_stacked)
    return torch.unbind(grad, 2)


def __graph_diff_explicit(edge_index, arg, value):
    # Assuming arg and value are tensors of shape [num_nodes, dim]
    A = []
    B = []
    for i in range(torch.max(edge_index) + 1):
        delta_arg = []
        delta_value = []

        e = edge_index[0, :] == i
        neighbour = edge_index[1, e]
        for j in neighbour:
            print(i, int(j))  # each edge appear once
            delta_arg.append(arg[j] - arg[i])
            delta_value.append(value[j] - value[i])
        delta_arg = torch.stack(delta_arg)
        delta_value = torch.stack(delta_value)
        A.append(delta_arg)
        B.append(delta_value)
    A = torch.stack(A)
    B = torch.stack(B)
    grad, residuals, rank, s = torch.linalg.lstsq(A, B)
    return grad
