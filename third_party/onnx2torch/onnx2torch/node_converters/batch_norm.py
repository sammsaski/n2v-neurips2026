__all__ = [
    'OnnxBatchNorm',
]

import torch
import torch.nn.functional as F
from torch import nn

from onnx2torch.node_converters.registry import add_converter
from onnx2torch.onnx_graph import OnnxGraph
from onnx2torch.onnx_node import OnnxNode
from onnx2torch.utils.common import OnnxMapping
from onnx2torch.utils.common import OnnxToTorchModule
from onnx2torch.utils.common import OperationConverterResult
from onnx2torch.utils.common import get_shape_from_value_info
from onnx2torch.utils.common import onnx_mapping_from_node

_BN_CLASS_FROM_SPATIAL_RANK = {
    0: nn.BatchNorm1d,
    1: nn.BatchNorm1d,
    2: nn.BatchNorm2d,
    3: nn.BatchNorm3d,
}


class OnnxBatchNorm(nn.Module, OnnxToTorchModule):  # pylint: disable=missing-docstring
    def __init__(self, momentum: float, epsilon: float):
        super().__init__()
        self.momentum = momentum
        self.epsilon = epsilon

    def forward(  # pylint: disable=missing-function-docstring
        self,
        input_data: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        running_mean: torch.Tensor,
        running_var: torch.Tensor,
    ) -> torch.Tensor:
        return F.batch_norm(
            input_data,
            running_mean=running_mean,
            running_var=running_var,
            weight=weight,
            bias=bias,
            training=self.training,
            momentum=self.momentum,
            eps=self.epsilon,
        )


class OnnxBatchNormGeneric(nn.Module, OnnxToTorchModule):
    """Rank-agnostic BatchNorm wrapping ``F.batch_norm`` directly.

    Used when the input rank cannot be inferred from ``value_info`` (e.g.
    transformer-style graphs whose ONNX export omits intermediate shape
    info, like VNN-COMP 2025's vit_2023). ONNX BatchNormalization always
    normalizes along channel dim 1, and ``F.batch_norm`` supports any
    rank >= 2 without needing a rank-specific ``nn.BatchNormNd`` class.
    """

    def __init__(self, momentum: float, epsilon: float):
        super().__init__()
        self.momentum = momentum
        self.epsilon = epsilon
        # Buffers / params populated by the converter below.
        self.register_buffer('running_mean', torch.empty(0))
        self.register_buffer('running_var', torch.empty(0))
        self.weight = nn.Parameter(torch.empty(0), requires_grad=False)
        self.bias = nn.Parameter(torch.empty(0), requires_grad=False)

    def forward(self, input_data: torch.Tensor) -> torch.Tensor:  # pylint: disable=missing-function-docstring
        if input_data.ndim < 2:
            raise ValueError(
                f'BatchNorm requires input rank >= 2, got rank {input_data.ndim}'
            )
        return F.batch_norm(
            input_data,
            running_mean=self.running_mean,
            running_var=self.running_var,
            weight=self.weight,
            bias=self.bias,
            training=self.training,
            momentum=self.momentum,
            eps=self.epsilon,
        )


@add_converter(operation_type='BatchNormalization', version=15)
@add_converter(operation_type='BatchNormalization', version=14)
@add_converter(operation_type='BatchNormalization', version=9)
def _(node: OnnxNode, graph: OnnxGraph) -> OperationConverterResult:
    node_attributes = node.attributes
    epsilon = node_attributes.get('epsilon', 1e-5)
    momentum = 1 - node_attributes.get('momentum', 0.9)  # See PyTorch documentation for batch norm.

    if all(value_name in graph.initializers for value_name in node.input_values[1:]) and len(node.output_values) == 1:
        scale_value_name = node.input_values[1]
        bias_value_name = node.input_values[2]
        mean_value_name = node.input_values[3]
        var_value_name = node.input_values[4]

        scale = graph.initializers[scale_value_name].to_torch()

        # Determine spatial rank from value_info if available. Some ONNX
        # exports (e.g. VNN-COMP 2025's vit_2023) ship with empty or
        # rank-0 value_info for intermediate tensors, in which case we
        # fall back to a rank-agnostic ``F.batch_norm`` wrapper.
        spatial_rank = None
        input_value_info = graph.value_info.get(node.input_values[0])
        if input_value_info is not None:
            input_shape = get_shape_from_value_info(input_value_info)
            if len(input_shape) >= 2:
                spatial_rank = len(input_shape) - 2

        bn_class = _BN_CLASS_FROM_SPATIAL_RANK.get(spatial_rank) if spatial_rank is not None else None

        if bn_class is not None:
            torch_module = bn_class(
                num_features=scale.size()[0],
                eps=epsilon,
                momentum=momentum,
            )
            with torch.no_grad():
                torch_module.running_mean.data = graph.initializers[mean_value_name].to_torch()
                torch_module.running_var.data = graph.initializers[var_value_name].to_torch()
                torch_module.weight.data = scale
                torch_module.bias.data = graph.initializers[bias_value_name].to_torch()
        else:
            # Rank-agnostic path: input rank unknown or unsupported by
            # nn.BatchNorm{1,2,3}d. F.batch_norm normalizes along dim 1
            # for any rank >= 2.
            torch_module = OnnxBatchNormGeneric(momentum=momentum, epsilon=epsilon)
            mean_t = graph.initializers[mean_value_name].to_torch().clone()
            var_t = graph.initializers[var_value_name].to_torch().clone()
            bias_t = graph.initializers[bias_value_name].to_torch().clone()
            # Replace empty placeholder buffers/params with correctly-shaped tensors.
            torch_module.running_mean = mean_t  # type: ignore[assignment]
            torch_module.running_var = var_t  # type: ignore[assignment]
            torch_module.weight = nn.Parameter(scale.clone(), requires_grad=False)
            torch_module.bias = nn.Parameter(bias_t, requires_grad=False)

        onnx_mapping = OnnxMapping(
            inputs=(node.input_values[0],),
            outputs=node.output_values,
        )
    else:
        if len(node.output_values) != 1:
            raise NotImplementedError('BatchNorm operation with mean/var output is not implemented')

        torch_module = OnnxBatchNorm(momentum=momentum, epsilon=epsilon)
        onnx_mapping = onnx_mapping_from_node(node)

    return OperationConverterResult(
        torch_module=torch_module,
        onnx_mapping=onnx_mapping,
    )
