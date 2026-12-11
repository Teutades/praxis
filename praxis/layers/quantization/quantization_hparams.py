# coding=utf-8
# Copyright 2022 The Pax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Collection of hyper-parameters for quantization."""

import dataclasses
import enum
import math

import jax.numpy as jnp
from praxis import base_layer

# Internal import for internal quantization hyper parameters.


@enum.unique
class QuantizationType(str, enum.Enum):
  """The different types for quantization.

  PTQ: Post Training Quantization.
  AQT: Accurate Quantized Training, which is one flavor of QAT.
  FQ:  Fake Quantization, which is one flavor of QAT.
  FQ_VN:  Use variational noise to emulate quantization noise.
  FR: Fr quantization.
  """
  PTQ = 'ptq'
  AQT = 'aqt'
  FQ = 'fq'
  FQ_VN = 'fq_vn'
  FR = 'fr'
  # Internal quantization type.


@enum.unique
class QuantizationMode(str, enum.Enum):
  """The different modes for quantization.

  TRAINING indicates that the model is in the training mode.
  MATERIALIZE indicates that the model weights are being materialized as
    quantized weights and scales. After materialization the mode is set to
    INFERENCE. This mode is referenced only by `ServableModelParams` for
    serving.
  INFERENCE indicates that the model is in inference mode.
  QT indicates the model will train with quantization.
  CALIB inidates that the model is going to be calibrated.
  """
  TRAINING = 'training'
  MATERIALIZE = 'materialize'
  INFERENCE = 'inference'
  QT = 'qt'
  CALIB = 'calib'


@enum.unique
class TransformerLayer(str, enum.Enum):
  """Transformer layer types used in quantization.

  Users can use this enum to specify mixed precision quantization
  for transformer models.

  LINEAR: The FFN layer weight in a transformer.
  LINEAR_ACT: The FFN layer activation in a transformer.
  ATTENTION: The attention layer weight.
  ATTENTION_ACT: The attention layer activation.
  EMBEDDING_SOFTMAX: Embedding for the softmax layer.
  EMBEDDING_SOFTMAX_ACT: Embedding activation for the softmax layer.
  EMBEDDING_NGRAMMER: Embedding for the ngrammar layer.
  """

  LINEAR = 'linear'
  LINEAR_ACT = 'linear_activation'
  ATTENTION = 'attention'
  ATTENTION_ACT = 'attention_activation'
  EMBEDDING_SOFTMAX = 'embedding_softmax'
  EMBEDDING_SOFTMAX_ACT = 'embedding_softmax_activation'
  EMBEDDING_NGRAMMER = 'embedding_ngrammer'


@dataclasses.dataclass(frozen=True)
class ActQuantizationStatsConfig:
  """Configuration for static activation quantization (EMA absmax).

  Exactly one bound strategy must be selected explicitly:
    - Exponential moving average (recommended for QAT): set `ema_coeff` in
      `(0, 1]` (e.g. `0.01`).
    - Cumulative moving average (intended for PTQ/calibration): set
      `use_cumulative_moving_average=True` to use
      `1 / (floor(step / ema_update_interval) + 1)`.
    - Fixed bound: set `fixed_bound > 0`.

  Attributes:
    initial_bound: Initial absmax bound (> 0).
    ema_coeff: Optional EMA decay coefficient in (0, 1] for exponential moving
      average updates (tracked in float32). Mutually exclusive with
      `fixed_bound` and `use_cumulative_moving_average=True`.
    use_cumulative_moving_average: Explicit opt-in to cumulative `1 / (floor(
      step / ema_update_interval) + 1)` averaging (tracked in float32). Mutually
      exclusive with `ema_coeff` and `fixed_bound`.
    ema_update_interval: Interval (in training steps, >= 1) between EMA updates.
    fixed_bound: Optional positive fixed bound. When set, bounds are not updated
      during training and EMA/update fields (`start_step`, `ema_coeff`,
      `use_cumulative_moving_average`, `ema_update_interval`,
      `mask_stats_threshold`, `only_update_if_greater`) must remain at their
      defaults.
    mask_stats_threshold: Threshold (>= 0.0) for masking small-magnitude entries
      (`jnp.abs(x) > mask_stats_threshold`) when computing batch absmax.
    start_step: Step count (>= 0) after which activation quantization is enabled
      (`step > start_step` when `start_step > 0`; always active when 0).
      Statistics continue to warm up during steps `<= start_step`.
    scale_epsilon: Non-negative epsilon added to scale (`bounds / max_val +
      eps`) to prevent division by zero.
    only_update_if_greater: If True, only update tracked bound when the new EMA
      value exceeds the current bound.
  """

  initial_bound: float = 1.0
  ema_coeff: float | None = None
  use_cumulative_moving_average: bool = False
  ema_update_interval: int = 1
  fixed_bound: float | None = None
  mask_stats_threshold: float = 0.0
  start_step: int = 0
  scale_epsilon: float = 1e-8
  only_update_if_greater: bool = False

  def __post_init__(self) -> None:
    """Validates configuration fields on construction."""
    _validate_finite_float(
        'initial_bound', self.initial_bound, min_val=0.0, min_inclusive=False
    )
    if self.ema_coeff is not None:
      _validate_finite_float(
          'ema_coeff',
          self.ema_coeff,
          min_val=0.0,
          max_val=1.0,
          min_inclusive=False,
      )
    for name, val in (
        ('use_cumulative_moving_average', self.use_cumulative_moving_average),
        ('only_update_if_greater', self.only_update_if_greater),
    ):
      if not isinstance(val, bool):
        raise ValueError(f'{name} must be bool, got {val!r}.')
    for name, val, min_int in (
        ('ema_update_interval', self.ema_update_interval, 1),
        ('start_step', self.start_step, 0),
    ):
      if isinstance(val, bool) or not isinstance(val, int) or val < min_int:
        raise ValueError(f'{name} must be an int >= {min_int}, got {val!r}.')
    _validate_finite_float(
        'mask_stats_threshold', self.mask_stats_threshold, min_val=0.0
    )
    _validate_finite_float('scale_epsilon', self.scale_epsilon, min_val=0.0)
    self._validate_bound_strategy()

  def _validate_bound_strategy(self) -> None:
    if self.fixed_bound is not None:
      _validate_finite_float(
          'fixed_bound', self.fixed_bound, min_val=0.0, min_inclusive=False
      )
      self._validate_fixed_bound_conflicts()
      return
    if self.ema_coeff is not None and self.use_cumulative_moving_average:
      raise ValueError(
          'ema_coeff cannot be combined with '
          f'use_cumulative_moving_average=True (got {self.ema_coeff=}, '
          f'{self.use_cumulative_moving_average=}).'
      )
    if self.ema_coeff is None and not self.use_cumulative_moving_average:
      raise ValueError(
          'Exactly one bound strategy must be configured: set ema_coeff in '
          '(0, 1], fixed_bound > 0, or use_cumulative_moving_average=True '
          f'(got {self.ema_coeff=}, {self.fixed_bound=}, '
          f'{self.use_cumulative_moving_average=}).'
      )

  def _validate_fixed_bound_conflicts(self) -> None:
    if self.start_step > 0:
      raise ValueError(
          'start_step > 0 cannot be combined with fixed_bound; fixed_bound '
          f'disables step tracking (got {self.fixed_bound=}, '
          f'{self.start_step=}).'
      )
    conflicting = []
    if self.ema_coeff is not None:
      conflicting.append(f'ema_coeff={self.ema_coeff!r}')
    if self.use_cumulative_moving_average:
      conflicting.append(
          f'use_cumulative_moving_average={self.use_cumulative_moving_average!r}'
      )
    if self.ema_update_interval != 1:
      conflicting.append(f'ema_update_interval={self.ema_update_interval!r}')
    if self.mask_stats_threshold != 0.0:
      conflicting.append(f'mask_stats_threshold={self.mask_stats_threshold!r}')
    if self.only_update_if_greater:
      conflicting.append(
          f'only_update_if_greater={self.only_update_if_greater!r}'
      )
    if conflicting:
      raise ValueError(
          'EMA-update fields cannot be combined with fixed_bound; '
          f'fixed_bound disables bound updates (got {self.fixed_bound=}, '
          + ', '.join(conflicting)
          + ').'
      )


def _validate_finite_float(
    name: str,
    value: float,
    *,
    min_val: float,
    max_val: float | None = None,
    min_inclusive: bool = True,
) -> None:
  if (
      isinstance(value, bool)
      or not isinstance(value, (int, float))
      or not math.isfinite(value)
      or ((value < min_val) if min_inclusive else (value <= min_val))
      or (max_val is not None and value > max_val)
  ):
    op = '>=' if min_inclusive else '>'
    bounds = (
        f'in {"[" if min_inclusive else "("}{min_val}, {max_val}]'
        if max_val is not None
        else f'{op} {min_val}'
    )
    raise ValueError(
        f'Invalid {name}={value!r}; expected finite float {bounds}.'
    )


@dataclasses.dataclass
class ActQuantizationParams:
  """Parameters for activation quantization.

  precision: The precision (number of bits) for activation quantization.
  unsigned_int_bounds: Whether or not to use unsigned_int_bounds.
  clipping_coeff: The coefficient to shrink the hard range for activation
    quantization. 1.0 means using hard min/max.
  stats_config: Static values used for quantize activation.
    stats_config == None: dynamic activation quantization
    otherwise: static activation quantization
  stop_scale_gradient: Stop the gradient of the quantization scale for numerical
    stability. Note: this is numerically incorrect.
  fp16: clip activation to fp16. This overrides the int8 activation quantization
    for QAT.
  per_channel: Whether or not to quantize activation channel-wisely.
  symmetric: Whether or not to quantize activation symmetrically.
  override_quantizer_cls: Class to override default `TensorQuantizer`
    implementation.
  """

  precision: int = 8
  unsigned_int_bounds: bool = False
  clipping_coeff: float = 1.0
  stats_config: ActQuantizationStatsConfig | None = None
  stop_scale_gradient: bool = False
  fp16: bool = False
  per_channel: bool = True
  symmetric: bool = True
  override_quantizer_cls: type[base_layer.BaseLayer] | None = None


@dataclasses.dataclass
class WeightQuantizationParams:
  """Parameters for weight quantization.

  precision: The precision (number of bits) for weight quantization.
  unsigned_int_bounds: Whether or not to use unsigned_int_bounds.
  clipping_coeff: The coefficient to shrink the hard range for weight
    quantization. 1.0 means using hard min/max.
  stop_scale_gradient: Stop the gradient of the quantization scale for numerical
    stability. Note: this is numerically incorrect.
    Note stop_scale_gradient is also used by VN.
  min_clipping: Clipping value which will be used for clipping optimization
    in range [min_clipping ... 1].
  num_optimize_clipping: Number of optimization steps used for
    scale estimation with search over clipping values in
    range [min_clipping ... 1].
  use_symmetric: Do symmetric quantization for weights.
  add_scale_eps: If True add epsilon to scale to avoid division by zero,
    else it will replace zero scale by 1.
  dequant_upfront: Dequantize weights before it goes into matmul.
  dtype: The datatype for weight quantization. Defaults to int8.
  quant_loss_weight: Weight for quantization loss.
  optimize_clipping_per_channel: If True choose the best clipping value
    per channel, else per-tensor. It only works when min_clipping
    and num_optimize_clipping are set.
  sub_channels: Number of sub channels for splitting channelwise quantization.
  calculation_dtype: The type used for calculation around quantization.
  use_step_count: If True step_count non-trainable variable will added.
    It is used for counting forward propagation training steps.
    By default it is disabled for backward compatibility with prod.
  use_int4_packed_weights: If True, pack/unpack int4 weights into int32 or int8.
    It is for int4 weights only and has not effect on other type.
    If False int4 weights will be kept in int8.
    There are several edge cases:
      1. use_int4_packed_weights=True, precision=4, dtype=jnp.int8
        It keeps int4 values in int8 type and packs it into int8 or int32
        depending on int4_packed_weights_container_dtype.
      2. use_int4_packed_weights=False, precision=4, dtype=jnp.int8
        It keeps int4 values in int8 type.
      3. use_int4_packed_weights=False, precision=4, dtype=jnp.int4
        It will use native jnp.int4 type.
      4. use_int4_packed_weights=True, precision=4, dtype=jnp.int4
        it will raise an error.
  int4_packed_weights_container_dtype: Container type for int4 weights:
    int32 to pack 8 int4s, or int8 to pack 2 int4s.
  vn_scale: Scale coefficient for VN quantization. TODO(rybakov) use bits.
  vn_start_step: Step number after which VN is applied. If training step is less
    than vn_start_step then standard float model is trained.
  vn_noise_type: Noise type, can be 'uniform' of 'normal'.
    else use noise with normal distribution.
  vn_weight_norm_type: Type of weight normalization: 'L2', 'Linf',
    'PerChannelLinf'. Default value is 'PerChannelLinf' it is a
      standard scale normalization used by QAT.
  kurt_loss_weight: Weight for Kurtosis loss.
  kurt: Kurtosis target. By default it is 1.8 (uniform distribution).
    It is based on paper: "Robust Quantization: One Model to Rule Them All".
  block_size: block size for sub channel quantization. 0 to set it off. Defaults
    to off.
  quant_method: Quantization method:
    * 'default' - extracts min and max for quantization scale estimation.
      It is well applied for int8, in4, int2 quantization.
    * 'bin' - binarization, where scale is defined by mean|w|.
    * 'bin_norm' - binarization with weight normalization.
  override_quantizer_cls: Class to override default `TensorQuantizer`
    implementation.
  """
  precision: int = 8
  unsigned_int_bounds: bool = False
  clipping_coeff: float = 1.0
  stop_scale_gradient: bool = False
  min_clipping: float | None = None
  num_optimize_clipping: int | None = None
  use_symmetric: bool = True
  add_scale_eps: bool | None = True
  dequant_upfront: bool = False
  dtype: jnp.dtype = jnp.int8  # pyrefly: ignore[bad-assignment]
  quant_loss_weight: float | None = None
  optimize_clipping_per_channel: bool = False
  sub_channels: int | None = None
  calculation_dtype: jnp.dtype = jnp.float32  # pyrefly: ignore[bad-assignment]
  use_step_count: bool = False
  use_int4_packed_weights: bool = True
  int4_packed_weights_container_dtype: jnp.dtype = jnp.int32  # pyrefly: ignore[bad-assignment]
  vn_scale: float | None = None
  vn_start_step: int = 0
  vn_noise_type: str = 'uniform'
  vn_weight_norm_type: str = 'PerChannelLinf'
  kurt_loss_weight: float | None = None
  kurt: float = 1.8
  block_size: int = 0
  # Internal quantization parameters.
  quant_method: str = 'default'
  override_quantizer_cls: type[base_layer.BaseLayer] | None = None


@dataclasses.dataclass
class QuantizedTrainingParams:
  """Quantized training settings.

  bits_fwd: Number of bits for quantization of forward propagation.
  bits_bwd: Number of bits for quantization of backward propagation.
  cast_bits_fwd: Cast forward propagation to number of bits.
  cast_bits_bwd: Cast backward propagation to number of bits.
  random_rounding_bwd: Add random noise in round of backward propagation.
  einsum_output_dtype: Output type of einsum computation in custom forward and
    custom backward propagation.
  einsum_scale_output_dtype: Output type of scale multip;lication
    in custom forward and custom backward propagation.
  bwd_output_dtype: If defined apply casting of output of backward propagation.
  """

  bits_fwd: int | None = 8
  bits_bwd: int | None = 8
  cast_bits_fwd: int | None = None
  cast_bits_bwd: int | None = None
  random_rounding_bwd: bool = True
  einsum_output_dtype: jnp.dtype = jnp.bfloat16  # pyrefly: ignore[bad-assignment]
  einsum_scale_output_dtype: jnp.dtype = jnp.float32  # pyrefly: ignore[bad-assignment]
  bwd_output_dtype: jnp.dtype | None = None


@dataclasses.dataclass
class QuantizationParams:
  """Parameters for quantization.

  Attributes:
    quantization_type: Quantization type.
    mode: The quantization mode associated with this quantization parameter.
    act_params: Config for activation quantization.
    weight_params: Config for weight quantization.
    quantized_training_params: Config for quantized training.
  """
  quantization_type: QuantizationType = QuantizationType.PTQ
  mode: QuantizationMode = QuantizationMode.INFERENCE
  act_params: ActQuantizationParams | None = None
  weight_params: WeightQuantizationParams = dataclasses.field(
      default_factory=WeightQuantizationParams
  )
  quantized_training_params: QuantizedTrainingParams = dataclasses.field(
      default_factory=QuantizedTrainingParams
  )
