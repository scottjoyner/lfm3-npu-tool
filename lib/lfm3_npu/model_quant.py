"""
Model Quantization for LFM3-1.7B inference servers.

Provides:
  * INT8 quantization of model weights for reduced memory and faster inference
  * Per-channel quantization for better accuracy
  * Quantized model loading and caching
  * Integration with model registry

Usage:
    from lfm3_npu.model_quant import ModelQuantizer

    quantizer = ModelQuantizer(model_path="lfm3-1.7b.onnx")
    quantized_model = quantizer.quantize()
    quantized_model.save("lfm3-1.7b-int8.onnx")
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import onnx
    import onnxruntime as ort

    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False


@dataclass
class QuantizationConfig:
    """Configuration for model quantization."""

    weight_bits: int = 8
    activation_bits: int = 8
    per_channel: bool = True
    symmetric: bool = True
    exclude_layers: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "weight_bits": self.weight_bits,
            "activation_bits": self.activation_bits,
            "per_channel": self.per_channel,
            "symmetric": self.symmetric,
            "exclude_layers": self.exclude_layers,
        }


class ModelQuantizer:
    """Quantizes LFM3-1.7B model weights to INT8 for reduced memory and faster inference."""

    def __init__(
        self,
        model_path: str,
        config: Optional[QuantizationConfig] = None,
    ):
        """
        Initialize the quantizer.

        Args:
            model_path: Path to the ONNX model file.
            config: Quantization configuration.
        """
        self.model_path = model_path
        self.config = config or QuantizationConfig()
        self.model = None
        self.quantized_model = None

    def load_model(self) -> None:
        """Load the ONNX model."""
        if not HAS_ONNX:
            raise ImportError("onnxruntime is required for quantization")

        import onnx

        self.model = onnx.load(self.model_path)

    def quantize_weights(self, weights: np.ndarray, axis: Optional[int] = None) -> np.ndarray:
        """Quantize weights to INT8 using per-channel or per-tensor quantization.

        Args:
            weights: Weight tensor to quantize.
            axis: Axis for per-channel quantization (None for per-tensor).

        Returns:
            Quantized weights as int8.
        """
        w = weights.astype(np.float32)

        if self.config.symmetric:
            # Symmetric quantization: quantize to [-127, 127]
            abs_max = np.max(np.abs(w), axis=axis, keepdims=True)
            abs_max = np.maximum(abs_max, 1e-8)
            scale = 127.0 / abs_max
            quantized = np.round(w * scale).astype(np.int8)
            dequantized = quantized / scale
        else:
            # Asymmetric quantization: quantize to [-128, 127]
            min_val = np.min(w, axis=axis, keepdims=True)
            max_val = np.max(w, axis=axis, keepdims=True)
            scale = (max_val - min_val) / 255.0
            scale = np.where(scale == 0, 1.0, scale)
            zero_point = np.round(-min_val / scale).astype(np.int8)
            quantized = np.round((w - min_val) / scale).astype(np.int8)
            dequantized = quantized * scale + min_val

        return quantized, scale, zero_point if not self.config.symmetric else None

    def quantize_model(self) -> None:
        """Quantize the entire model."""
        if self.model is None:
            self.load_model()

        import onnx

        for i, init in enumerate(self.model.graph.initializer):
            name = init.name
            if any(excl in name for excl in self.config.exclude_patterns):
                continue

            # Get the weight tensor
            weight = onnx.numpy_helper.to_array(initializer)
            quantized, scale, zero_point = self.quantize_weights(weight)

            # Create new initializer with quantized weights
            quantized_initializer = onnx.numpy_helper.from_array(quantized, name=name)
            self.model.graph.initializer[i].CopyFrom(quantized_init)

        self.quantized_model = self.model

    def save_quantized_model(self, output_path: str) -> None:
        """Save the quantized model to disk."""
        if self.quantized_model is None:
            raise ValueError("No quantized model to save. Call quantize_model() first.")

        import onnx

        onnx.save(self.quantized_model, output_path)
        print(f"Quantized model saved to {output_path}")

    def quantize_and_save(self, output_path: str) -> None:
        """Quantize and save the model in one step."""
        self.load_model()
        self.quantize_model()
        self.save_quantized_model(output_path)
        print(f"Quantized model saved to {output_path}")


# Global instance
_model_quantizer: Optional[ModelQuantizer] = None


def get_model_quantizer(
    model_path: Optional[str] = None,
    config: Optional[QuantizationConfig] = None,
) -> ModelQuantizer:
    """Get or create the global model quantizer instance."""
    global _model_quantizer
    if _model_quantizer is None:
        _model_quantizer = ModelQuantizer(model_path=model_path, config=config)
    return _model_quantizer
