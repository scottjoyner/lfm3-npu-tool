"""
Speculative Decoding for LFM3-1.7B inference servers.

Provides speculative decoding to accelerate inference by using a smaller draft model
to speculate tokens, then verifying them with the main model in parallel.

Usage:
    from lfm3_npu.speculative_decode import SpeculativeDecoder

    decoder = SpeculativeDecoder(main_model, draft_model, max_speculate_tokens=4)
    result = decoder.speculative_decode(prompt, max_tokens=50)
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class SpeculativeDecodingResult:
    """Result of speculative decoding."""

    tokens: List[int]
    accepted_tokens: int
    total_tokens: int
    acceptance_rate: float
    total_time_ms: float
    tokens_per_second: float


class SpeculativeDecoder:
    """Speculative decoding using a smaller draft model.

    The draft model generates multiple candidate tokens speculatively,
    then the main model verifies them in a single forward pass.
    Accepted tokens are kept; rejected tokens are discarded and the
    correct token is sampled from the main model's distribution.
    """

    def __init__(
        self,
        model_registry=None,
        max_speculate_tokens: int = 4,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ):
        """
        Initialize the speculative decoder.

        Args:
            model_registry: Model registry instance for fetching models.
            max_speculate_tokens: Maximum number of tokens to speculate.
            temperature: Sampling temperature.
            top_p: Top-p sampling threshold.
        """
        self.model_registry = model_registry
        self.max_speculate_tokens = max_speculate_tokens
        self.temperature = temperature
        self.top_p = top_p

        # Statistics
        self._total_speculations = 0
        self._total_accepted = 0
        self._total_rejected = 0
        self._total_time_ms = 0.0

    def _sample_token(
        self, logits: np.ndarray, temperature: float = 0.7, top_p: float = 0.9
    ) -> int:
        """Sample a token from logits using temperature and top-p sampling."""
        if temperature > 0:
            scaled = logits / temperature
            probs = np.exp(scaled - np.max(scaled))
            probs = probs / probs.sum()
            sorted_indices = np.argsort(probs)[::-1]
            cum_probs = np.cumsum(probs[sorted_indices])
            cutoff = int(np.searchsorted(cum_probs, top_p))
            cutoff = max(1, min(cutoff, len(sorted_indices)))
            top_indices = sorted_indices[:cutoff]
            top_probs = probs[top_indices]
            top_probs = top_probs / top_probs.sum()
            return int(np.random.choice(top_indices, p=top_probs))
        else:
            return int(np.argmax(logits))

    def speculate(
        self,
        input_ids: np.ndarray,
        num_tokens: int,
    ) -> List[int]:
        """Speculatively generate tokens using the draft model.

        Args:
            input_ids: Input token IDs.
            num_tokens: Number of tokens to speculate.

        Returns:
            List of speculated token IDs.
        """
        tokens = []
        current_input = list(input_ids)

        for _ in range(num_tokens):
            # Get logits from draft model
            logits = self.draft_model.forward(current_input)
            next_token = self._sample_token(logits, self.temperature, self.top_p)
            tokens.append(next_token)
            current_input.append(next_token)

        return tokens

    def verify(
        self,
        input_ids: np.ndarray,
        speculated_tokens: List[int],
    ) -> tuple:
        """Verify speculated tokens using the main model.

        Args:
            input_ids: Input token IDs (including speculatively generated tokens).
            speculated_tokens: Tokens speculated by the draft model.

        Returns:
            Tuple of (accepted_tokens, corrected_token).
        """
        # Run the main model on the full sequence
        logits = self.main_model.forward(input_ids)

        # Get the logits for the last position
        logits = logits[-1] if len(logits.shape) > 1 else logits

        # Sample from the main model's distribution
        main_token = self._sample_token(logits, self.temperature, self.top_p)

        # Find where the first mismatch occurs
        accepted = 0
        for i, (speculated, actual) in enumerate(zip(speculated_tokens, [main_token])):
            if speculated == actual:
                accepted += 1
            else:
                break

        return accepted, main_token

    def generate(
        self,
        prompt_tokens: List[int],
        max_tokens: int = 50,
    ) -> SpeculativeDecodingResult:
        """Generate text using speculative decoding.

        Args:
            prompt_tokens: Input token IDs.
            max_tokens: Maximum number of tokens to generate.

        Returns:
            SpeculativeDecodingResult with generation results.
        """
        start_time = time.time()

        current_input = list(prompt_tokens)
        generated_tokens = []
        total_speculated = 0
        total_accepted = 0

        while len(generated_tokens) < max_tokens:
            # Speculate using the draft model
            speculative_tokens = self.speculate(
                current_input,
                min(self.max_speculate_tokens, max_tokens - len(generated_tokens)),
            )

            # Verify using the main model
            full_input = current_input + speculative_tokens
            accepted, main_token = self.verify(full_input, speculative_tokens)

            # Record metrics
            total_speculated += len(speculative_tokens)
            total_accepted += accepted

            # Add accepted tokens to the output
            generated_tokens.extend(speculative_tokens[:accepted])

            # If we got fewer than len(speculative_tokens) accepted tokens,
            # we need to add the main token as well (it was correct)
            if accepted < len(speculative_tokens):
                generated_tokens.append(main_token)
                current_input.extend(speculative_tokens[:accepted])
                current_input.append(main_token)
            else:
                # All speculative tokens were accepted, add the main token as well
                current_input.extend(speculative_tokens)
                current_input.append(main_token)
                generated_tokens.append(main_token)

            # Check if we've generated enough tokens
            if len(generated_tokens) >= max_tokens:
                break

        total_time = time.time() - start_time

        return SpeculativeDecodingResult(
            tokens=generated_tokens,
            accepted_tokens=total_accepted,
            total_tokens=len(generated_tokens),
            conversion_rate=total_accepted / max(total_speculated, 1),
            total_time_ms=total_time * 1000,
            tokens_per_second=len(generated_tokens) / max(total_time, 0.001),
        )


# Global instance
_speculative_decoder: Optional[SpeculativeDecoder] = None


def get_speculative_decoder() -> SpeculativeDecoder:
    """Get or create the speculative decoder instance."""
    global _speculative_decoder
    if _speculative_decoder is None:
        _speculative_decoder = SpeculativeDecoder()
    return _speculative_decoder
