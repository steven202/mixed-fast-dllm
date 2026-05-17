# generation_utils_block.py
```python
# Copyright 2025 NVIDIA CORPORATION & AFFILIATES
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
#
# SPDX-License-Identifier: Apache-2.0
# Modified from Dream repos: https://github.com/HKUNLP/Dream

import warnings
import copy
import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.distributions as dists
from torch.nn import functional as F
from transformers import __version__
from transformers.generation.configuration_utils import (
    GenerationConfig
)
from transformers.utils import (
    ModelOutput,
    is_torchdynamo_compiling,
    logging,
)
from math import tanh

logger = logging.get_logger(__name__)

def get_num_transfer_tokens(mask_index, steps):
    '''
    In the reverse process, the interval [0, 1] is uniformly discretized into steps intervals.
    Furthermore, because LLaDA employs a linear noise schedule (as defined in Eq. (8)),
    the expected number of tokens transitioned at each step should be consistent.

    This function is designed to precompute the number of tokens that need to be transitioned at each step.
    '''
    mask_num = mask_index.sum(dim=1, keepdim=True)

    base = mask_num // steps
    remainder = mask_num % steps

    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base

    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1

    return num_transfer_tokens


def compute_adaptive_threshold(
    base_threshold: float,
    mean_entropy: float,
    resolve_rate: float,
    prev_entropy: float,
    use_continuous: bool = False,
    use_tidal_confidence_scaled: bool = False,
    ema_entropy: float = 1.5,
    ema_resolve: float = 4.0,
    quota_scale: float = 1.0,
):
    """
    Compute adaptive threshold for TIDAL decoding (minimal version).
    Only supports: tidal_continuous, tidal_confidence_scaled, and fallback (tidal_manual style).
    Deprecated experimental methods removed 2026-04-30.
    """
    min_threshold = 0.80
    max_threshold = 0.98

    if use_tidal_confidence_scaled:
        gamma = 0.0
        entropy_threshold_boost = gamma * (mean_entropy - 2.0)
        adaptive_threshold = base_threshold + entropy_threshold_boost
        adaptive_threshold = max(min_threshold, min(max_threshold, adaptive_threshold))
        return adaptive_threshold, ema_entropy, ema_resolve, quota_scale

    if use_continuous:
        ema_entropy = 0.3 * mean_entropy + 0.7 * ema_entropy
        ema_resolve = 0.3 * resolve_rate + 0.7 * ema_resolve

        entropy_dev = (mean_entropy - 2.0) / 2.0
        resolve_dev = (resolve_rate - 4.0) / 4.0

        entropy_boost = -0.05 * math.tanh(entropy_dev)
        resolve_boost = 0.05 * math.tanh(resolve_dev)

        adaptive_threshold = base_threshold + entropy_boost + resolve_boost
        adaptive_threshold = max(min_threshold, min(max_threshold, adaptive_threshold))

        combined_signal = -entropy_dev + resolve_dev
        quota_adjustment = 0.05 * math.tanh(combined_signal)
        quota_scale = max(0.5, min(1.1, quota_scale + quota_adjustment))

        return adaptive_threshold, ema_entropy, ema_resolve, quota_scale

    # Fallback: simple discrete adjustment (tidal_manual)
    entropy_threshold_boost = 0.0
    if mean_entropy > 3.0:
        entropy_threshold_boost = -0.04
    elif mean_entropy > 2.5:
        entropy_threshold_boost = -0.03
    elif mean_entropy > 2.0:
        entropy_threshold_boost = -0.01
    elif mean_entropy < 0.8:
        entropy_threshold_boost = 0.02
    elif mean_entropy < 1.0:
        entropy_threshold_boost = 0.01

    adaptive_threshold = base_threshold
    if resolve_rate > 6.0:
        adaptive_threshold = min(max_threshold, base_threshold + 0.02)
    elif resolve_rate > 5.0:
        adaptive_threshold = min(max_threshold, base_threshold + 0.01)
    elif resolve_rate > 4.0:
        adaptive_threshold = min(max_threshold, base_threshold + 0.005)
    elif resolve_rate < 1.5:
        adaptive_threshold = max(min_threshold, base_threshold - 0.04)
    elif resolve_rate < 2.0:
        adaptive_threshold = max(min_threshold, base_threshold - 0.03)
    elif resolve_rate < 3.0:
        adaptive_threshold = max(min_threshold, base_threshold - 0.01)

    if prev_entropy is not None:
        if prev_entropy > 2.5:
            adaptive_threshold = max(min_threshold, adaptive_threshold - 0.03)
        elif prev_entropy > 2.0:
            adaptive_threshold = max(min_threshold, adaptive_threshold - 0.01)
        elif prev_entropy < 1.0:
            adaptive_threshold = min(max_threshold, adaptive_threshold + 0.01)
        elif prev_entropy < 1.5:
            adaptive_threshold = min(max_threshold, adaptive_threshold + 0.005)

    adaptive_threshold = max(min_threshold, min(max_threshold, adaptive_threshold + entropy_threshold_boost))

    if resolve_rate > 6.0:
        quota_scale = max(0.5, quota_scale * 0.9)
    elif resolve_rate < 2.0:
        quota_scale = min(1.0, quota_scale * 1.1)

    return adaptive_threshold, ema_entropy, ema_resolve, quota_scale


def top_p_logits(logits, top_p=None):
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    sorted_indices_to_remove = cumulative_probs > top_p
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = 0

    mask = torch.zeros_like(logits, dtype=torch.bool, device=logits.device)
    mask = mask.scatter_(-1, sorted_indices, sorted_indices_to_remove)
    logits = logits.masked_fill(mask, torch.finfo(logits.dtype).min)
    return logits

def top_k_logits(logits, top_k=None):
    top_k = min(top_k, logits.size(-1))  # Safety check
    # Remove all tokens with a probability less than the last token of the top-k
    indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
    logits = logits.masked_fill(indices_to_remove, torch.finfo(logits.dtype).min)
    return logits


def sample_tokens(logits, temperature=0.0, top_p=None, top_k=None, margin_confidence=False, neg_entropy=False):

    if temperature > 0:
        logits = logits / temperature
    if top_p is not None and top_p < 1:
        logits = top_p_logits(logits, top_p)
    if top_k is not None:
        logits = top_k_logits(logits, top_k)
    probs = torch.softmax(logits, dim=-1)

    if temperature > 0:
        try:
            x0 = dists.Categorical(probs=probs).sample()
            confidence = torch.gather(probs, -1, x0.unsqueeze(-1)).squeeze(-1)
        except:
            confidence, x0 = probs.max(dim=-1)
    else:
        confidence, x0 = probs.max(dim=-1)
    
    if margin_confidence:
        sorted_probs, _ = torch.sort(probs, dim=-1, descending=True)
        # Extract top1 and top2 probabilities
        top1_probs = sorted_probs[:, 0] 
        top2_probs = sorted_probs[:, 1] 
        # Calculate confidence as top1 - top2
        confidence = top1_probs - top2_probs 
    
    if neg_entropy:
        epsilon = 1e-10
        log_probs = torch.log(probs + epsilon)
        confidence = torch.sum(probs * log_probs, dim=-1)
    
    return confidence, x0


@dataclass
class DreamModelOutput(ModelOutput):
    sequences: torch.LongTensor = None
    history: Optional[Tuple[torch.FloatTensor]] = None
    nfe: Optional[int] = None


class DreamGenerationConfig(GenerationConfig):
    def __init__(self, **kwargs):
        self.temperature: float = kwargs.pop("temperature", 0.0)
        self.top_p: Optional[float] = kwargs.pop("top_p", None)
        self.top_k: Optional[int] = kwargs.pop("top_k", None)
        self.max_length = kwargs.pop("max_length", 20)
        self.max_new_tokens = kwargs.pop("max_new_tokens", None)
        # diffusion specific params
        self.eps: float = kwargs.pop("eps", 1e-3)
        self.steps: int = kwargs.pop("steps", 512)
        self.alg: str = kwargs.pop("alg", 'origin')
        self.alg_temp: Optional[float] = kwargs.pop("alg_temp", None)

        # Parameters that define the output variables of `generate`
        self.num_return_sequences: int = kwargs.pop("num_return_sequences", 1)
        self.return_dict_in_generate: bool = kwargs.pop("return_dict_in_generate", False)
        self.output_history: bool = kwargs.pop("output_history", False)

        # Special tokens that can be used at generation time
        self.mask_token_id = kwargs.pop("mask_token_id", None)
        self.pad_token_id = kwargs.pop("pad_token_id", None)
        self.bos_token_id = kwargs.pop("bos_token_id", None)
        self.eos_token_id = kwargs.pop("eos_token_id", None)

        # Wild card
        self.generation_kwargs = kwargs.pop("generation_kwargs", {})

        # The remaining attributes do not parametrize `.generate()`, but are informative and/or used by the hub
        # interface.
        self._from_model_config = kwargs.pop("_from_model_config", False)
        self._commit_hash = kwargs.pop("_commit_hash", None)
        self.transformers_version = kwargs.pop("transformers_version", __version__)

        # Additional attributes without default values
        if not self._from_model_config:
            # we don't want to copy values from the model config if we're initializing a `GenerationConfig` from a
            # model's default configuration file
            for key, value in kwargs.items():
                try:
                    setattr(self, key, value)
                except AttributeError as err:
                    logger.error(f"Can't set {key} with value {value} for {self}")
                    raise err

        # Validate the values of the attributes
        self.validate(is_init=True)

    def validate(self, is_init=False):
        pass

class DreamGenerationMixin:
    @staticmethod
    def _expand_inputs_for_generation(
        expand_size: int = 1,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.LongTensor] = None
    ) -> Tuple[torch.LongTensor, Dict[str, Any]]:
        """Expands tensors from [batch_size, ...] to [batch_size * expand_size, ...]"""
        # Do not call torch.repeat_interleave if expand_size is 1 because it clones
        # the input tensor and thus requires more memory although no change is applied
        if expand_size == 1:
            return input_ids, attention_mask
        if input_ids is not None:
            input_ids = input_ids.repeat_interleave(expand_size, dim=0)
        if attention_mask is not None:
            attention_mask = attention_mask.repeat_interleave(expand_size, dim=0)
        return input_ids, attention_mask

    def _validate_generated_length(self, generation_config, input_ids_length, has_default_max_length):
        """Performs validation related to the resulting generated length"""

        # Can't throw warnings/exceptions during compilation
        if is_torchdynamo_compiling():
            return

        # 1. Max length warnings related to poor parameterization
        if has_default_max_length and generation_config.max_new_tokens is None and generation_config.max_length == 20:
            # 20 is the default max_length of the generation config
            warnings.warn(
                f"Using the model-agnostic default `max_length` (={generation_config.max_length}) to control the "
                "generation length. We recommend setting `max_new_tokens` to control the maximum length of the "
                "generation.",
                UserWarning,
            )
        if input_ids_length >= generation_config.max_length:
            input_ids_string = "input_ids"
            raise ValueError(
                f"Input length of {input_ids_string} is {input_ids_length}, but `max_length` is set to"
                f" {generation_config.max_length}. This can lead to unexpected behavior. You should consider"
                " increasing `max_length` or, better yet, setting `max_new_tokens`."
            )

    def _prepare_generated_length(
        self,
        generation_config,
        has_default_max_length,
        input_ids_length,
    ):
        """Prepared max and min length in generation configs to avoid clashes between similar attributes"""

        if generation_config.max_new_tokens is not None:
            if not has_default_max_length and generation_config.max_length is not None:
                logger.warning(
                    f"Both `max_new_tokens` (={generation_config.max_new_tokens}) and `max_length`(="
                    f"{generation_config.max_length}) seem to have been set. `max_new_tokens` will take precedence. "
                    "Please refer to the documentation for more information. "
                    "(https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)"
                )
            generation_config.max_length = generation_config.max_new_tokens + input_ids_length

        elif has_default_max_length:
            if generation_config.max_length == DreamGenerationConfig().max_length:
                generation_config.max_length = generation_config.max_length + input_ids_length
                max_position_embeddings = getattr(self.config, "max_position_embeddings", None)
                if max_position_embeddings is not None:
                    generation_config.max_length = min(generation_config.max_length, max_position_embeddings)

        return generation_config

    def _prepare_generation_config(
        self, generation_config: Optional[DreamGenerationConfig], **kwargs: Dict
    ) -> DreamGenerationConfig:
        """
        Prepares the base generation config, then applies any generation configuration options from kwargs. This
        function handles retrocompatibility with respect to configuration files.
        """
        # priority: `generation_config` argument > `model.generation_config` (the default generation config)
        using_model_generation_config = False
        if generation_config is None:
            generation_config = DreamGenerationConfig.from_model_config(self.config)
            using_model_generation_config = True

        # `torch.compile` can't compile `copy.deepcopy`, arguments in `kwargs` that are part of `generation_config`
        # will mutate the object with `.update`. As such, passing these arguments through `kwargs` is disabled -- an
        # exception will be raised in `_validate_model_kwargs`
        if not is_torchdynamo_compiling():
            generation_config = copy.deepcopy(generation_config)
            _kwargs = generation_config.update(**kwargs)
            # If `generation_config` is provided, let's fallback ALL special tokens to the default values for the model
            if not using_model_generation_config:
                if generation_config.bos_token_id is None:
                    generation_config.bos_token_id = self.generation_config.bos_token_id
                if generation_config.eos_token_id is None:
                    generation_config.eos_token_id = self.generation_config.eos_token_id
                if generation_config.pad_token_id is None:
                    generation_config.pad_token_id = self.generation_config.pad_token_id
                if generation_config.mask_token_id is None:
                    generation_config.mask_token_id = self.generation_config.mask_token_id

        return generation_config

    def _prepare_special_tokens(
        self,
        generation_config: DreamGenerationConfig,
        device: Optional[Union[torch.device, str]] = None,
    ):
        """
        Prepares the special tokens for generation, overwriting the generation config with their processed versions
        converted to tensor.
        Note that `generation_config` is changed in place and stops being serializable after this method is called.
        That is no problem if called within `generate` (`generation_config` is a local copy that doesn't leave the
        function). However, if called outside `generate`, consider creating a copy of `generation_config` first.
        """

        # Convert special tokens to tensors
        def _tensor_or_none(token, device=None):
            if token is None:
                return token

            device = device if device is not None else self.device
            if isinstance(token, torch.Tensor):
                return token.to(device)
            return torch.tensor(token, device=device, dtype=torch.long)

        bos_token_tensor = _tensor_or_none(generation_config.bos_token_id, device=device)
        eos_token_tensor = _tensor_or_none(generation_config.eos_token_id, device=device)
        pad_token_tensor = _tensor_or_none(generation_config.pad_token_id, device=device)
        mask_token_tensor = _tensor_or_none(generation_config.mask_token_id, device=device)

        # We can have more than one eos token. Always treat it as a 1D tensor (when it exists).
        if eos_token_tensor is not None and eos_token_tensor.ndim == 0:
            eos_token_tensor = eos_token_tensor.unsqueeze(0)

        # Set pad token if unset (and there are conditions to do so)
        if pad_token_tensor is None and eos_token_tensor is not None:
            pad_token_tensor = eos_token_tensor[0]
            logger.warning(f"Setting `pad_token_id` to `eos_token_id`:{pad_token_tensor} for open-end generation.")

        # Update generation config with the updated special tokens tensors
        # NOTE: this must be written into a different attribute name than the one holding the original special tokens
        # (in their non-tensor form), in order to enable end-to-end compilation. See
        # https://pytorch.org/docs/stable/torch.compiler_cudagraph_trees.html#limitations
        generation_config._bos_token_tensor = bos_token_tensor
        generation_config._eos_token_tensor = eos_token_tensor
        generation_config._pad_token_tensor = pad_token_tensor
        generation_config._mask_token_tensor = mask_token_tensor

    @torch.no_grad()
    def diffusion_generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        generation_config: Optional[DreamGenerationConfig] = None,
        **kwargs,
    ) -> Union[DreamModelOutput, torch.LongTensor]:
        # 1. Handle `generation_config` and kwargs that might update it, and validate the `.generate()` call
        _debug_tidal = kwargs.pop('debug_tidal', False)
        generation_config = self._prepare_generation_config(generation_config, **kwargs)
        if _debug_tidal:
            generation_config.debug_tidal = True

        # 2. Define model inputs
        assert inputs is not None
        input_ids = inputs
        device = input_ids.device
        attention_mask = kwargs.pop("attention_mask", None)
        self._prepare_special_tokens(generation_config, device=device)

        # 3. Prepare `max_length`.
        input_ids_length = input_ids.shape[-1]
        has_default_max_length = kwargs.get("max_length") is None and generation_config.max_length is not None
        generation_config = self._prepare_generated_length(
            generation_config=generation_config,
            has_default_max_length=has_default_max_length,
            input_ids_length=input_ids_length,
        )

        self._validate_generated_length(generation_config, input_ids_length, has_default_max_length)
        
        # 4. Check input_ids
        if not is_torchdynamo_compiling() and self.device.type != input_ids.device.type:
            warnings.warn(
                "You are calling .generate() with the `input_ids` being on a device type different"
                f" than your model's device. `input_ids` is on {input_ids.device.type}, whereas the model"
                f" is on {self.device.type}. You may experience unexpected behaviors or slower generation."
                " Please make sure that you have put `input_ids` to the"
                f" correct device by calling for example input_ids = input_ids.to('{self.device.type}') before"
                " running `.generate()`.",
                UserWarning,
            )
        if (
            hasattr(generation_config, "pad_token_id") and
            torch.any(input_ids == generation_config.pad_token_id) and 
            attention_mask is None
        ):
            warnings.warn(
                "Padding was detected but no attention mask is passed here. For correct "
                "generation results, please set `attention_mask` when batch-padding inputs.",
                UserWarning,
            )

        input_ids, attention_mask = self._expand_inputs_for_generation(
            expand_size=generation_config.num_return_sequences,
            input_ids=input_ids,
            attention_mask=attention_mask 
        )
        threshold = kwargs.get("threshold", 0.9)
        block_length = kwargs.get("block_length", 32)
        dual_cache = kwargs.get("dual_cache", False)

        result = self._sample(
            input_ids,
            attention_mask=attention_mask,
            generation_config=generation_config,
            threshold=threshold,
            block_length=block_length,
            dual_cache=dual_cache
        )
        return result

    def _sample(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.LongTensor],
        generation_config: DreamGenerationConfig,
        threshold: Optional[float] = 0.9,
        block_length: Optional[int] = 32,
        dual_cache: bool = False,
    ) -> Union[DreamModelOutput, torch.LongTensor]:
        # init values
        
        output_history = generation_config.output_history
        return_dict_in_generate = generation_config.return_dict_in_generate
        max_length = generation_config.max_length
        mask_token_id = generation_config.mask_token_id
        steps = generation_config.steps
        temperature = generation_config.temperature
        top_p = generation_config.top_p
        top_k = generation_config.top_k
        alg = generation_config.alg
        alg_temp = generation_config.alg_temp
        debug_tidal = getattr(generation_config, 'debug_tidal', False)

        histories = [] if (return_dict_in_generate and output_history) else None

        # Check if using tidal algorithm
        use_tidal = alg in ('tidal_continuous', 'tidal_confidence_scaled', 'confidence_scaled',
                            'uzp_v2', 'stability_aware')
        use_continuous = (alg == 'tidal_continuous')
        use_tidal_confidence_scaled = (alg in ('tidal_confidence_scaled', 'confidence_scaled'))
        use_uzp_v2 = (alg == 'uzp_v2')
        use_stability_aware = (alg == 'stability_aware')
        

        # TIDAL state variables
        ema_entropy = 1.5
        ema_resolve = 4.0
        prev_entropy = None
        prev_block_size = 0
        quota_scale = 1.0  # For tidal_hybrid: scale factor for quota
        # Stability-aware state
        prev_predictions = None  # (B, block_sz) previous step predictions
        stable_count = None  # (B, block_sz) consecutive stable steps

        # NFE counter
        num_nfe = 0

        # pad input_ids to max_length
        x = F.pad(input_ids, (0, max_length - input_ids.shape[1]), value=mask_token_id)
        gen_length = max_length - input_ids.shape[1]
        
        # Handle block configuration
        if block_length is None:
            block_length = gen_length  # Default: single block (original behavior)

        # Ensure block_length doesn't exceed gen_length
        if block_length > gen_length:
            block_length = gen_length

        assert gen_length % block_length == 0, f"gen_length ({gen_length}) must be divisible by block_length ({block_length})"
        num_blocks = gen_length // block_length

        # Ensure steps is divisible by num_blocks by adjusting block_length if needed
        if steps % num_blocks != 0:
            # First check if default block_length works
            default_num_blocks = gen_length // block_length
            if steps % default_num_blocks == 0:
                num_blocks = default_num_blocks
            else:
                # Find the smallest num_blocks (largest block_length) that makes steps divisible
                # This gives more steps per block for better threshold adjustment
                for candidate_blocks in range(steps, 0, -1):  # Start from largest num_blocks
                    if steps % candidate_blocks == 0:
                        potential_block_length = gen_length // candidate_blocks
                        if potential_block_length >= 1:
                            block_length = potential_block_length
                            num_blocks = candidate_blocks
                            break

        assert steps % num_blocks == 0, f"steps ({steps}) must be divisible by num_blocks ({num_blocks})"
        steps_per_block = steps // num_blocks
        timesteps = torch.linspace(1, generation_config.eps, steps_per_block + 1, device=x.device)

        if attention_mask is not None and torch.any(attention_mask == 0.0):
            # we do not mask the [MASK] tokens so value = 1.0
            attention_mask = F.pad(attention_mask, (0, max_length - attention_mask.shape[1]), value=1.0)
            tok_idx = attention_mask.long().cumsum(-1) - 1
            tok_idx.masked_fill_(attention_mask == 0, 1)
            # attention_mask is of shape [B, N]
            # broadcast to [B, 1, N, N]
            attention_mask = torch.logical_and(
                attention_mask.unsqueeze(1).unsqueeze(-2),
                attention_mask.unsqueeze(1).unsqueeze(-1),
            )
        else:
            tok_idx = None
            attention_mask = "full"

        # Initialize cache for the prompt
        past_key_values = None

        # Process each block
        for num_block in range(num_blocks):
            
            current_block_start = input_ids.shape[1] + num_block * block_length
            current_block_end = current_block_start + block_length

            # update cache
            num_nfe += 1
            model_output = self(x, attention_mask, tok_idx, use_cache=True)
            past_key_values = model_output.past_key_values
            logits = model_output.logits
            logits = torch.cat([logits[:,:1], logits[:, :-1]], dim=1)
            confidence, x0 = sample_tokens(logits, temperature=temperature, top_p=top_p, top_k=top_k)
            x[:, current_block_start] = x0[:, current_block_start]

            # TIDAL: Initial transfer matching LLaDA's base_threshold=0.9 behavior
            # In LLaDA, after warm pass, tokens with confidence >= 0.9 are locked
            # before the refinement loop starts. Dream must match this.
            # Initial transfer for all tidal methods (including confidence_scaled)
            if use_tidal:
                blk_slice = slice(current_block_start, current_block_end)
                mask_init = (x[:, blk_slice] == mask_token_id)
                if mask_init.any():
                    conf_blk = confidence[:, blk_slice]
                    transfer_init = mask_init & (conf_blk >= threshold)  # threshold=0.9
                    if transfer_init.any():
                        x[:, blk_slice][transfer_init] = x0[:, blk_slice][transfer_init]

            # Extract only previous block cache
            if not dual_cache:
                new_past_key_values = []
                for i in range(len(past_key_values)):
                    new_past_key_values.append(())
                    for j in range(len(past_key_values[i])):
                        new_past_key_values[i] += (past_key_values[i][j][:, :current_block_start, :],)
                past_key_values = new_past_key_values
            else:
                replace_position = torch.zeros_like(x, dtype=torch.bool)
                replace_position[:, current_block_start:current_block_end] = 1

            # Stability tracking: used by stability_aware
            if use_stability_aware or use_stability_aware:
                warm_logits_blk = logits[:, current_block_start:current_block_end]
                prev_predictions = torch.argmax(warm_logits_blk, dim=-1)
                stable_count = torch.zeros(x.size(0), block_length, dtype=torch.long, device=x.device)


            # Compute entropy for TIDAL adaptive threshold
            if use_tidal:
                probs = torch.softmax(logits[:, current_block_start:current_block_end].to(torch.float64), dim=-1)
                mean_entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean().item()
                resolve_rate = block_length / steps_per_block if steps_per_block > 0 else 4.0

                result = compute_adaptive_threshold(
                    base_threshold=threshold,
                    mean_entropy=mean_entropy,
                    resolve_rate=resolve_rate,
                    prev_entropy=prev_entropy,
                    use_continuous=use_continuous,
                    use_tidal_confidence_scaled=use_tidal_confidence_scaled,
                    ema_entropy=ema_entropy,
                    ema_resolve=ema_resolve,
                    quota_scale=quota_scale,
                )
                adaptive_threshold, ema_entropy, ema_resolve, quota_scale = result[0], result[1], result[2], result[3]
            else:
                adaptive_threshold = threshold

            i = 1
            while True:
                # Use cache for generation
                if dual_cache:
                    mask_index = (x[:, current_block_start:current_block_end] == mask_token_id)
                else:
                    mask_index = (x[:, current_block_start:] == mask_token_id)
                
                # Prepare attention mask for cached generation
                if attention_mask != "full":
                    # Adjust attention mask for current position
                    current_attention_mask = attention_mask[:, :, :, current_block_start:]
                else:
                    current_attention_mask = attention_mask
                
                if dual_cache:
                    num_nfe += 1
                    model_output = self(x[:, current_block_start:current_block_end], current_attention_mask,
                                    tok_idx[:, current_block_start:current_block_end] if tok_idx is not None else None,
                                    past_key_values=past_key_values, use_cache=True, dual_cache=dual_cache, replace_position=replace_position)
                else:
                    num_nfe += 1
                    model_output = self(x[:, current_block_start:], current_attention_mask,
                                    tok_idx[:, current_block_start:] if tok_idx is not None else None,
                                    past_key_values=past_key_values, use_cache=True)
                logits = model_output.logits
                logits = torch.cat([logits[:,:1], logits[:, :-1]], dim=1)

                # Stability tracking: update for stability_aware
                if use_stability_aware or use_stability_aware:
                    if dual_cache:
                        blk_preds = torch.argmax(logits, dim=-1)  # logits is (B, block_sz, V)
                        mask_blk = (x[:, current_block_start:current_block_end] == mask_token_id)
                    else:
                        blk_preds = torch.argmax(logits[:, current_block_start:current_block_end], dim=-1)
                        mask_blk = (x[:, current_block_start:current_block_end] == mask_token_id)
                    # Ensure blk_preds and prev_predictions have same size
                    blk_sz = blk_preds.size(1)
                    same_pred = (blk_preds == prev_predictions[:, :blk_sz]) & mask_blk
                    stable_count[:, :blk_sz][same_pred] += 1
                    stable_count[:, :blk_sz][~same_pred & mask_blk] = 0
                    prev_predictions[:, :blk_sz] = torch.where(mask_blk, blk_preds, prev_predictions[:, :blk_sz])

                # ============================
                if alg == 'confidence_threshold' or use_tidal:
                    mask_logits = logits[mask_index]

                    confidence, x0 = sample_tokens(mask_logits, temperature=temperature, top_p=top_p, top_k=top_k)

                    if dual_cache:
                        x_ = torch.zeros_like(x[:, current_block_start:current_block_end], device=self.device, dtype=torch.long) + mask_token_id
                        full_confidence = torch.full_like(x[:, current_block_start:current_block_end], -torch.inf, device=self.device, dtype=logits.dtype)
                    else:
                        x_ = torch.zeros_like(x[:, current_block_start:], device=self.device, dtype=torch.long) + mask_token_id
                        full_confidence = torch.full_like(x[:, current_block_start:], -torch.inf, device=self.device, dtype=logits.dtype)

                    x_[mask_index] = x0.clone()
                    full_confidence[mask_index] = confidence
                    full_confidence[:, block_length:] = -torch.inf

                    # Select all masked tokens
                    current_transfer_tokens = (x[:, current_block_start:current_block_end] == mask_token_id).sum().item()

                    selected_confidence, select_index = torch.topk(full_confidence, current_transfer_tokens)
                    transfer_index = torch.zeros_like(x_, device=x.device, dtype=torch.bool)

                    select_index = select_index.to(x.device)
                    transfer_index[0, select_index[0]] = True
                    # Apply adaptive threshold filtering (for all tidal algorithms)
                    if use_tidal_confidence_scaled:
                        # Entropy-Weighted Threshold (0 extra hyper-params)
                        # τ = threshold - gap*sat, gap = 1-threshold
                        # sat = 1-exp(-entropy): natural saturation, no coefficient
                        full_probs = F.softmax(logits[mask_index].to(torch.float64), dim=-1)
                        full_confs = full_probs.max(dim=-1).values

                        entropy_blk = -(full_probs * full_probs.log()).sum(dim=-1)
                        if entropy_blk.numel() > 0:
                            mean_entropy = entropy_blk.mean().item()
                            sat = 1.0 - math.exp(-mean_entropy)
                            # Scale gap by confidence CV: high CV→model discriminates→larger gap
                            conf_std = full_confs.std().item() if full_confs.numel() > 1 else 0.0
                            conf_mean = full_confs.mean().item() if full_confs.numel() > 1 else full_confs.item()
                            cv = conf_std / (conf_mean + 1e-8)
                            gap = (1.0 - threshold) * math.tanh(cv)
                            dynamic_threshold = threshold - gap * sat
                            dynamic_threshold = max(threshold - gap, min(threshold, dynamic_threshold))
                        else:
                            dynamic_threshold = threshold
                            sat = 0.0
                        if num_block == 0:
                            dynamic_threshold = threshold
                        transfer_mask_cv2 = full_confidence >= dynamic_threshold
                        max_idx = torch.argmax(full_confidence, dim=1, keepdim=True)
                        force_mask = torch.zeros_like(transfer_mask_cv2).scatter_(1, max_idx, True)
                        transfer_index_cv2 = (transfer_mask_cv2 | force_mask) & mask_index
                        if dual_cache:
                            x[:, current_block_start:current_block_end][transfer_index_cv2] = x_[transfer_index_cv2]
                        else:
                            x[:, current_block_start:][transfer_index_cv2] = x_[transfer_index_cv2]
                        if debug_tidal:
                            n_transferred = transfer_index_cv2.sum().item()
                            print(f"[DEBUG conf_v2 block{num_block}] entropy={mean_entropy:.3f} sat={sat:.3f} τ={dynamic_threshold:.3f} transfer={n_transferred}/{mask_index.sum().item()}")
                        number_transfer_tokens = 0
                    elif use_uzp_v2:
                        # Decoded-Ratio Dynamic Threshold (0 extra hyper-params)
                        # α = (1-threshold): natural gap, entirely from threshold
                        # τ ∈ [2*threshold-1, threshold]
                        block_masked_count = mask_index.sum().item() / x.size(0)
                        block_total = max(block_length, 1)
                        decoded_ratio = 1.0 - block_masked_count / block_total
                        alpha = 1.0 - threshold
                        dynamic_threshold = threshold - alpha * (1.0 - decoded_ratio)
                        dynamic_threshold = max(threshold - alpha, min(threshold, dynamic_threshold))
                        if num_block == 0:
                            dynamic_threshold = threshold
                        transfer_mask = full_confidence >= dynamic_threshold
                        max_idx = torch.argmax(full_confidence, dim=1, keepdim=True)
                        force_mask = torch.zeros_like(transfer_mask).scatter_(1, max_idx, True)
                        transfer_index_uzp_v2 = (transfer_mask | force_mask) & mask_index
                        if dual_cache:
                            x[:, current_block_start:current_block_end][transfer_index_uzp_v2] = x_[transfer_index_uzp_v2]
                        else:
                            x[:, current_block_start:][transfer_index_uzp_v2] = x_[transfer_index_uzp_v2]
                        if debug_tidal:
                            n_transferred = transfer_index_uzp_v2.sum().item()
                            print(f"[DEBUG uzp_v2 block{num_block}] decoded={decoded_ratio:.2f} τ={dynamic_threshold:.3f} transfer={n_transferred}/{block_masked_count}")
                        number_transfer_tokens = 0
                    elif use_stability_aware:
                        # Entropy-Aware Stability Filter (0 extra hyper-params)
                        # Dynamic threshold from entropy (same as conf_v2)
                        # Stability: stable predictions → dynamic τ; unstable → threshold
                        block_masked_count = mask_index.sum().item() / x.size(0)
                        block_total = max(block_length, 1)
                        decoded_ratio = 1.0 - block_masked_count / block_total
                        if dual_cache:
                            mask_blk = (x[:, current_block_start:current_block_end] == mask_token_id)
                        else:
                            mask_blk = (x[:, current_block_start:] == mask_token_id)
                        full_probs = F.softmax(logits[mask_index].to(torch.float64), dim=-1)
                        full_confs_stab = full_probs.max(dim=-1).values

                        entropy_blk = -(full_probs * full_probs.log()).sum(dim=-1)
                        if entropy_blk.numel() > 0:
                            mean_entropy = entropy_blk.mean().item()
                            sat = 1.0 - math.exp(-mean_entropy)
                            # Scale gap by confidence CV: high CV→model discriminates→larger gap
                            conf_std = full_confs_stab.std().item() if full_confs_stab.numel() > 1 else 0.0
                            conf_mean = full_confs_stab.mean().item() if full_confs_stab.numel() > 1 else full_confs_stab.item()
                            cv = conf_std / (conf_mean + 1e-8)
                            gap = (1.0 - threshold) * math.tanh(cv)
                            dynamic_threshold = threshold - gap * sat
                            dynamic_threshold = max(threshold - gap, min(threshold, dynamic_threshold))
                        else:
                            dynamic_threshold = threshold
                        if num_block == 0:
                            dynamic_threshold = threshold
                        # Apply per-position threshold and stability filter (vectorized)
                        per_pos_threshold = torch.full_like(full_confidence, dynamic_threshold)
                        if i > 0 and stable_count is not None:
                            # Unstable positions require base_threshold instead of dynamic_threshold
                            if dual_cache:
                                unstable = mask_blk & (stable_count == 0)
                            else:
                                unstable = torch.zeros_like(full_confidence, dtype=torch.bool)
                                unstable[:, :block_length] = mask_blk & (stable_count == 0)
                            per_pos_threshold[unstable] = threshold
                        transfer_mask_ms = full_confidence >= per_pos_threshold
                        max_idx = torch.argmax(full_confidence, dim=1, keepdim=True)
                        force_mask = torch.zeros_like(transfer_mask_ms).scatter_(1, max_idx, True)
                        transfer_index_ms = (transfer_mask_ms | force_mask) & mask_index
                        if dual_cache:
                            x[:, current_block_start:current_block_end][transfer_index_ms] = x_[transfer_index_ms]
                        else:
                            x[:, current_block_start:][transfer_index_ms] = x_[transfer_index_ms]
                        if debug_tidal:
                            n_transferred = transfer_index_ms.sum().item()
                            n_unstable = (stable_count == 0).sum().item() if stable_count is not None else 0
                            print(f"[DEBUG multi-stage block{num_block}] entropy={mean_entropy:.3f} τ={dynamic_threshold:.3f} unstable={n_unstable} transfer={n_transferred}/{block_masked_count}")
                        number_transfer_tokens = 0
                    else:
                        # Fallback: generic adaptive_threshold (tidal_manual)
                        for k in range(1, current_transfer_tokens):
                            if selected_confidence[0, k] < adaptive_threshold:
                                transfer_index[0, select_index[0, k]] = False
                        # Apply transfer_index (only for generic fallback)
                        if dual_cache:
                            x[:, current_block_start:current_block_end][transfer_index] = x_[transfer_index]
                        else:
                            x[:, current_block_start:][transfer_index] = x_[transfer_index]
                else:
                    if i == steps_per_block:
                        break
                    t = timesteps[i]
                    s = timesteps[i + 1]
                    mask_index[:, block_length:] = False
                    mask_logits = logits[mask_index]
                    confidence, x0 = sample_tokens(mask_logits, temperature, top_p=top_p, top_k=top_k, neg_entropy=True)
                    num_mask_token = mask_index.sum() / mask_index.shape[0]
                    number_transfer_tokens = int(num_mask_token * (1 - s / t)) if i < steps_per_block - 1 else int(num_mask_token)
                    if dual_cache:
                        full_confidence = torch.full_like(x[:, current_block_start:current_block_end], -torch.inf, device=self.device, dtype=logits.dtype)
                    else:
                        full_confidence = torch.full_like(x[:, current_block_start:], -torch.inf, device=self.device, dtype=logits.dtype)
                    full_confidence[mask_index] = confidence
                    full_confidence[:, block_length:] = -torch.inf

                    if use_uzp_v2:
                        # Decoded-Ratio Dynamic Threshold (0 extra hyper-params)
                        # α = (1-threshold): entirely derived from threshold
                        block_masked_count = mask_index.sum().item() / x.size(0)
                        block_total = max(block_length, 1)
                        decoded_ratio = 1.0 - block_masked_count / block_total

                        alpha = 1.0 - threshold
                        dynamic_threshold = threshold - alpha * (1.0 - decoded_ratio)
                        dynamic_threshold = max(threshold - alpha, min(threshold, dynamic_threshold))

                        # Apply scalar threshold filtering
                        transfer_mask = full_confidence >= dynamic_threshold
                        # Anti-hang: always transfer max-confidence masked token
                        max_idx = torch.argmax(full_confidence, dim=1, keepdim=True)
                        force_mask = torch.zeros_like(transfer_mask).scatter_(1, max_idx, True)
                        transfer_index_uzp_v2 = (transfer_mask | force_mask) & mask_index

                        # Token transfer
                        if dual_cache:
                            x_ = torch.zeros_like(x[:, current_block_start:current_block_end], device=self.device, dtype=torch.long) + mask_token_id
                        else:
                            x_ = torch.zeros_like(x[:, current_block_start:], device=self.device, dtype=torch.long) + mask_token_id
                        x_[mask_index] = x0.clone()

                        if dual_cache:
                            x[:, current_block_start:current_block_end][transfer_index_uzp_v2] = x_[transfer_index_uzp_v2]
                        else:
                            x[:, current_block_start:][transfer_index_uzp_v2] = x_[transfer_index_uzp_v2]

                        # Skip normal token transfer
                        number_transfer_tokens = 0

                    if use_stability_aware:
                        # Entropy-Aware Stability Filter (0 extra hyper-params)
                        # Dynamic threshold from entropy; stable→dynamic τ, unstable→base_threshold
                        block_masked_count = mask_index.sum().item() / x.size(0)
                        block_total = max(block_length, 1)
                        decoded_ratio = 1.0 - block_masked_count / block_total

                        if dual_cache:
                            mask_blk = (x[:, current_block_start:current_block_end] == mask_token_id)
                        else:
                            mask_blk = (x[:, current_block_start:] == mask_token_id)

                        full_probs = F.softmax(logits[mask_index].to(torch.float64), dim=-1)
                        full_confs_stab = full_probs.max(dim=-1).values

                        entropy_blk = -(full_probs * full_probs.log()).sum(dim=-1)
                        if entropy_blk.numel() > 0:
                            mean_entropy = entropy_blk.mean().item()
                            sat = 1.0 - math.exp(-mean_entropy)
                            # Scale gap by confidence CV: high CV→model discriminates→larger gap
                            conf_std = full_confs_stab.std().item() if full_confs_stab.numel() > 1 else 0.0
                            conf_mean = full_confs_stab.mean().item() if full_confs_stab.numel() > 1 else full_confs_stab.item()
                            cv = conf_std / (conf_mean + 1e-8)
                            gap = (1.0 - threshold) * math.tanh(cv)
                            dynamic_threshold = threshold - gap * sat
                            dynamic_threshold = max(threshold - gap, min(threshold, dynamic_threshold))
                        else:
                            dynamic_threshold = threshold

                        # Vectorized per-position threshold with stability filter
                        per_pos_threshold = torch.full_like(full_confidence, dynamic_threshold)
                        if i > 0 and stable_count is not None:
                            if dual_cache:
                                unstable = mask_blk & (stable_count == 0)
                            else:
                                unstable = torch.zeros_like(full_confidence, dtype=torch.bool)
                                unstable[:, :block_length] = mask_blk & (stable_count == 0)
                            per_pos_threshold[unstable] = threshold
                        # Apply per-position threshold: above threshold → transfer
                        transfer_index = (full_confidence >= per_pos_threshold) & mask_index
                        # Anti-hang: always transfer max confidence token
                        max_idx = torch.argmax(full_confidence, dim=1, keepdim=True)
                        force_mask = torch.zeros_like(transfer_index, dtype=torch.bool).scatter_(1, max_idx, True)
                        transfer_index = (transfer_index | force_mask) & mask_index
                        # Apply token transfer
                        if dual_cache:
                            x_ = torch.zeros_like(x[:, current_block_start:current_block_end], device=self.device, dtype=torch.long) + mask_token_id
                        else:
                            x_ = torch.zeros_like(x[:, current_block_start:], device=self.device, dtype=torch.long) + mask_token_id
                        x_[mask_index] = x0.clone()
                        if dual_cache:
                            row_indices = torch.arange(x.size(0), device=self.device).unsqueeze(1).expand_as(transfer_index)
                            x[:, current_block_start:current_block_end][row_indices, transfer_index] = x_[row_indices, transfer_index]
                        else:
                            row_indices = torch.arange(x.size(0), device=self.device).unsqueeze(1).expand_as(transfer_index)
                            x[:, current_block_start:][row_indices, transfer_index] = x_[row_indices, transfer_index]
                        number_transfer_tokens = 0

                    if number_transfer_tokens > 0:
                        if alg_temp is None or alg_temp == 0:
                            _, transfer_index = torch.topk(full_confidence, number_transfer_tokens)
                        else:
                            full_confidence = full_confidence / alg_temp
                            full_confidence = F.softmax(full_confidence, dim=-1)
                            transfer_index = torch.multinomial(full_confidence, num_samples=number_transfer_tokens)
                        if dual_cache:
                            x_ = torch.zeros_like(x[:, current_block_start:current_block_end], device=self.device, dtype=torch.long) + mask_token_id
                        else:
                            x_ = torch.zeros_like(x[:, current_block_start:], device=self.device, dtype=torch.long) + mask_token_id
                        x_[mask_index] = x0.clone()
                        row_indices = torch.arange(x.size(0), device=self.device).unsqueeze(1).expand_as(transfer_index)
                        if dual_cache:
                            x[:, current_block_start:current_block_end][row_indices,transfer_index] = x_[row_indices,transfer_index]
                        else:
                            x[:, current_block_start:][row_indices,transfer_index] = x_[row_indices,transfer_index]
                    i += 1

                if (x[:, current_block_start:current_block_end] == mask_token_id).sum() == 0:
                    break

            # Update TIDAL state for next block
            if use_tidal:
                prev_entropy = mean_entropy
                prev_block_size = block_length
                # quota_scale is already updated in compute_adaptive_threshold

        if return_dict_in_generate:
            return DreamModelOutput(
                sequences=x,
                history=histories,
                nfe=num_nfe,
            )
        else:
            return x, num_nfe```

# eval.py
```python
# Copyright 2025 NVIDIA CORPORATION & AFFILIATES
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
#
# SPDX-License-Identifier: Apache-2.0
# Modified from Dream repos: https://github.com/HKUNLP/Dream

import logging
import gc
from datetime import timedelta
from typing import List, Optional, Tuple, Type, TypeVar, Union
import torch
import torch.nn.functional as F
import transformers
from accelerate import (
    Accelerator,
    InitProcessGroupKwargs,
)
from datasets import Dataset
from packaging import version
from tqdm import tqdm

from lm_eval import utils
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
def get_dtype(dtype=None):
    """Get torch dtype from string or return default."""
    if dtype is None:
        return torch.float32
    if isinstance(dtype, str):
        if dtype == "auto":
            return torch.float32
        return getattr(torch, dtype)
    return dtype
from lm_eval.__main__ import cli_evaluate
from model.generation_utils_block import DreamGenerationMixin
import types
from model.configuration_dream import DreamConfig
from model.modeling_dream import DreamModel
import time
import os
import json

eval_logger = logging.getLogger(__name__)
T = TypeVar("T", bound="LM")

@register_model("dream")
class Dream(LM):
    def __init__(
        self,
        pretrained: Union[str, transformers.PreTrainedModel],
        batch_size: Optional[Union[int, str]] = 1,
        device: Optional[str] = "cuda",
        dtype: Optional[Union[str, torch.dtype]] = "auto",
        max_new_tokens: Optional[int] = 128,
        max_length: Optional[int] = 2048,
        add_bos_token: Optional[bool] = False,
        nll_type: Optional[str] = "mc",
        log_type: Optional[str] = "ftb",
        mc_num: Optional[int] = 128,
        classifier_free_guidance: Optional[float] = 1.0,
        sampling_eps: Optional[float] = 1e-3,
        diffusion_steps: Optional[int] = 128,
        trust_remote_code: Optional[bool] = True,
        parallelize: Optional[bool] = False,
        autogptq: Optional[Union[bool, str]] = False,
        temperature: Optional[float] = 0.0,
        top_p: Optional[float] = None,
        top_k: Optional[float] = None,
        alg: Optional[str] = "entropy",
        alg_temp: Optional[float] = 0.0,
        escape_until: Optional[bool] = False,
        threshold: Optional[float] = 0.9,
        apply_chat_template: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        dual_cache: Optional[bool] = False,
        debug_tidal: Optional[bool] = False,
        save_dir: Optional[str] = None,
        confidence_predictor_path: Optional[str] = None,
        threshold_predictor_path: Optional[str] = None,
        oracle_predictor_path: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__()

        # prepare for parallelism
        assert isinstance(device, str)
        assert isinstance(pretrained, str)
        assert isinstance(batch_size, (int, str))

        gpus = torch.cuda.device_count()
        accelerator_kwargs = InitProcessGroupKwargs(timeout=timedelta(weeks=52))
        accelerator = Accelerator(kwargs_handlers=[accelerator_kwargs])
        if accelerator.num_processes > 1:
            self.accelerator = accelerator

        if "npu" in accelerator.device.type:
            gpus = torch.npu.device_count()

        # using one process with no model parallelism
        if not (parallelize or accelerator.num_processes > 1):
            # use user-passed device
            device_list = set(
                ["cuda", "cpu"]
                + [f"cuda:{i}" for i in range(gpus)]
                + ["mps", "mps:0"]
                + [f"npu:{i}" for i in range(gpus)]
            )
            if device and device in device_list:
                self._device = torch.device(device)
                eval_logger.info(f"Using device '{device}'")
                if device in ("mps", "mps:0") and version.parse(
                    torch.__version__
                ) < version.parse("2.1"):
                    raise RuntimeError(
                        f"mps requires torch >= 2.1. You have {torch.__version__}"
                    )
            else:
                eval_logger.info("Device not specified")
                eval_logger.info(f"Cuda Available? {torch.cuda.is_available()}")
                self._device = (
                    torch.device("cuda")
                    if torch.cuda.is_available()
                    else torch.device("cpu")
                )
        else:  # Parallelism managed by accelerate
            if device != "cuda":
                eval_logger.info(
                    f"Using `accelerate launch` or `parallelize=True`, device '{device}' will be overridden when placing model."
                )
            # TODO: include in warning that `load_in_8bit` etc. affect this too
            self._device = (
                self.accelerator.device
                if hasattr(self, "accelerator")
                else torch.device(device)
            )

        self.batch_size_per_gpu = batch_size
        if isinstance(batch_size, str):
            self.batch_size_per_gpu = int(batch_size)
        self._create_model_and_tokenizer(pretrained, dtype, trust_remote_code, confidence_predictor_path, threshold_predictor_path, oracle_predictor_path)

        if isinstance(pretrained, str):
            if gpus >= 1 or str(self.device) == "mps":
                # TODO: can remove this whole snippet except in the mps case, perhaps?
                if not (parallelize or autogptq or hasattr(self, "accelerator")):
                    # place model onto device requested manually,
                    # if not using HF Accelerate or device_map
                    # or any other option that preloads model onto device
                    try:
                        self.model.to(self.device)
                    except ValueError:
                        eval_logger.debug(
                            "Failed to place model onto specified device. This may be because the model is quantized via `bitsandbytes` or `device_map` is provided. If the desired GPU is being used, this message is safe to ignore."
                        )
            # multigpu data-parallel support when launched with accelerate
            if gpus > 1:
                if accelerator.num_processes > 1:
                    if parallelize:
                        eval_logger.warning(
                            "You are both using a HF Accelerate `device_map` (`--model_args parallelize=True`) and launching via `accelerate launch`. This will attempt to do model and data parallelism depending on the resources available."
                        )
                    elif gpus > accelerator.num_processes:
                        eval_logger.warning(
                            "WARNING: The number of total system GPUs does not match the number of spawned processes. "
                            "If you would like to use data parallelism, please launch the script "
                            "with 'accelerate launch *script*'. "
                            f"Current run will proceed with {accelerator.num_processes} devices."
                        )
                        if self.accelerator.is_local_main_process:
                            eval_logger.info(
                                f"Using {gpus} devices with data parallelism"
                            )

                    self._device = torch.device(f"{accelerator.device}")
                    self.accelerator = accelerator

                    self._rank = self.accelerator.local_process_index
                    self._world_size = self.accelerator.num_processes
                else:
                    # if we aren't launching via accelerate, ditch
                    self._rank = 0
                    self._world_size = 1
        else:
            # if a PreTrainedModel was passed into HFLM, we forgo distributed setup.
            eval_logger.warning(
                "Passed an already-initialized model through `pretrained`, assuming single-process call to evaluate() or custom distributed integration"
            )
            self._rank = 0
            self._world_size = 1

        self.max_length = max_length
        self.add_bos_token = add_bos_token
        # generation params
        self.max_new_tokens = max_new_tokens
        self.diffusion_steps = diffusion_steps
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.alg = alg
        self.alg_temp = alg_temp
        self.escape_until = escape_until
        self.threshold = threshold
        # loglikelihood params
        self.nll_type = nll_type
        self.log_type = log_type
        self.mc_num = mc_num
        self.classifier_free_guidance = classifier_free_guidance
        self.sampling_eps = sampling_eps
        self.if_apply_chat_template = apply_chat_template
        self.use_cache = use_cache
        self.dual_cache = dual_cache
        self.debug_tidal = debug_tidal
        self.generated_token_num = 0
        self.total_nfe = 0
        self.save_dir = save_dir
    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def _create_model_and_tokenizer(self, pretrained, dtype, trust_remote_code, confidence_predictor_path=None, threshold_predictor_path=None, oracle_predictor_path=None):
        self.model = (
            DreamModel.from_pretrained(
                pretrained,
                torch_dtype=get_dtype(dtype),
                trust_remote_code=trust_remote_code,
            )
            .eval()
        ).to(self.device)

        # Load confidence head if provided
        if confidence_predictor_path and os.path.exists(confidence_predictor_path):
            self.model.load_confidence_head(confidence_predictor_path)
            print(f"Loaded confidence head from {confidence_predictor_path}")

        # Load threshold predictor if provided
        if threshold_predictor_path and os.path.exists(threshold_predictor_path):
            self.model.load_threshold_predictor(threshold_predictor_path)
            print(f"Loaded threshold predictor from {threshold_predictor_path}")

        # Load oracle predictor if provided
        if oracle_predictor_path and os.path.exists(oracle_predictor_path):
            self.model.load_oracle_predictor(oracle_predictor_path)
            print(f"Loaded oracle predictor from {oracle_predictor_path}")

        self.model.diffusion_generate = types.MethodType(DreamGenerationMixin.diffusion_generate, self.model)
        self.model._sample = types.MethodType(DreamGenerationMixin._sample, self.model)

        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            pretrained, trust_remote_code=trust_remote_code
        )

    def tok_decode(self, tokens, skip_special_tokens=True):
        return self.tokenizer.decode(tokens, skip_special_tokens=skip_special_tokens)

    def tok_encode(self, text, add_special_tokens=True):
        return self.tokenizer(
            text, return_tensors="pt", add_special_tokens=add_special_tokens
        ).input_ids
    @classmethod
    def create_from_arg_string(
        cls: Type[T], arg_string: str, additional_config: Optional[dict] = None
    ) -> T:
        """
        Creates an instance of the LM class using the given argument string and additional config.

        Parameters:
        - arg_string: A string containing arguments in the format key1=value1,key2=value2.
        - additional_config: Optional dictionary containing additional configuration parameters.

        Returns:
        - Instance of the LM class.
        """
        additional_config = {} if additional_config is None else additional_config
        args = utils.simple_parse_args_string(arg_string)
        args2 = {k: v for k, v in additional_config.items() if v is not None}
        return cls(**args, **args2)

    def apply_chat_template(
        self, chat_history, add_generation_prompt: bool = True
    ) -> str:
        """
        Method to apply a chat template to a list of chat history between user and model.
        """
        chat_templated = self.tokenizer.apply_chat_template(
            chat_history,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            continue_final_message=not add_generation_prompt,
        )

        return chat_templated

    @property
    def tokenizer_name(self) -> str:
        return self.tokenizer.name_or_path.replace("/", "__")

    def _generate_batch(self, prompts: List[str]) -> List[str]:
        if self.if_apply_chat_template:
            messages = [{"role": "user", "content": prompts[0]}]
            prompts = [self.apply_chat_template(messages)]
        else:
            if self.add_bos_token:
                prompts = [self.tokenizer.bos_token + p for p in prompts]
        # tokenize
        prompt_ids = self.tokenizer(prompts, return_tensors="pt", padding=True, padding_side="left").input_ids
        if len(prompt_ids) > self.max_length-self.max_new_tokens:
            eval_logger.warning(f"Prompt length {len(prompt_ids)} is larger than {self.max_length-self.max_new_tokens}, cutoff on the left side")
            prompt_ids = prompt_ids[-(self.max_length-self.max_new_tokens):]

        attn_mask = prompt_ids.ne(self.tokenizer.pad_token_id)
        prompt_ids = prompt_ids.to(device=self.device)
        attn_mask = attn_mask.to(device=self.device)

        generation_ids = self.model.diffusion_generate(
            prompt_ids,
            attention_mask=attn_mask,
            max_new_tokens=self.max_new_tokens,
            output_history=False,
            return_dict_in_generate=True,
            steps=self.diffusion_steps,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            alg=self.alg,
            alg_temp=self.alg_temp,
            threshold=self.threshold,
            dual_cache=self.dual_cache,
            debug_tidal=self.debug_tidal,
        )

        # decode
        self.generated_token_num += (generation_ids.sequences[0][prompt_ids.shape[1] :] != self.tokenizer.eos_token_id).sum().item()
        self.total_nfe += generation_ids.nfe if generation_ids.nfe is not None else 0
        print(f"generated_token_num: {self.generated_token_num}")
        responses = [
            self.tokenizer.decode(g[len(p) :].tolist()).split(self.tokenizer.eos_token)[0]
            for p, g in zip(prompt_ids, generation_ids.sequences)
        ]
        print('=' * 20)
        print('question: ', prompts[0])
        print('answer: ', responses[0])
        print('=' * 20, end='\n\n')
        return responses

    def generate_until(self, requests: List[Instance], disable_tqdm: bool = False):
        res = []
        if self.use_cache:
            from model.generation_utils_block import DreamGenerationMixin
            self.model.diffusion_generate = types.MethodType(DreamGenerationMixin.diffusion_generate, self.model)
            self.model._sample = types.MethodType(DreamGenerationMixin._sample, self.model)
        else:
            from model.generation_utils import DreamGenerationMixin
            self.model.diffusion_generate = types.MethodType(DreamGenerationMixin.diffusion_generate, self.model)
            self.model._sample = types.MethodType(DreamGenerationMixin._sample, self.model)

        processed_count = 0
        if self.save_dir is not None:
            os.makedirs(self.save_dir, exist_ok=True)
            rank = self.rank
            save_path = os.path.join(self.save_dir, f'rank_{rank}.jsonl')
            print(f"save_path: {save_path}")
            if os.path.exists(save_path):
                print(f"load from {save_path}")
                with open(save_path, 'r', encoding='utf-8') as f:
                    res = [json.loads(line) for line in f]
                    processed_count = len(res)
                print(f"processed_count: {processed_count}")

        pbar = tqdm(
            total=len(requests),
            # disable=(disable_tqdm or (self.rank != 0)),
            desc="Running generate_until requests",
        )
        start_time = time.time()
        for batch_idx in range(0, len(requests), self.batch_size):
            batch_requests = requests[batch_idx : batch_idx + self.batch_size]
            contexts, gen_args = zip(*[req.arguments for req in batch_requests])

            if batch_idx < processed_count:
                pbar.update(len(contexts))
                continue
            
            responses = self._generate_batch(contexts)
            if not self.escape_until:
                for i, r in enumerate(responses):
                    for s in gen_args[0]['until']:
                        r = r.split(s)[0]
                    responses[i] = r

            # if self.rank == 0:
            #     print(f"Context:\n{contexts[0]}\nResponse:\n{responses[0]}\n")

            res.extend(responses)
            pbar.update(len(contexts))

            if self.save_dir is not None:
                # Incrementally save newly generated answers
                for i, r in enumerate(responses):
                    with open(save_path, 'a', encoding='utf-8') as f:
                        f.write(json.dumps(r, ensure_ascii=False) + '\n')

        end_time = time.time()
        print(f"Time taken: {end_time - start_time} seconds")
        print(f"Generated token num: {self.generated_token_num}")
        print(f"Generated token num per second: {self.generated_token_num / (end_time - start_time)}")
        print(f"Total NFE: {self.total_nfe}")
        print(f"Tokens per forward (TPF): {self.generated_token_num / self.total_nfe if self.total_nfe > 0 else 0}")

        return res

    def _forward_process(self, batch):
        b, l = batch.shape
        # sample from U[0, 1] following https://arxiv.org/pdf/2107.00630 I.1
        u0 = torch.rand(1, device=batch.device, dtype=torch.float32)
        indices = torch.arange(b, device=batch.device).float()
        t = (u0 + indices / b) % 1

        p_mask = (1 - self.sampling_eps) * t + self.sampling_eps

        p_mask = p_mask[:, None].repeat(1, l)

        mask_indices = torch.rand((b, l), device=batch.device) < p_mask
        # always unmask bos and eos
        mask_indices[:, 0] = False
        mask_indices[:, -1] = False

        noisy_batch = torch.where(mask_indices, self.tokenizer.mask_token_id, batch)
        return noisy_batch, p_mask

    @torch.no_grad()
    def get_logits(self, batch, prompt_index):
        '''
        prompt_index : 1D bool tensor, length=batch.shape[1]
        '''
        if self.classifier_free_guidance > 1.:
            assert len(prompt_index) == batch.shape[1]
            prompt_index = prompt_index.unsqueeze(0).repeat(batch.shape[0], 1)
            un_batch = batch.clone()
            un_batch[prompt_index] = self.tokenizer.mask_token_id
            batch = torch.cat([batch, un_batch])

        input = batch

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits = self.model(input).logits
            # since bos always unmask, the first logits will not be used
            logits = torch.cat([logits[:,:1], logits[:, :-1]], dim=1)

        if self.classifier_free_guidance > 1.:
            logits, un_logits = torch.chunk(logits, 2, dim=0)
            logits = un_logits + self.cfg * (logits - un_logits)
        return logits[:, :batch.shape[1]]

    @torch.no_grad()
    def _eval_target_nll_mc(self, prefix, target):
        if prefix is None:
            seq = target[None, :]
        else:
            seq = torch.concatenate([prefix, target])[None, :]
        seq = seq.repeat((self.batch_size, 1)).to(self.device)
        
        if self.log_type == 'ftb':
            prompt_index = torch.arange(seq.shape[1], device=self.device) < len(prefix)
        else:
            prompt_index = torch.arange(seq.shape[1], device=self.device) >= len(prefix)

        loss_acc = []
        for _ in range(max(self.mc_num // self.batch_size, 1)):
            perturbed_seq = seq.clone()
            # eval_logger.info("before noising")
            perturbed_seq_, p_mask = self._forward_process(seq)
            # eval_logger.info("end noising")
            if self.log_type == 'ftb':
                perturbed_seq[:, -len(target):] = perturbed_seq_[:, -len(target):]
            elif self.log_type == 'btf':
                perturbed_seq[:, :len(prefix)] = perturbed_seq_[:, :len(prefix)]
            elif self.log_type == 'union':
                perturbed_seq = perturbed_seq_
            else:
                raise NotImplementedError(self.log_type)

            mask_indices = perturbed_seq == self.tokenizer.mask_token_id
            logits = self.get_logits(perturbed_seq, prompt_index)
            loss = F.cross_entropy(logits[mask_indices], seq[mask_indices], reduction='none') / p_mask[mask_indices]
            loss = loss.sum() / self.batch_size
            loss_acc.append(loss.item())

        return sum(loss_acc) / len(loss_acc)

    @torch.no_grad()
    def _eval_target_nll_ar(self, prefix, target):
        prefix, target = prefix.unsqueeze(0), target.unsqueeze(0) # 1*l1, 1*l2
        assert self.log_type in ['ftb', 'btf']
        assert self.nll_type in ['ar_ftb', 'ar_btf']

        if self.log_type == 'ftb':
            prompt_index = torch.arange(prefix.shape[1] + target.shape[1], device=self.device) < prefix.shape[1]
        else:
            prompt_index = torch.arange(prefix.shape[1] + target.shape[1], device=self.device) >= prefix.shape[1]

        if self.log_type == 'ftb':
            perturbed_ = target.repeat(target.shape[1], 1).clone().contiguous() # l2*l2
        else:
            perturbed_ = prefix.repeat(prefix.shape[1], 1).clone().contiguous() # l1*l1

        mask_index = torch.ones((perturbed_.shape[1], perturbed_.shape[1]), dtype=torch.bool)
        if self.nll_type == 'ar_ftb':
            mask_index = torch.triu(mask_index)
        else:
            mask_index = torch.tril(mask_index)
        perturbed_[mask_index] = self.tokenizer.mask_token_id
        if self.log_type == 'ftb':
            perturbed_seq = torch.cat([prefix.repeat(perturbed_.shape[0], 1), perturbed_], dim=-1)
        else:
            perturbed_seq = torch.cat([perturbed_, target.repeat(perturbed_.shape[0], 1)], dim=-1)

        logits_ = []
        num = len(perturbed_seq) // self.batch_size if len(perturbed_seq) % self.batch_size == 0 else len(perturbed_seq) // self.batch_size + 1
        for i in range(num):
            end = (i + 1) * self.batch_size if (i + 1) * self.batch_size < len(perturbed_seq) else len(perturbed_seq)
            perturbed_seq_ = perturbed_seq[i * self.batch_size: end]
            perturbed_seq_ = perturbed_seq_.to(self.device)
            if len(perturbed_seq_.shape) == 1:
                perturbed_seq_ = perturbed_seq_.unsqueeze(0)
            logits = self.get_logits(perturbed_seq_, prompt_index)
            logits_.append(logits.cpu())
        logits = torch.cat(logits_, dim=0)

        temp_index = torch.ones((perturbed_.shape[1], perturbed_.shape[1]), dtype=torch.bool)
        if self.nll_type == 'ar_ftb':
            temp_index = torch.triu(temp_index, diagonal=1)
        else:
            temp_index = torch.tril(temp_index, diagonal=-1)
        mask_index[temp_index] = False
        if self.log_type == 'ftb':
            logits_index = torch.cat([torch.zeros((perturbed_.shape[1], prefix.shape[1]), dtype=torch.bool), mask_index], dim=-1)
        else:
            logits_index = torch.cat([mask_index, torch.zeros((perturbed_.shape[1], target.shape[1]), dtype=torch.bool)], dim=-1)

        if self.log_type == 'ftb':
            loss = F.cross_entropy(logits[logits_index], target[0], reduction='sum').cpu().item()
        else:
            loss = F.cross_entropy(logits[logits_index], prefix[0], reduction='sum').cpu().item()
        return loss

    def _encode_pair(self, context, continuation):
        if self.add_bos_token:
            context = self.tokenizer.bos_token + context
            
        n_spaces = len(context) - len(context.rstrip())
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]

        whole_enc = self.tokenizer.encode(context + continuation) + [self.tokenizer.eos_token_id]
        context_enc = self.tokenizer.encode(context)

        context_enc_len = len(context_enc)
        continuation_enc = whole_enc[context_enc_len:]

        # by default truncate on the left
        cutoff_length = max(len(whole_enc) - self.max_length, 0)
        if cutoff_length > 0:
            eval_logger.warning(f"Text length {len(whole_enc)} is larger than {self.max_length}, cutoff on the left side")
            context_remain = context_enc_len-cutoff_length
            if context_remain > 0:
                context_enc = context_enc[-context_remain:]
            else:
                eval_logger.warning(f"All context (prompt) is truncated.")
                context_enc = ""
                continuation_enc = whole_enc[-self.max_length:]
        return context_enc, continuation_enc

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        def _tokenize(e):
            prefix, target = self._encode_pair(e["prefix"], e["target"])
            return {
                "prefix_text": e["prefix"],
                "target_text": e["target"],
                "prefix": prefix,
                "target": target,
            }

        ds = []
        ds = [{"prefix": req.args[0], "target": req.args[1]} for req in requests]
        ds = Dataset.from_list(ds)
        print(ds[0])
        ds = ds.map(_tokenize)
        ds = ds.with_format("torch")

        out = []
        with torch.no_grad():
            for elem in tqdm(ds, desc="Computing likelihood..."):
                prefix = elem["prefix"]
                target = elem["target"]
                # likelihood calculations are modified from https://github.com/ML-GSAI/SMDM/blob/main/evaluate_diff.py
                if self.nll_type == 'mc':
                    ll = -self._eval_target_nll_mc(prefix, target)
                    if self.log_type == 'union':
                        ll = ll / (len(target) + len(prefix))
                elif self.nll_type == 'ar_ftb' or self.nll_type == 'ar_btf':
                    ll = -self._eval_target_nll_ar(prefix, target)
                else:
                    raise NotImplementedError(self.nll_type)

                # TODO: greedy decoding
                is_target_greedy_dec = False

                out.append((ll, 1.0 if is_target_greedy_dec else 0.0))
        return out

    def loglikelihood_rolling(self, requests: List[Instance]) -> List[float]:
        raise NotImplementedError


if __name__ == "__main__":
    cli_evaluate()```

# generate_tidal.py
```python
"""
TIDAL Decoding for Masked Diffusion Language Models (LLaDA).

Aligned with Dream's tidal methods from generation_utils_block.py.
Active methods:
- uzp_v2: decoded_ratio-based dynamic threshold (1 param: aggressiveness=0.04)
- confidence_scaled: Self-Calibrating Median Threshold (0 params) — conf_v2
- stability_aware: Multi-Stage Transfer with stability filter (0 params) — multi-stage
- first_block_quota: quota-based transfer for first block

Deprecated methods removed (2026-04-30):
  position_threshold, continuous, uzp, uzp_v3, confidence_scaled_v3,
  margin_calibrated, manual, use_decoded_ratio_trigger
"""

import torch
import torch.nn.functional as F
import math


def add_gumbel_noise(logits, temperature):
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (-torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_transfer_index(
    logits: torch.Tensor,
    temperature: float,
    remasking: str,
    mask_index: torch.Tensor,
    x: torch.Tensor,
    num_transfer_tokens,
    threshold: float = None,
    per_position_thresholds=None,  # (B, L) tensor of per-position thresholds
):
    """Max-confidence token transfer with optional per-position thresholds."""
    logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
    x0 = torch.argmax(logits_with_noise, dim=-1)

    if remasking == 'low_confidence':
        p = F.softmax(logits.to(torch.float64), dim=-1)
        x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
    elif remasking == 'random':
        x0_p = torch.rand(x0.shape, device=x0.device, dtype=torch.float64)
    else:
        raise NotImplementedError(remasking)

    x0 = torch.where(mask_index, x0, x)
    neg_inf = torch.tensor(torch.finfo(x0_p.dtype).min, device=x0_p.device, dtype=x0_p.dtype)
    confidence = torch.where(mask_index, x0_p, neg_inf)

    if per_position_thresholds is not None:
        per_pos = per_position_thresholds.to(dtype=confidence.dtype, device=confidence.device)
        transfer_index = mask_index & (confidence >= per_pos)
        max_idx = torch.argmax(confidence, dim=1, keepdim=True)
        force_mask = torch.zeros_like(transfer_index).scatter_(1, max_idx, True)
        transfer_index = (transfer_index | force_mask) & mask_index
        return x0, transfer_index

    if threshold is not None:
        transfer_index = mask_index & (confidence >= threshold)
        max_idx = torch.argmax(confidence, dim=1, keepdim=True)
        force_mask = torch.zeros_like(transfer_index).scatter_(1, max_idx, True)
        transfer_index = (transfer_index | force_mask) & mask_index
        return x0, transfer_index

    if num_transfer_tokens is None:
        raise ValueError("num_transfer_tokens must be provided when threshold is None")
    if num_transfer_tokens.dim() == 2 and num_transfer_tokens.size(1) == 1:
        num_transfer_tokens = num_transfer_tokens.squeeze(1)
    num_transfer_tokens = num_transfer_tokens.to(dtype=torch.long, device=confidence.device)
    num_transfer_tokens = torch.clamp(num_transfer_tokens, min=0)

    _, idx = torch.sort(confidence, dim=1, descending=True)
    B, L = confidence.shape
    cols = torch.arange(L, device=confidence.device).unsqueeze(0).expand(B, L)
    k_exp = num_transfer_tokens.unsqueeze(1).expand(B, L)
    select_sorted = cols < k_exp
    transfer_int = torch.zeros(B, L, device=confidence.device, dtype=torch.int8)
    transfer_int = transfer_int.scatter_(1, idx, select_sorted.to(torch.int8))
    transfer_index = transfer_int.bool() & mask_index

    return x0, transfer_index


def get_num_transfer_tokens(block_mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    """
    Compute number of tokens to transfer per step.
    block_mask_index: (B, L) bool
    returns: (B, steps) int
    """
    device = block_mask_index.device
    dtype = torch.long

    total = block_mask_index.sum(dim=1)  # (B,)
    base = torch.div(total, steps, rounding_mode='floor')  # (B,)
    rem = total - base * steps  # (B,)

    num_transfer_tokens = base.unsqueeze(1).expand(-1, steps).to(dtype)  # (B, steps)

    cols = torch.arange(steps, device=device).unsqueeze(0)  # (1, steps)
    add_mask = cols < rem.unsqueeze(1)  # (B, steps)
    num_transfer_tokens = num_transfer_tokens + add_mask.to(dtype)

    return num_transfer_tokens


@torch.no_grad()
def generate_tidal(
    model,
    prompt,
    steps=256,
    gen_length=256,
    block_length=32,
    temperature=0.,
    remasking='low_confidence',
    mask_id=126336,
    threshold=0.9,
    L_opt=None,
    tokenizer=None,
    debug_tidal=False,
    first_block_quota=True,
    all_block_quota=False,
    # Method selection: 'uzp_v2' | 'confidence_scaled' | 'stability_aware'
    tidal_method='stability_aware',
    # Legacy args (ignored, kept for API compatibility)
    factor=None,
    force_single_chunk=False,
    n_verify=0,
    verify_threshold=0.97,
    confidence_predictor=None,
    tau_chunk=0.8,
):
    """
    TIDAL Decoding for LLaDA.

    Methods:
      - 'uzp_v2': decoded_ratio-based threshold, 1 param (aggressiveness=0.04)
      - 'confidence_scaled': Self-Calibrating Median Threshold + remasking, 0 param (conf_v2)
      - 'stability_aware': Multi-Stage Transfer with stability filter, 0 param (multi-stage)
                """

    B = prompt.shape[0]
    Lp = int(prompt.shape[1])
    total_len = Lp + gen_length
    W = int(L_opt) if L_opt is not None else block_length

    device = model.device
    x = torch.full((B, total_len), mask_id, dtype=torch.long, device=device)
    x[:, :Lp] = prompt
    nfe = 0

    base_block = W
    prev_block_size = 0
    prev_steps = 0
    prev_entropy = None

    base_threshold = threshold
    min_threshold = 0.80
    max_threshold = 0.98

    num_blocks_total = gen_length // base_block
    steps_per_block = steps // num_blocks_total if num_blocks_total > 0 else steps

    s = Lp

    while s < total_len:
        current_block_size = base_block
        e = min(s + current_block_size, total_len)
        block_sz = e - s

        # Warm pass on full prefix
        out_full = model(x, use_cache=True)
        past_key_values = out_full.past_key_values
        nfe += 1

        # Get probs for current block
        probs = torch.softmax(out_full.logits[:, s:e].to(torch.float64), dim=-1)
        mean_entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean().item()

        # Stability-aware: track prediction consistency from warm pass
        if tidal_method == 'stability_aware':
            prev_predictions = torch.argmax(out_full.logits[:, s:e], dim=-1)  # (B, block_sz)
            stable_count = torch.zeros(B, block_sz, dtype=torch.long, device=device)

        # ============================
        # METHOD SETUP
        # ============================
        if tidal_method == 'uzp_v2':
            adaptive_threshold = base_threshold  # fallback scalar
            current_quota_scale = 1.0

        elif tidal_method == 'confidence_scaled':
            gamma = 0.0  # kept for backward compatibility
            adaptive_threshold = base_threshold  # fallback, dynamically updated per step
            current_quota_scale = 1.0

        elif tidal_method == 'stability_aware':
            adaptive_threshold = base_threshold
            current_quota_scale = 1.0

        else:
            raise ValueError(f"Unknown tidal_method: {tidal_method}. "
                             f"Supported: uzp_v2, confidence_scaled, stability_aware")

        # ============================
        # INITIAL TRANSFER (Warm pass — always threshold-based, matching Baseline)
        # ============================
        global_mask = (x == mask_id)
        global_mask[:, e:] = False
        is_first_block = (s == Lp)

        x0, ti0 = get_transfer_index(
            out_full.logits, temperature, remasking, global_mask, x,
            None, base_threshold
        )

        x = torch.where(ti0, x0, x)

        # ============================
        # REFINEMENT LOOP
        # ============================
        replace_position = torch.zeros_like(x, dtype=torch.bool)
        replace_position[:, s:e] = True

        step = 0
        remasked_positions = torch.zeros(B, block_sz, dtype=torch.bool, device=device)

        max_steps = steps_per_block

        while True:
            mask_blk = (x[:, s:e] == mask_id)
            if mask_blk.sum() == 0:
                break

            logits_blk = model(
                x[:, s:e],
                past_key_values=past_key_values,
                use_cache=True,
                replace_position=replace_position,
            ).logits
            nfe += 1

            # Stability tracking: update prediction consistency
            if tidal_method == 'stability_aware':
                current_preds = torch.argmax(logits_blk, dim=-1)  # (B, block_sz)
                same_pred = (current_preds == prev_predictions) & mask_blk
                stable_count[same_pred] += 1
                stable_count[~same_pred & mask_blk] = 0
                prev_predictions = torch.where(mask_blk, current_preds, prev_predictions)

            # ============================
            # REFINEMENT TRANSFER
            # ============================

            if tidal_method == 'uzp_v2':
                # Decoded-Ratio Dynamic Threshold (0 extra hyper-params)
                # Aggressiveness α = (1-base_threshold): natural gap between threshold and 1.0
                # τ ∈ [2*base_threshold-1, base_threshold] — entirely derived from base_threshold
                block_masked_count = mask_blk.sum(dim=1).float().mean().item()
                block_total = max(mask_blk.size(1), 1)
                decoded_ratio = 1.0 - block_masked_count / block_total

                alpha = 1.0 - base_threshold
                dynamic_threshold = base_threshold - alpha * (1.0 - decoded_ratio)
                dynamic_threshold = max(base_threshold - alpha, min(base_threshold, dynamic_threshold))
                if is_first_block:
                    dynamic_threshold = base_threshold

                x0_blk, ti_blk = get_transfer_index(
                    logits_blk, temperature, remasking, mask_blk,
                    x[:, s:e], None, dynamic_threshold
                )
                if debug_tidal:
                    transferred = ti_blk.sum().item()
                    print(f"[DEBUG uzp_v2 block{s//base_block}] decoded={decoded_ratio:.2f} τ={dynamic_threshold:.3f} transfer={transferred}/{mask_blk.sum().item()}")

            elif tidal_method == 'confidence_scaled':
                # Entropy-Weighted Threshold (0 extra hyper-params)
                # τ = base_threshold - gap * sat  where gap = (1-base_threshold)
                # sat = 1-exp(-entropy): natural exponential saturation, no coefficient
                # All values derived from base_threshold + data (entropy)
                current_probs = F.softmax(logits_blk.to(torch.float64), dim=-1)
                current_confidences = current_probs.max(dim=-1).values

                entropy_blk = -(current_probs * current_probs.log()).sum(dim=-1)
                masked_entropy = entropy_blk[mask_blk]

                if masked_entropy.numel() > 0:
                    mean_entropy = masked_entropy.mean().item()
                    sat = 1.0 - math.exp(-mean_entropy)
                    # Scale gap by confidence CV: high CV→model discriminates→larger gap
                    masked_for_gap = current_confidences[mask_blk]
                    conf_std = masked_for_gap.std().item() if masked_for_gap.numel() > 1 else 0.0
                    conf_mean = masked_for_gap.mean().item()
                    cv = conf_std / (conf_mean + 1e-8)
                    gap = (1.0 - base_threshold) * math.tanh(cv)
                    dynamic_threshold = base_threshold - gap * sat
                    dynamic_threshold = max(base_threshold - gap, min(base_threshold, dynamic_threshold))
                else:
                    dynamic_threshold = base_threshold
                    sat = 0.0

                if is_first_block:
                    dynamic_threshold = base_threshold

                x0_blk, ti_blk = get_transfer_index(
                    logits_blk, temperature, remasking, mask_blk,
                    x[:, s:e], None, dynamic_threshold
                )
                if debug_tidal:
                    transferred = ti_blk.sum().item()
                    print(f"[DEBUG conf_v2 block{s//base_block}] entropy={mean_entropy:.3f} sat={sat:.3f} τ={dynamic_threshold:.3f} transfer={transferred}/{mask_blk.sum().item()}")

            elif tidal_method == 'stability_aware':
                # Entropy-Aware Stability Filter (0 extra hyper-params)
                # Dynamic threshold from entropy (same as conf_v2)
                # Stability: stable predictions → dynamic τ; unstable → base_threshold
                block_masked_count = mask_blk.sum(dim=1).float().mean().item()
                block_total = max(mask_blk.size(1), 1)
                decoded_ratio = 1.0 - block_masked_count / block_total

                current_probs = F.softmax(logits_blk.to(torch.float64), dim=-1)
                current_confidences = current_probs.max(dim=-1).values

                entropy_blk = -(current_probs * current_probs.log()).sum(dim=-1)
                masked_entropy = entropy_blk[mask_blk]
                if masked_entropy.numel() > 0:
                    mean_entropy = masked_entropy.mean().item()
                    sat = 1.0 - math.exp(-mean_entropy)
                    # Scale gap by confidence CV: high CV→model discriminates→larger gap
                    masked_for_gap = current_confidences[mask_blk]
                    conf_std = masked_for_gap.std().item() if masked_for_gap.numel() > 1 else 0.0
                    conf_mean = masked_for_gap.mean().item()
                    cv = conf_std / (conf_mean + 1e-8)
                    gap = (1.0 - base_threshold) * math.tanh(cv)
                    dynamic_threshold = base_threshold - gap * sat
                    dynamic_threshold = max(base_threshold - gap, min(base_threshold, dynamic_threshold))
                else:
                    dynamic_threshold = base_threshold

                if is_first_block:
                    dynamic_threshold = base_threshold

                if step > 0:
                    per_pos = torch.full_like(current_confidences, dynamic_threshold)
                    unstable = mask_blk & (stable_count == 0)
                    per_pos[unstable] = base_threshold
                    x0_blk, ti_blk = get_transfer_index(
                        logits_blk, temperature, remasking, mask_blk,
                        x[:, s:e], None, None, per_pos
                    )
                else:
                    x0_blk, ti_blk = get_transfer_index(
                        logits_blk, temperature, remasking, mask_blk,
                        x[:, s:e], None, dynamic_threshold
                    )
                if debug_tidal:
                    transferred = ti_blk.sum().item()
                    unstable_count = (stable_count == 0).sum().item() if stable_count is not None else 0
                    print(f"[DEBUG multi-stage block{s//base_block}] entropy={mean_entropy:.3f} τ={dynamic_threshold:.3f} unstable={unstable_count} transfer={transferred}/{mask_blk.sum().item()}")

            else:
                x0_blk, ti_blk = get_transfer_index(
                    logits_blk, temperature, remasking, mask_blk,
                    x[:, s:e], None, adaptive_threshold
                )

            blk_new = torch.where(ti_blk, x0_blk, x[:, s:e])
            x = torch.cat([x[:, :s], blk_new, x[:, e:]], dim=1)
            step += 1

            if step >= max_steps:
                # Safety: force unlock best token
                p_blk = F.softmax(logits_blk.to(torch.float64), dim=-1)
                conf_blk = p_blk.max(dim=-1).values
                best_idx = conf_blk.argmax(dim=1)
                for b in range(B):
                    if mask_blk[b, best_idx[b]].item():
                        x[b, s + best_idx[b].item()] = x0_blk[b, best_idx[b].item()]
                break

        prev_steps = step
        s = e

    # Final debug summary
    return x, nfe
```

# eval_tidal.py
```python
import os
import time
import random
import numpy as np
import torch
import accelerate
from pathlib import Path
from datasets import Dataset
from lm_eval.__main__ import cli_evaluate
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel, AutoConfig

from model.modeling_llada import LLaDAModelLM
from generate import generate, generate_with_prefix_cache, generate_with_dual_cache
from generate_tidal import generate_tidal

def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

@register_model("llada_dist")
class LLaDAEvalHarness(LM):
    def __init__(
        self,
        model_path='',
        mask_id=126336,
        max_length=4096,
        batch_size=32,
        mc_num=128,
        is_check_greedy=False, # Optimized default
        steps=128,
        gen_length=128,
        block_length=128,
        remasking='low_confidence',
        device="cuda",
        use_cache=False,
        dual_cache=False,
        tidal=False,        # TIDAL ARG
        tau_chunk=0.8,      # TIDAL ARG
        threshold=0.9,
        factor=None,
        save_dir=None,
        show_speed=False,
        confidence_predictor_path=None,  # TIDAL ARG
        # Tidal method selection (aligned with Dream's generation_utils_block.py):
        # 'position_threshold': ISR-based per-position (best, Dream's tidal_position_threshold)
        # 'continuous': EMA-based threshold with tanh (Dream's tidal_continuous)
        # 'manual': discrete if-else (Dream's tidal_manual)
        tidal_method='position_threshold',
        **kwargs,
    ):
        super().__init__()

        accelerator = accelerate.Accelerator()
        if accelerator.num_processes > 1:
            self.accelerator = accelerator
        else:
            self.accelerator = None

        model_kwargs = {}
        if self.accelerator is not None:
            model_kwargs.update({'device_map': {'': f'{self.accelerator.device}'}})

        config = AutoConfig.from_pretrained(model_path)
        config.flash_attention = True
        self.model = LLaDAModelLM.from_pretrained(model_path, trust_remote_code=True, torch_dtype=torch.bfloat16, config=config, **model_kwargs)
        self.model.eval()

        # Load confidence predictor if provided
        self.confidence_predictor = None
        if confidence_predictor_path is not None:
            try:
                from confidence_predictor import ConfidencePredictor
                ckpt = torch.load(confidence_predictor_path, map_location='cpu')
                hidden_dim = ckpt.get('hidden_dim', 512)
                n_layers = ckpt.get('n_layers', 2)
                self.confidence_predictor = ConfidencePredictor(
                    d_model=4096, hidden_dim=hidden_dim, n_layers=n_layers
                )
                self.confidence_predictor.load_state_dict(ckpt['predictor_state_dict'])
                self.confidence_predictor = self.confidence_predictor.to(device)
                self.confidence_predictor.eval()
                print(f"[TIDAL] Loaded confidence predictor from {confidence_predictor_path}")
            except Exception as e:
                print(f"[TIDAL] Failed to load confidence predictor: {e}")
                self.confidence_predictor = None

        self.device = torch.device(device)
        self.device_id = f'{self.accelerator.device}' if self.accelerator else device
        
        if self.accelerator is not None:
            self.model = self.accelerator.prepare(self.model)
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes
        else: 
            self.model = self.model.to(self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.mask_id = mask_id

        self.mc_num = mc_num
        self.batch_size = int(batch_size)
        self.max_length = max_length
        self.is_check_greedy = is_check_greedy

        # General Decode Knobs
        self.steps = int(steps)
        self.gen_length = int(gen_length)
        self.block_length = int(block_length)
        self.remasking = remasking
        self.use_cache = str(use_cache).lower() == 'true'
        self.dual_cache = str(dual_cache).lower() == 'true'
        
        # Tidal Specific Knobs
        self.is_instruct = "Instruct" in model_path
        self.tidal = str(tidal).lower() == 'true'
        self.tau_chunk = float(tau_chunk)
        self.threshold = float(threshold) if threshold else None
        self.factor = float(factor) if factor else None
        self.force_single_chunk = str(kwargs.get("force_single_chunk", False)).lower() == 'true'
        self.debug_tidal = str(kwargs.get("debug_tidal", False)).lower() == 'true'
        self.n_verify = int(kwargs.get("n_verify", 0))
        self.verify_threshold = float(kwargs.get("verify_threshold", 0.97))
        # Tidal method (aligned with Dream's generation_utils_block.py methods)
        self.tidal_method = str(tidal_method)  # 'position_threshold', 'continuous', 'manual'
        # Quota-based initial transfer options
        self.first_block_quota = str(kwargs.get("first_block_quota", True)).lower() != 'false'
        self.all_block_quota = str(kwargs.get("all_block_quota", False)).lower() == 'true'

        self.save_dir = save_dir
        self.show_speed = str(show_speed).lower() == 'true'

    @property
    def rank(self):
        return getattr(self, '_rank', 0)
    
    @property
    def world_size(self):
        return getattr(self, '_world_size', 1)
        
    def generate_until(self, requests):
        output = []
        num_tokens = 0
        
        batched_requests = [[]]
        for i, req in enumerate(tqdm(requests, desc="Batching...")):
            batched_requests[-1].append(req)
            if len(batched_requests[-1]) == self.batch_size:
                batched_requests.append([])
        
        if len(batched_requests[-1]) == 0:
            batched_requests.pop()

        num_nfe = 0
        start_time = time.time()

        for batch in tqdm(batched_requests, desc="Generating..."):
            batched_input_ids = []
            max_len = 0
            for req in batch:
                question = req.args[0]
                if self.is_instruct:
                    m = [{"role": "user", "content": question}]
                    user_input = self.tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
                    input_ids = self.tokenizer(user_input)['input_ids']
                else:
                    user_input = question
                    input_ids = self.tokenizer(user_input)['input_ids']
                batched_input_ids.append(input_ids)
                max_len = max(max_len, len(input_ids))
            
            # Pad sequences
            padded_batch = []
            for input_ids in batched_input_ids:
                pad_size = max_len - len(input_ids)
                padded_batch.append([self.tokenizer.pad_token_id] * pad_size + input_ids)
                
            input_tensor = torch.tensor(padded_batch, dtype=torch.long, device=self.device)
            
            # ----------------------------------------------------
            # GENERATION ROUTING
            # ----------------------------------------------------
            if self.tidal:
                out, nfe = generate_tidal(
                    model=self.model,
                    prompt=input_tensor,
                    steps=self.steps,
                    gen_length=self.gen_length,
                    block_length=self.block_length,
                    L_opt=self.block_length,
                    temperature=0.,
                    remasking=self.remasking,
                    mask_id=self.mask_id,
                    threshold=self.threshold,
                    factor=self.factor,
                    tau_chunk=self.tau_chunk,
                    tokenizer=self.tokenizer if self.debug_tidal else None,
                    force_single_chunk=self.force_single_chunk,
                    debug_tidal=self.debug_tidal,
                    n_verify=self.n_verify,
                    verify_threshold=self.verify_threshold,
                    confidence_predictor=self.confidence_predictor,
                    tidal_method=self.tidal_method,
                    first_block_quota=self.first_block_quota,
                    all_block_quota=self.all_block_quota,
                )
            elif self.dual_cache:
                out, nfe = generate_with_dual_cache(
                    model=self.model, prompt=input_tensor, steps=self.steps, 
                    gen_length=self.gen_length, block_length=self.block_length, 
                    mask_id=self.mask_id, threshold=self.threshold
                )
            elif self.use_cache:
                out, nfe = generate_with_prefix_cache(
                    model=self.model, prompt=input_tensor, steps=self.steps, 
                    gen_length=self.gen_length, block_length=self.block_length, 
                    mask_id=self.mask_id, threshold=self.threshold
                )
            else:
                out, nfe = generate(
                    model=self.model, prompt=input_tensor, steps=self.steps, 
                    gen_length=self.gen_length, block_length=self.block_length, 
                    mask_id=self.mask_id, threshold=self.threshold
                )
                
            # Decode output (现在的 out 已经是纯净的 Tensor 了，绝不会再报 TypeError！)
            generated = self.tokenizer.batch_decode(out[:, input_tensor.shape[1]:], skip_special_tokens=True)
            output.extend(generated)
            num_tokens += self.gen_length * len(batch)
            num_nfe += nfe
            
        end_time = time.time()
        
        if self.show_speed:
            speed = num_tokens / (end_time - start_time)
            print(f"Total time: {end_time - start_time:.2f} s")
            print(f"Tokens/sec: {speed:.2f}")
            print(f"Total NFE: {num_nfe}")
            if num_nfe > 0:
                print(f"Tokens/Forward: {num_tokens / num_nfe:.2f}")

        return output

    # LM Eval API requirements
    def loglikelihood(self, requests): return []
    def loglikelihood_rolling(self, requests): raise NotImplementedError


if __name__ == "__main__":
    cli_evaluate()
```

