from dataclasses import dataclass
import re
import json
from typing import Any, Dict, List, Optional, OrderedDict, Tuple, Union
import numpy as np
from safetensors import safe_open
import torch
from torch import nn
from transformers import AutoConfig, AutoTokenizer, AutoModel
from transformers.cache_utils import Cache
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.llama.modeling_llama import LlamaMLP
from transformers.tokenization_utils import PreTrainedTokenizer
from transformers.generation import GenerationMixin
from transformers.tokenization_utils_base import AddedToken
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import ModelOutput, logging
from transformers.cache_utils import StaticCache
from decimal import Decimal
logger = logging.get_logger(__name__)
import torch.nn.functional as FUNC
import random
import inspect
random.seed(42)

class NumValueTokenizer(PreTrainedTokenizer):
    #model_input_names = ["input_ids", "values", "attention_mask"]

    def __init__(self, tokenizer: PreTrainedTokenizer, num_token="<num>", model_config_dict=None, **kwargs):
        self.init_kwargs = kwargs
        self.tokenizer = tokenizer
        self.num_token = AddedToken(num_token, normalized=False, special=True)
        self.tokenizer.add_tokens([self.num_token])
        self.num_token_id = len(self.tokenizer.vocab) - 1
        self.number_pattern = re.compile(r"-?[0-9]{1,9}(?:[.][0-9]+)?")
        self.values_pattern = re.compile(f"{self.num_token}-?[0-9]{{1,9}}(?:[.][0-9]+)?")
        self.model_max_length = self.tokenizer.model_max_length
        if "kept_features" in model_config_dict:
            self.kept_features = model_config_dict["kept_features"]

    def _float_to_bit_list(self, number, max_frac_bits=32):
        integer_part = abs(int(number))
        abs_int = abs(integer_part)
        integer_bits = [0] if abs_int == 0 else list(map(int, bin(abs_int)[2:]))
        integer_bits.reverse()

        fractional_part = abs(number) - integer_part

        fractional_bits = []
        for _ in range(max_frac_bits):
            if fractional_part == 0:
                break
            fractional_part *= 2
            bit = int(fractional_part)
            fractional_bits.append(1 if bit >= 1 else 0)
            fractional_part -= bit

        integer_bits = [-1 if b == 0 else b for b in integer_bits]
        fractional_bits = [-1 if b == 0 else b for b in fractional_bits]

        return integer_bits, fractional_bits
    
    def _float_to_decimal_list(self, number):
        integer_part = abs(int(number))
        abs_int = abs(integer_part)
        integer_digits = [0] if abs_int == 0 else list(map(int, str(abs_int)))
        integer_digits.reverse()
        
        fractional_part = abs(number) - integer_part
        fractional_digits = [int(d) for d in np.format_float_positional(fractional_part).split(".")[1]] if "." in str(number) else []

        return integer_digits, fractional_digits

    def _get_number_features(self, num):
        computed_features = {}
        computed_features['value'] = num

        i, f = self._float_to_decimal_list(abs(num))

        computed_features['integer_bits'] = i
        computed_features['fractional_bits'] = f

        if abs(num) < 10:
            computed_features['num_digits'] = 1
        else:
            computed_features['num_digits'] = int(np.log10(abs(num))) + 1
        computed_features['num_decimals'] = 0
        if "." in str(num):
            computed_features['num_decimals'] = len(str(num).split(".")[1])
        computed_features['sign'] = 1 if num >= 0 else -1

        # Convert all features to lists of floats
        for key in computed_features:
            if not isinstance(computed_features[key], list):
                computed_features[key] = [float(computed_features[key])]
            else:
                computed_features[key] = [float(f) for f in computed_features[key]]

        kept_computed_features = {
            key: computed_features[key]
            for key in self.kept_features
        }

        return kept_computed_features

    def __call__(self, text, return_tensors=None):
        text, _ = self.number_pattern.subn(f"{self.num_token}\g<0>", text)
        numbers = self.values_pattern.findall(text)
        numbers = [Decimal(number[len(str(self.num_token)):]) for number in numbers]

        tokenized = self.tokenizer(text, padding=True)
        # Initialize the space for kept features
        for kf in self.kept_features:
            tokenized[kf] = []
        k = 0
        for token in tokenized["input_ids"]:
            if token == self.num_token_id:
                # if we find <num>, we need to add its features
                values_features_dict = self._get_number_features(numbers[k])
                for kf in self.kept_features:
                    tokenized[kf].append(values_features_dict[kf])
                k += 1
            else:
                for kf in self.kept_features:
                    tokenized[kf].append([0.0])
        if return_tensors == "pt":
            transform = lambda x: torch.tensor([x])
        elif return_tensors == "np":
            transform = lambda x: np.array([x])
        else:
            transform = lambda x: x

        for kept_feature in self.kept_features:
            max_len = max(len(f) for f in tokenized[kept_feature])
            tokenized[kept_feature] = [f + [0.0] * (max_len - len(f)) for f in tokenized[kept_feature]]

        tokenized = {
            key: transform(values)
            for key, values in tokenized.items()
        }
        return tokenized

    def convert_tokens_to_ids(self, tokens):
        return self.tokenizer.convert_tokens_to_ids(tokens)
    
    def convert_ids_to_tokens(self, ids):
        return self.tokenizer.convert_ids_to_tokens(ids)

ACTIVATION_FUNCTION_DICT = {
    "tanh": nn.Tanh(),
    "norm2": lambda x: x / torch.maximum(torch.linalg.norm(x, dim=-1, keepdim=True), torch.tensor(1e-5, device=x.device)),
}

class GRUAggregator(nn.Module):
    def __init__(self, hidden_size: int, input_size: int = 1, num_layers: int = 1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,          # set >1 if each timestep has multiple features
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False
        )
        self.out_dim = hidden_size

    def forward(self, x: torch.Tensor):
        """
        x: (B, L, F)          if input_size==1
           or (B, L, F, D)    if input_size==D
        lengths: (B, L)      true (unpadded) lengths per sample
        """
        B = x.shape[0]
        L = x.shape[1]
        F = x.shape[2]
        x = x.reshape(B * L, F, 1)

        # x is of shape (B*L, F, 1). Caculate lengths of shape (B*L,) with the first index of element 0
        non_zero_mask = (x != 0).squeeze(-1)  # (B*L, F)
        flipped_mask = torch.flip(non_zero_mask, dims=[1]) # (B*L, F)
        lengths = flipped_mask.int().argmax(dim=1) # (B*L,)
        has_non_zero = non_zero_mask.any(dim=1) # (B*L,) If a row has no non-zeros, argmax will return 0, so we need to handle that
        lengths = (F - lengths - 1) * has_non_zero.int() # (B*L,)
        
        output, _ = self.gru(x)
        indexes_expanded = lengths.view(B * L, 1, 1).expand(-1, 1, self.out_dim)  # (B*L, 1, out_dim)
        last = torch.gather(output, dim=1, index=indexes_expanded)
        last = last.squeeze(1)
        zero_mask = (lengths == 0).unsqueeze(-1)
        last = torch.where(zero_mask, torch.zeros_like(last), last)

        last = last.reshape(B, L, self.out_dim)

        return last # (B, L, out_dim)
    
class NumValueEmbeddingRNN(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.integer_processor_rnn = GRUAggregator(
            hidden_size=config.num_hidden_size,
            input_size=1,
            num_layers=1,
        )
        self.fractional_processor_rnn = GRUAggregator(
            hidden_size=config.num_hidden_size,
            input_size=1,
            num_layers=1,
        )
        self.num_emb = nn.Linear(config.num_hidden_size * 2 + len(config.kept_features) - 2, config.hidden_size)
        self.final_layer_activation_fn = ACTIVATION_FUNCTION_DICT[config.norm_function]

    def forward(self, integer_bits: torch.FloatTensor, fractional_bits: torch.FloatTensor, sign: torch.FloatTensor, num_decimals: Optional[torch.FloatTensor] = None, num_digits: Optional[torch.FloatTensor] = None) -> torch.FloatTensor:
        integer_x = self.integer_processor_rnn(integer_bits)
        fractional_x = self.fractional_processor_rnn(fractional_bits)
        x = torch.cat([integer_x, fractional_x, sign, num_digits, num_decimals], dim=-1)
        x = self.num_emb(x)
        x = self.final_layer_activation_fn(x)

        return x # (B, L, D)
    
class NumValueEmbeddingMLP(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.num_emb = nn.Linear(18 + 22 + len(config.kept_features) - 2, config.hidden_size)
        self.down_num_emb = nn.Linear(config.hidden_size, config.hidden_size)
        self.final_layer_activation_fn = ACTIVATION_FUNCTION_DICT[config.norm_function]
        self.config = config  

    def forward(self, integer_bits: torch.FloatTensor, fractional_bits: torch.FloatTensor, sign: torch.FloatTensor, num_decimals: Optional[torch.FloatTensor] = None, num_digits: Optional[torch.FloatTensor] = None) -> torch.FloatTensor:
        # right-pad the integer_bits to 18 and fractional_bits to 22
        integer_bits = FUNC.pad(integer_bits, (0, 18 - integer_bits.shape[-1]), "constant", 0)
        fractional_bits = FUNC.pad(fractional_bits, (0, 22 - fractional_bits.shape[-1]), "constant", 0)
        x = torch.cat([integer_bits, fractional_bits, sign, num_digits, num_decimals], dim=-1)
        x = self.num_emb(x)
        x = self.final_layer_activation_fn(x)
        
        return x # (B, L, D)

class NumberHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_head = LlamaMLP(config=config)

        self.final_layer_activation_fn = ACTIVATION_FUNCTION_DICT[config.norm_function]
        self.config = config
        

    def forward(self, x: torch.FloatTensor) -> torch.FloatTensor:
        x = self.num_head(x)
        x = self.final_layer_activation_fn(x)

        return x

@dataclass
class CausalNumValueLMOutputWithPast(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    lm_loss_num_embedding: Optional[torch.FloatTensor] = None
    lm_loss_num_projection: Optional[torch.FloatTensor] = None
    reconstruction_loss: Optional[torch.FloatTensor] = None
    number_proj_norm: Optional[torch.FloatTensor] = None
    number_embeddings: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
    avg_norm_per_number: Optional[torch.FloatTensor] = None
    avg_norm_per_word: Optional[torch.FloatTensor] = None

class NumValueModelForCausalLM(PreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, model, num_token_id, device=None):
        super().__init__(model.config)
        self.num_value_config = model.config
        self.model = model
        self.my_device = device
        emb_matrix = torch.cat([self.model.wte.weight, nn.Embedding(1, self.num_value_config.hidden_size).weight.to(self.model.wte.weight.device)], dim=0)
        self.model.wte = nn.Embedding.from_pretrained(emb_matrix, freeze=False, padding_idx=self.num_value_config.pad_token_id)
        self.vocab_size = self.num_value_config.vocab_size + 1
        self.lm_head = nn.Linear(self.num_value_config.hidden_size, self.vocab_size, bias=False)

        if self.num_value_config.num_embedding_class == "NumValueEmbeddingRNN":
            self.num_emb = NumValueEmbeddingRNN(self.num_value_config)
        elif self.num_value_config.num_embedding_class == "NumValueEmbeddingMLP":
            self.num_emb = NumValueEmbeddingMLP(self.num_value_config)

        self.num_head = NumberHead(self.num_value_config)
        self.num_token_id = num_token_id
        self.reconstruction_coef = self.num_value_config.reconstruction_coef
        self.random_generator = torch.Generator().manual_seed(42)

        #self._supports_cache_class = self.model._supports_cache_class
        # Initialize weights and apply final processing
        self.post_init()

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        integer_bits: Optional[torch.Tensor] = None,
        fractional_bits: Optional[torch.Tensor] = None,
        sign: Optional[torch.Tensor] = None,
        num_digits: Optional[torch.Tensor] = None,
        num_decimals: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        num_logits_to_keep: int = 0,
        **loss_kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

            num_logits_to_keep (`int`, *optional*):
                Calculate logits for the last `num_logits_to_keep` tokens. If `0`, calculate logits for all
                `input_ids` (special case). Only last token logits are needed for generation, and calculating them only for that
                token can save memory, which becomes pretty significant for long sequences or large vocabulary size.

        Returns:

        Example:

        ```python
        >>> from transformers import AutoTokenizer, LlamaForCausalLM

        >>> model = LlamaForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
        >>> tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if inputs_embeds is None:
            inputs_embeds = torch.where(
                (input_ids==self.num_token_id).unsqueeze(-1), 
                self.num_emb(integer_bits=integer_bits, fractional_bits=fractional_bits, sign=sign, num_decimals=num_decimals, num_digits=num_digits),
                self.model.wte(input_ids)
            )
            
        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states[:, -num_logits_to_keep:, :])
        
        input_proj = self.num_head(hidden_states)
        loss = None
        reconstruction_loss = None
        lm_loss_num_embedding = None
        lm_loss_num_projection = None
        number_proj_norm = None
        avg_norm_per_number = None
        avg_norm_per_word = None
        if labels is not None:
            if self.num_value_config.reconstruction_loss_function == "euclidean":
                reconstruction_loss = ((input_proj[:, :-1, :] - inputs_embeds[:, 1:, :]) ** 2).sum(dim=-1)
            elif self.num_value_config.reconstruction_loss_function == "cosine":
                reconstruction_loss = 1 - nn.functional.cosine_similarity(input_proj[:, :-1, :], inputs_embeds[:, 1:, :], dim=-1)

            mask = (labels[:, 1:] == self.num_token_id)
            reconstruction_loss = mask * reconstruction_loss
            reconstruction_loss = reconstruction_loss.sum(dim=-1) / torch.maximum(mask.sum(dim=-1), torch.tensor(1, device=mask.device))
            reconstruction_loss = reconstruction_loss.mean()
            

            # calculate avg norm per number for random_input_embeds
            num_mask = (input_ids == self.num_token_id)
            avg_norm_per_number = ((num_mask.unsqueeze(-1) * inputs_embeds).norm(dim=-1).sum(dim=-1) / num_mask.sum(dim=-1).clamp(min=1)).mean()

            # calculate avg norm per word for the embedding matrix
            embedding_matrix = self.model.wte.weight  # (vocab_size, hidden_size)
            avg_norm_per_word = embedding_matrix.norm(dim=-1).mean()


            lm_loss_num_embedding = self.model.loss_function(logits=logits, labels=labels, vocab_size=self.vocab_size, **loss_kwargs)

            computed_inputs_embeds = torch.where(
                (labels==self.num_token_id).unsqueeze(-1), 
                torch.cat([input_proj[:, -1:], input_proj[:, :-1]], dim=1),
                inputs_embeds)
            computed_outputs = self.model(attention_mask=attention_mask, inputs_embeds=computed_inputs_embeds)
            hidden_states = computed_outputs[0]
            logits = self.lm_head(hidden_states[:, -num_logits_to_keep:, :])

            lm_loss_num_projection = self.model.loss_function(logits=logits, labels=labels, vocab_size=self.vocab_size, **loss_kwargs)

            #loss = lm_loss_num_projection + lm_loss_num_embedding + self.reconstruction_coef * reconstruction_loss
            #loss = lm_loss_num_projection + lm_loss_num_embedding
            #loss = lm_loss_num_projection
            
        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output


        return CausalNumValueLMOutputWithPast(
            loss=loss,
            lm_loss_num_embedding=lm_loss_num_embedding,
            lm_loss_num_projection=lm_loss_num_projection,
            reconstruction_loss=reconstruction_loss,
            number_proj_norm=number_proj_norm,
            logits=logits,
            number_embeddings=input_proj,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            avg_norm_per_number=avg_norm_per_number,
            avg_norm_per_word=avg_norm_per_word,
        )
    
    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: Optional[Cache] = None,
        attention_mask: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        """
        Prepare the model inputs for generation. In includes operations like computing the 4D attention mask or
        slicing inputs given the existing cache.

        See the forward pass in the model documentation for expected arguments (different models might have different
        requirements for e.g. `past_key_values`). This function should work as is for most LLMs.
        """

        # 1. Handle BC:
        model_inputs = {}
        # - some models don't have `Cache` support (which implies they don't expect `cache_position` in `forward`)
        if cache_position is None:
            past_length = past_key_values[0][0].shape[2] if past_key_values is not None else 0
            cache_position = torch.arange(past_length, input_ids.shape[1], dtype=torch.long, device=input_ids.device)

        # 2. Generic cache-dependent input preparation
        # If we have cache: let's slice `input_ids` through `cache_position`, to keep only the unprocessed tokens
        # Exception 1: when passing input_embeds, input_ids may be missing entries
        # Exception 2: some generation methods do special slicing of input_ids, so we don't need to do it here
        # Exception 3: with synced GPUs cache_position may go out of bounds, but we only want dummy token in that case
        if past_key_values is not None:
            model_inputs["past_key_values"] = past_key_values
            if inputs_embeds is not None or cache_position[-1] >= input_ids.shape[1]:  # Exception 1 or Exception 3
                input_ids = input_ids[:, -cache_position.shape[0] :]
            elif input_ids.shape[1] != cache_position.shape[0]:  # Default case (the "else", a no op, is Exception 2)
                input_ids = input_ids[:, cache_position]
        if cache_position[0] == 0:
            model_inputs["input_ids"] = input_ids
            model_inputs["inputs_embeds"] = None
        else:
            # `clone` calls in this function ensure a consistent stride. See #32227
            model_inputs["input_ids"] = None
            model_inputs["inputs_embeds"] = torch.where((input_ids==self.num_token_id).unsqueeze(-1), inputs_embeds[:, -input_ids.shape[1]:], self.model.wte(input_ids))
        # 3. Prepare base model inputs
        
        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        
        # 4. Create missing `position_ids` on the fly
        if (
            attention_mask is not None
            and kwargs.get("position_ids") is None
            and "position_ids" in set(inspect.signature(self.forward).parameters.keys())
        ):
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            kwargs["position_ids"] = position_ids  # placed in kwargs for further processing (see below)

        # 5. Slice model inputs if it's an input that should have the same length as `input_ids`
        for model_input_name in ["position_ids", "token_type_ids"] + self.num_value_config.kept_features:
            model_input = kwargs.get(model_input_name)
            if model_input is not None:
                if past_key_values:
                    model_input = model_input[:, -input_ids.shape[1] :]
                    model_input = model_input.clone(memory_format=torch.contiguous_format)
                model_inputs[model_input_name] = model_input

        # 6. Create 4D attention mask is we are using a `StaticCache` (important for performant compiled forward pass)
        if isinstance(past_key_values, StaticCache) and attention_mask.ndim == 2:
            batch_size, sequence_length, _ = model_inputs["inputs_embeds"].shape
            device = model_inputs["inputs_embeds"].device
            
            # Create the causal mask with fixed shape in advance, to reduce recompilations. If the function to create
            # the 4D causal mask exists, it should be present in the base model (XXXModel class).
            base_model = getattr(self, self.base_model_prefix, None)
            if base_model is None:
                causal_mask_creation_function = getattr(
                    self, "_prepare_4d_causal_attention_mask_with_cache_position", None
                )
            else:
                causal_mask_creation_function = getattr(
                    base_model, "_prepare_4d_causal_attention_mask_with_cache_position", None
                )
            if causal_mask_creation_function is None:
                logger.warning_once(
                    f"{self.__class__.__name__} has no `_prepare_4d_causal_attention_mask_with_cache_position` method "
                    "defined in its base modeling class. Compiled forward passes will be sub-optimal. If you're "
                    "writing code, see Llama for an example implementation. If you're a user, please report this "
                    "issue on GitHub."
                )
            else:
                attention_mask = causal_mask_creation_function(
                    attention_mask,
                    sequence_length=sequence_length,
                    target_length=past_key_values.get_max_cache_shape(),
                    dtype=self.dtype,
                    device=device,
                    cache_position=cache_position,
                    batch_size=batch_size,
                    config=self.config,
                    past_key_values=past_key_values,
                )
        if attention_mask is not None:
            model_inputs["attention_mask"] = attention_mask

        # 7. Forward ALL kwargs that are uninitialized (e.g. `use_cache`).
        for key, value in kwargs.items():
            if key not in model_inputs:
                model_inputs[key] = value

        # 8. Remove unexpected `generate` inputs (TODO @joao: fix trainer and examples)
        model_inputs.pop("labels", None)
        return model_inputs

    def _update_model_kwargs_for_generation(
        self,
        outputs: ModelOutput,
        model_kwargs: Dict[str, Any],
        is_encoder_decoder: bool = False,
        num_new_tokens: int = 1,
    ) -> Dict[str, Any]:
        model_kwargs = super()._update_model_kwargs_for_generation(outputs, model_kwargs, is_encoder_decoder, num_new_tokens)

        if all(kept_feature in model_kwargs for kept_feature in self.num_value_config.kept_features):
            for kept_feature in self.num_value_config.kept_features:
                temp_tensor = model_kwargs[kept_feature]
                num_features = temp_tensor.shape[-1]
                model_kwargs[kept_feature] = torch.cat([temp_tensor, torch.zeros(temp_tensor.shape[0], 1, num_features, dtype=temp_tensor.dtype).to(temp_tensor.device)], dim=1)

        model_kwargs["inputs_embeds"] = outputs.number_embeddings
        return model_kwargs




if __name__ == "__main__":
    pass
    """
    PROJECT_FOLDER = "Num-Value-Model"
    config = AutoConfig.from_pretrained(f"{PROJECT_FOLDER}/config_custom_gpt2")
    config_dict = json.load(open(f"{PROJECT_FOLDER}/config_custom_gpt2/config.json", "r"))
    tokenizer = AutoTokenizer.from_pretrained(f"{PROJECT_FOLDER}/tokenizer_custom")
    tokenizer = NumValueTokenizer(tokenizer, model_config_dict=config_dict)
    model = AutoModel.from_config(config, attn_implementation="eager")
    model = NumValueModelForCausalLM(model, tokenizer.num_token_id, device="cpu")

    # ------------------------------ For finetuning - load weights ---------------------------------
    
    state_dict = OrderedDict()
    weight_files = [
        f"best_model_numbercookbook_up_to_5_num_value_mlp/model.safetensors"
    ]

    for file in weight_files:
        with safe_open(file, framework="pt") as f:
            for key in f.keys():
                state_dict[key] = f.get_tensor(key)

    model.load_state_dict(state_dict)

    model = model.to("cpu")
    model.eval()
    # ------------------------------ For finetuning - load weights ---------------------------------
    

    tokenized = tokenizer("<|bos|> Subtract two numbers: 308 - 48 =", return_tensors="pt")
    tokenized1 = tokenizer("<|bos|> Subtract two numbers: 308 - 48 = 100", return_tensors="pt")
    tokenized2 = tokenizer("<|bos|> Get the maximal number: 5.56 and 12.646 = 12.646", return_tensors="pt")
    print(tokenized)
    print(tokenizer.convert_ids_to_tokens(tokenized["input_ids"][0]))
    
    del tokenized['token_type_ids']

    output = model.generate(**tokenized, max_new_tokens=10, eos_token_id=tokenizer.tokenizer.eos_token_id, pad_token_id=tokenizer.tokenizer.eos_token_id)
    output = model(**tokenized)
    output1 = model(**tokenized1)
    print(output)
    """