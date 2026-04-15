from transformers.generation.utils import *
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2Config,
    Qwen2MLP,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
    Qwen2PreTrainedModel,
    CausalLMOutputWithPast,
    KwargsForCausalLM,
    apply_rotary_pos_emb,
    Callable,
    eager_attention_forward,
    ALL_ATTENTION_FUNCTIONS,
    GradientCheckpointingLayer
)
from transformers.masking_utils import create_causal_mask
from transformers.processing_utils import Unpack
from transformers.utils import auto_docstring, can_return_tuple
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from .utils import temporarily_freeze_module, temporarily_eval


@dataclass
class LRMModelOutputWithPast(ModelOutput):
    last_hidden_state: Optional[torch.FloatTensor] = None
    latent_step_states: Optional[tuple[torch.FloatTensor, ...]] = None
    answer_step_states: Optional[tuple[torch.FloatTensor, ...]] = None
    past_key_values: Optional[Cache] = None
    hidden_states: Optional[tuple[torch.FloatTensor, ...]] = None
    attentions: Optional[tuple[torch.FloatTensor, ...]] = None


def fixed_cross_entropy(
    source: torch.Tensor,
    target: torch.Tensor,
    num_items_in_batch: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    **kwargs,
) -> torch.Tensor:
    reduction = "sum" if num_items_in_batch is not None else "mean"
    loss = nn.functional.cross_entropy(source, target, ignore_index=ignore_index, reduction=reduction)
    if reduction == "sum":
        # just in case users pass an int for num_items_in_batch, which could be the case for custom trainer
        if torch.is_tensor(num_items_in_batch):
            num_items_in_batch = num_items_in_batch.to(loss.device)
        loss = loss / num_items_in_batch
    return loss


def ForCausalLMLoss(
    logits,
    labels,
    vocab_size: int,
    num_items_in_batch: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    shift_labels: Optional[torch.Tensor] = None,
    **kwargs,
) -> torch.Tensor:
    # Upcast to float if we need to compute the loss to avoid potential precision issues
    logits = logits.float()

    if shift_labels is None:
        # Shift so that tokens < n predict n
        labels = nn.functional.pad(labels, (0, 1), value=ignore_index)
        shift_labels = labels[..., 1:].contiguous()

    # Flatten the tokens
    logits = logits.view(-1, vocab_size)
    shift_labels = shift_labels.view(-1)
    # Enable model parallelism
    shift_labels = shift_labels.to(logits.device)
    loss = fixed_cross_entropy(logits, shift_labels, num_items_in_batch, ignore_index, **kwargs)
    return loss


class Qwen2Attention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: Qwen2Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=True
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=True
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=True
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=True
        )
        
        self.num_latent = config.num_latent

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_value: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        cache_update: Optional[str] = "normal",
        latent_flag: Optional[torch.BoolTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[tuple[torch.Tensor]]]:        
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        if cache_update == "iter" and torch.any(latent_flag):
            cos = cos[latent_flag]
            sin = sin[latent_flag]

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if cache_update == "normal":
            if past_key_value is not None:
                # sin and cos are specific to RoPE models; cache_position needed for the static cache
                cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
                key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        elif cache_update == "iter":
            if past_key_value is not None:
                if len(past_key_value) <= self.layer_idx: # At the beginning of generation
                    past_key_value.key_cache.append(key_states)
                    past_key_value.value_cache.append(value_states)
                else:
                    attention_mask = attention_mask[latent_flag]
                    old_key_states, old_value_states = past_key_value[self.layer_idx]
                    old_key_states = old_key_states[latent_flag]
                    old_value_states = old_value_states[latent_flag]

                    old_key_states[:, :, -key_states.size(2):, :] = key_states
                    old_value_states[:, :, -key_states.size(2):, :] = value_states
                    
                    past_key_value.key_cache[self.layer_idx][latent_flag] = old_key_states
                    past_key_value.value_cache[self.layer_idx][latent_flag] = old_value_states

                    key_states, value_states = past_key_value[self.layer_idx]
                    key_states = key_states[latent_flag]
                    value_states = value_states[latent_flag]

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=None,  # main diff with Llama
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class Qwen2DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen2Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = Qwen2Attention(config=config, layer_idx=layer_idx)

        self.mlp = Qwen2MLP(config)
        self.input_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,  # necessary, but kept here for BC
        cache_update: Optional[str] = "normal",
        latent_flag: Optional[torch.BoolTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.FloatTensor, Optional[tuple[torch.FloatTensor, torch.FloatTensor]]]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states, self_attn_weights = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            cache_update=cache_update,
            latent_flag=latent_flag,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)

        return outputs


class Qwen2LatentAdapter(nn.Module):
    def __init__(self, config, target_rms=None):
        super().__init__()
        self.fc1_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.act_fn = nn.SiLU()
        self.fc2_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.register_buffer("target_rms", torch.tensor(1.0 if target_rms is None else target_rms), persistent=True)
        
    def rms_norm(self, x, eps=1e-5):
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()
        return x / rms
    
    def forward(self, x):
        h = self.fc2_proj(self.act_fn(self.fc1_proj(x)))
        h = x + h
        h = self.rms_norm(h).to(x.dtype) * self.target_rms.to(x.dtype)
        return h


class Qwen2LatentReasoningModel(Qwen2PreTrainedModel):
    def __init__(self, config: Qwen2Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen2DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen2RotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        self.tuning_type = config.tuning_type
        if self.tuning_type == "latent":
            self.use_distill = config.use_distill
            self.num_iter = config.num_iter
            self.iter_type = config.iter_type
            self.distill_type = config.distill_type
            self.latent_adapter = Qwen2LatentAdapter(config)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value
    
    def _extract_end_states(self, hidden_states, idx_list):
        max_len = max((len(idx) for idx in idx_list))
        end_states = hidden_states.new_zeros((hidden_states.size(0), max_len, hidden_states.size(-1)))
        for b, ids in enumerate(idx_list):
            end_states[b, :len(ids)] = hidden_states[b, ids, :]
        return end_states

    @can_return_tuple
    #@auto_docstring
    def forward(
        self,
        tokenizer,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        answer_input_ids: Optional[torch.LongTensor] = None,
        answer_attention_mask: Optional[torch.Tensor] = None,
        step2latent: Optional[torch.Tensor] = None,
        latent_flag: Optional[torch.BoolTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **flash_attn_kwargs: Unpack[FlashAttentionKwargs],
    ) -> LRMModelOutputWithPast:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        
        if self.gradient_checkpointing and self.training and use_cache:
            logger.warning_once(
                "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`."
            )
            use_cache = False

        # TODO (joao): remove this exception in v4.56 -- it exists for users that try to pass a legacy cache
        if not isinstance(past_key_values, (type(None), Cache)):
            raise ValueError("The `past_key_values` should be either a `Cache` object or `None`.")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        #########################################################
        ############### Find idx of latent region ###############
        if self.tuning_type == "latent":
            batch_size, cur_len = input_ids.shape
        
            if self.training:
                latent_flag = torch.ones(batch_size, dtype=torch.bool, device=self.device)

            latent_ids_mask = input_ids.eq(self.config.latent_id)
    
            if torch.any(latent_flag) and cur_len > self.config.num_latent:
                latent_windows = latent_ids_mask.unfold(dimension=1, size=self.config.num_latent, step=1)
                latent_candidates = latent_windows.all(dim=2)
    
                start_idx_latent = []
                end_idx_latent = []
                idx_eol = []

                for i in range(batch_size):
                    nz = latent_candidates[i].nonzero(as_tuple=False).squeeze(1)
                    start_idx_latent.append(nz)
                    end_idx_latent.append(nz + self.config.num_latent - 1)
                    idx_eol.append(nz + self.config.num_latent)
         
                max_num_latent = max((len(item) for item in start_idx_latent))
                latent_starts = input_ids.new_full((batch_size, max_num_latent), -1)
     
                for i, idx in enumerate(start_idx_latent):
                    if idx.numel() > 0:
                        latent_starts[i, :idx.numel()] = idx
                
                '''latent_ends = input_ids.new_full((batch_size, max_num_latent), -1)
                for i, idx in enumerate(end_idx_latent):
                    if idx.numel() > 0:
                        latent_ends[i, :idx.numel()] = idx'''

                latent_valid_mask = latent_starts.ne(-1)
                batch_latent_idx = torch.arange(batch_size, device=self.device).unsqueeze(1).expand_as(latent_starts)
                batch_latent_idx = batch_latent_idx[latent_valid_mask].unsqueeze(1).expand(-1, self.config.num_latent)
                offsets = torch.arange(self.config.num_latent, device=self.device).view(1, -1)
                latent_position = latent_starts[latent_valid_mask].unsqueeze(1) + offsets 
        ############### Find idx of latent region ###############
        #########################################################
        
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()
        
        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        causal_mask = create_causal_mask(
            config=self.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )

        hidden_states = inputs_embeds
        
        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
    
        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        if self.tuning_type == "text":
            for decoder_layer in self.layers[: self.config.num_hidden_layers]:
                if output_hidden_states:
                    all_hidden_states += (hidden_states,)

                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                    cache_update="normal",
                    **flash_attn_kwargs,
                )

                hidden_states = layer_outputs[0]

                if output_attentions:
                    all_self_attns += (layer_outputs[1],)
        
    
            hidden_states = self.norm(hidden_states)

            if output_hidden_states:
                all_hidden_states += (hidden_states,)
        if self.tuning_type == "latent" and self.num_iter > 0:
            if self.training:
                if self.num_iter == 1:
                    all_iter_states = []
                    all_inner_iter_states = ()

                    for decoder_layer in self.layers[: self.config.num_hidden_layers]:
                        layer_outputs = decoder_layer(
                            hidden_states,
                            attention_mask=causal_mask,
                            position_ids=position_ids,
                            output_attentions=output_attentions,
                            position_embeddings=position_embeddings,
                            **flash_attn_kwargs,
                        )
                        hidden_states = layer_outputs[0]

                        if self.training and self.use_distill:
                            end_states = self._extract_end_states(hidden_states, idx_eol)
                            all_inner_iter_states += (end_states,)

                    if self.training and self.use_distill:
                        all_iter_states.append(all_inner_iter_states)
                else:
                    context_embeds = inputs_embeds.clone()
                    all_iter_states = []
                    if self.iter_type == "parallel":
                        for iteration in range(self.num_iter):
                            all_inner_iter_states = ()
                            iter_states = context_embeds

                            for decoder_layer in self.layers[: self.config.num_hidden_layers]:
                                layer_outputs = decoder_layer(
                                    iter_states,
                                    attention_mask=causal_mask,
                                    position_ids=position_ids, # batch size is 1
                                    output_attentions=output_attentions,
                                    position_embeddings=position_embeddings, # batch size is 1
                                    **flash_attn_kwargs,
                                )
                                iter_states = layer_outputs[0]

                                if self.training and self.use_distill:
                                    end_states = self._extract_end_states(iter_states, idx_eol)
                                    all_inner_iter_states += (end_states,)

                            if self.training and self.use_distill:
                                if self.distill_type == "every":
                                    all_iter_states.append(all_inner_iter_states)
                                elif self.distill_type == "last" and iteration == self.num_iter - 1:
                                    all_iter_states.append(all_inner_iter_states)
                            
                            hidden_states = iter_states
                            latent_block_states = hidden_states[batch_latent_idx, latent_position]
                            context_embeds[batch_latent_idx, latent_position] = self.latent_adapter(latent_block_states)

                    elif self.iter_type == "sequential":
                        for i in range(max_num_latent):
                            starts_latent_block_i = latent_starts[:, i]
                            valid_latent_block_i = starts_latent_block_i.ne(-1)

                            position_latent_block_i = starts_latent_block_i[valid_latent_block_i].unsqueeze(1) + offsets
                            batch_idx_i = torch.arange(batch_size, device=self.device)[valid_latent_block_i]
                            batch_latent_idx_i = batch_idx_i.unsqueeze(1).expand(-1, self.config.num_latent)

                            iter_attention_mask = causal_mask[valid_latent_block_i]
                            for iteration in range(self.num_iter):
                                all_inner_iter_states = ()
                                iter_states = context_embeds[valid_latent_block_i]

                                for decoder_layer in self.layers[: self.config.num_hidden_layers]:
                                    layer_outputs = decoder_layer(
                                        iter_states,
                                        attention_mask=iter_attention_mask,
                                        position_ids=position_ids, # batch size is 1
                                        output_attentions=output_attentions,
                                        position_embeddings=position_embeddings, # batch size is 1
                                        **flash_attn_kwargs,
                                    )
                                    iter_states = layer_outputs[0]

                                    if self.training and self.use_distill:
                                        end_states = self._extract_end_states(iter_states, idx_eol)
                                        all_inner_iter_states += (end_states,)

                                if self.training and self.use_distill:
                                    if self.distill_type == "every":
                                        if len(all_iter_states) < self.num_iter:
                                            all_iter_states.append(all_inner_iter_states)
                                        else:
                                            for l in range(len(all_inner_iter_states)):
                                                all_iter_states[iteration][l][valid_latent_block_i] = all_inner_iter_states[l]
                                    elif self.distill_type == "last" and iteration == self.num_iter - 1:
                                        if len(all_iter_states) == 0:
                                            all_iter_states.append(all_inner_iter_states)
                                        else:
                                            for l in range(len(all_inner_iter_states)):
                                                all_iter_states[0][l][valid_latent_block_i] = all_inner_iter_states[l]
                                
                                hidden_states[valid_latent_block_i] = iter_states
                                latent_block_states_i = hidden_states[batch_latent_idx_i, position_latent_block_i]
                                context_embeds[batch_latent_idx_i, position_latent_block_i] = self.latent_adapter(latent_block_states_i.detach())

            else:
                common_kwargs = dict(
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                    **flash_attn_kwargs,
                )
                has_latent = bool(torch.any(latent_flag))
                all_latent = bool(torch.all(latent_flag)) if has_latent else False

                if not has_latent:
                    for decoder_layer in self.layers[: self.config.num_hidden_layers]:
                        layer_outputs = decoder_layer(
                            hidden_states,
                            cache_update="normal",
                            **common_kwargs,
                        )
                        hidden_states = layer_outputs[0]
                else:
                    if not all_latent:
                        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
                            layer_outputs = decoder_layer(
                                hidden_states,
                                cache_update="normal",
                                **common_kwargs,
                            )
                            hidden_states = layer_outputs[0]
                        
                        latent_block_states = hidden_states[batch_latent_idx, latent_position]
                        tmp_inputs_embeds = self.embed_tokens(input_ids)
                        tmp_inputs_embeds[batch_latent_idx, latent_position] = self.latent_adapter(latent_block_states)
                        latent_states  = tmp_inputs_embeds[latent_flag]
                    else:
                        latent_states = hidden_states[latent_flag]

                    total_iters = self.num_iter if all_latent else (self.num_iter - 1)
                    for _ in range(total_iters):
                        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
                            layer_outputs = decoder_layer(
                                latent_states,
                                cache_update="iter",
                                latent_flag=latent_flag,
                                **common_kwargs,
                            )
                            latent_states = layer_outputs[0]
    
                        hidden_states[latent_flag] = latent_states
                        latent_block_states = hidden_states[batch_latent_idx, latent_position]
                        tmp_inputs_embeds = self.embed_tokens(input_ids)
                        tmp_inputs_embeds[batch_latent_idx, latent_position] = self.latent_adapter(latent_block_states)
                        latent_states = tmp_inputs_embeds[latent_flag]
                    
                    hidden_states[latent_flag] = latent_states
                
            hidden_states = self.norm(hidden_states)
        #################################################
        ############### Self Distillation ###############
        latent_step_states, answer_step_states = None, None
        if self.training and self.tuning_type == "latent" and answer_input_ids is not None:
            eot_id = torch.tensor([self.config.eot_id], device=answer_input_ids.device).squeeze(-1)
            answer_mask = torch.isin(answer_input_ids, eot_id)
            batch_idx, answer_position = answer_mask.nonzero(as_tuple=True)

            idx_eot = []
            for i in range(batch_size):
                curr_answer_idx = (batch_idx == i).nonzero(as_tuple=True)[0]
                s2l = step2latent[i][step2latent[i] != -1]
                curr_answer_idx = curr_answer_idx[s2l]
                idx_eot.append(answer_position[curr_answer_idx])

            with temporarily_freeze_module(self.frozen_rotary_emb), \
                temporarily_freeze_module(self.frozen_layers), \
                temporarily_freeze_module(self.frozen_norm), \
                temporarily_eval(self.frozen_rotary_emb, self.frozen_layers, self.frozen_norm), \
                torch.inference_mode():

                answer_inputs_embeds = self.embed_tokens(answer_input_ids)
                batch_size, _, _ = answer_inputs_embeds.shape

                answer_cache_position = torch.arange(0, answer_inputs_embeds.shape[1], device=answer_inputs_embeds.device)
                answer_position_ids = answer_cache_position.unsqueeze(0)
                
                answer_causal_mask = create_causal_mask(
                    config=self.config,
                    input_embeds=answer_inputs_embeds,
                    attention_mask=answer_attention_mask,
                    cache_position=answer_cache_position,
                    past_key_values=None,
                    position_ids=answer_position_ids,
                )

                answer_hidden_states = answer_inputs_embeds
                # create position embeddings to be shared across the decoder layers
                answer_position_embeddings = self.frozen_rotary_emb(answer_hidden_states, answer_position_ids)

                # decoder layers
                all_answer_states = ()
                for decoder_layer in self.frozen_layers[: self.config.num_hidden_layers]:
                    layer_outputs = decoder_layer(
                        answer_hidden_states,
                        attention_mask=answer_causal_mask,
                        position_ids=answer_position_ids,
                        cache_position=answer_cache_position,
                        position_embeddings=answer_position_embeddings,
                        **flash_attn_kwargs,
                    )

                    answer_hidden_states = layer_outputs[0]
                    end_states = self._extract_end_states(answer_hidden_states, idx_eot)
                    all_answer_states += (end_states, )

                answer_hidden_states = self.frozen_norm(answer_hidden_states)
            # Use pos_pair to extract the hidden states from answer_hidden_states and hidden_states
            max_len = max((len(idx) for idx in idx_eol))
            latent_step_states = hidden_states.new_zeros(
                len(all_iter_states),
                len(all_answer_states),
                batch_size,
                max_len,
                hidden_states.size(-1)
            )
            answer_step_states = hidden_states.new_zeros(
                len(all_answer_states),
                batch_size,
                max_len,
                hidden_states.size(-1)
            )
            for i, iter_states in enumerate(all_iter_states):
                for l, layer_states in enumerate(iter_states):
                    latent_step_states[i, l, :, :, :] = layer_states
                    if i == 0:
                        answer_states = all_answer_states[l]
                        #print(answer_states.shape)
                        answer_step_states[l, :, :, :] = answer_states
        ############### Self Distillation ###############
        #################################################

        return LRMModelOutputWithPast(
            last_hidden_state=hidden_states,
            latent_step_states=latent_step_states,
            answer_step_states=answer_step_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


class Qwen2ForLatentCausalLM(Qwen2PreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen2LatentReasoningModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.tuning_type = config.tuning_type
        if self.tuning_type == "latent":
            self.weight_type = config.weight_type

        # Initialize weights and apply final processing
        self.post_init()
    
    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model
    
    @can_return_tuple
    #@auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        answer_input_ids: Optional[torch.LongTensor] = None,
        answer_attention_mask: Optional[torch.Tensor] = None,
        step2latent: Optional[torch.Tensor] = None,
        latent_flag: Optional[torch.BoolTensor] = None,
        inference_flag: Optional[bool] = False,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: Unpack[KwargsForCausalLM],
    ) -> CausalLMOutputWithPast:

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            tokenizer = self.tokenizer,
            input_ids=input_ids,
            attention_mask=attention_mask,
            answer_input_ids=answer_input_ids,
            answer_attention_mask=answer_attention_mask,
            step2latent=step2latent,
            latent_flag=latent_flag,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None and inference_flag is False:
            loss = self.compute_loss(
                lm_logits=logits,
                labels=labels,
                latent_step_states=outputs.latent_step_states,
                answer_step_states=outputs.answer_step_states,
                vocab_size=self.config.vocab_size
            )

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def compute_loss(
        self,
        lm_logits,
        labels,
        latent_step_states,
        answer_step_states,
        vocab_size,
    ) -> torch.Tensor:
        causal_lm_loss = ForCausalLMLoss(
            logits=lm_logits,
            labels=labels,
            vocab_size=vocab_size
        )
        total_loss = causal_lm_loss

        distill_loss = 0
        if latent_step_states is not None:
            eps = 1e-6
            max_search_steps = 32
            weight_last_iter = 0.80
            device = latent_step_states.device
            dtype = latent_step_states.dtype
            
            nz_answer_step = answer_step_states.abs().sum(dim=-1) > 0
            nz_latent_step = latent_step_states.abs().sum(dim=-1) > 0
            mask = nz_latent_step & nz_answer_step.unsqueeze(0)

            answer_step_std = answer_step_states.std(dim=-1, unbiased=False)
            denom_per_layer = mask.sum(dim=(1, 2)).clamp_min(1.0)
            sigma_per_layer = ((answer_step_std * mask).sum(dim=(1, 2)) / denom_per_layer)
            sigma_per_layer = sigma_per_layer.clamp_min(eps)

            l1_step = (answer_step_states.unsqueeze(0) - latent_step_states).abs().mean(dim=-1)
            normalized_l1 = l1_step / sigma_per_layer[None, :, None, None]
        
            num_iters = latent_step_states.size(0)
            t = torch.arange(1, num_iters + 1, device=device, dtype=dtype)
            if num_iters == 1:
                v = torch.ones(1, device=device, dtype=dtype)
                v = v / (v.sum() + eps)
                v = v.view(num_iters, 1, 1, 1)
            elif num_iters > 1:
                if self.weight_type == "softmax":
                    # softmax weight version
                    alpha_low, alpha_high = 0.0, 2.0

                    def last_ratio_softmax(a):
                        with torch.no_grad():
                            scores = t * a
                            v = torch.softmax(scores, dim=0)
                            return float(v[-1].item())
                    
                    for _ in range(max_search_steps):
                        if last_ratio_softmax(alpha_high) >= weight_last_iter - eps:
                            break
                        alpha_high *= 1.5
                    
                    for _ in range(max_search_steps):
                        alpha_mid = 0.5 * (alpha_low + alpha_high)
                        p_mid = last_ratio_softmax(alpha_mid)
                        if abs(p_mid - weight_last_iter) <= 1e-5:
                            alpha_low = alpha_high = alpha_mid
                            break
                        if p_mid < weight_last_iter:
                            alpha_low = alpha_mid
                        else:
                            alpha_high = alpha_mid
                    
                    alpha = 0.5 * (alpha_low + alpha_high)
                    v = torch.softmax(t * alpha, dim=0)
                    v = v / (v.sum() + eps)

                    u = torch.full_like(v, 1.0 / num_iters)
                    v = (1.0 - 0.01) * v + 0.01 * u
                    v = v / (v.sum() + eps)

                    v = v.view(num_iters, 1, 1, 1)
                elif self.weight_type == "uniform":
                    # uniform weight version
                    v = torch.ones_like(t)
                    v = v / (v.sum() + eps)
                    v = v.view(num_iters, 1, 1, 1)

            weighted = normalized_l1 * mask * v
            denom_all = (mask * v).sum().clamp_min(1.0)
            distill_loss = weighted.sum() / denom_all
            total_loss += 0.5 * distill_loss

        return total_loss


    def _sample(
        self,
        input_ids: torch.LongTensor,
        logits_processor: LogitsProcessorList,
        stopping_criteria: StoppingCriteriaList,
        generation_config: GenerationConfig,
        synced_gpus: bool, # False
        streamer: Optional["BaseStreamer"],
        **model_kwargs,
    ) -> Union[GenerateNonBeamOutput, torch.LongTensor]:
        # init values
        pad_token_id = generation_config._pad_token_tensor # None
        output_attentions = generation_config.output_attentions # False
        output_hidden_states = generation_config.output_hidden_states # False
        output_scores = generation_config.output_scores # False
        output_logits = generation_config.output_logits # None
        return_dict_in_generate = generation_config.return_dict_in_generate # False
        has_eos_stopping_criteria = any(hasattr(criteria, "eos_token_id") for criteria in stopping_criteria) # False
        do_sample = generation_config.do_sample # False

        # init attention / hidden states / scores tuples
        scores = () if (return_dict_in_generate and output_scores) else None # None
        raw_logits = () if (return_dict_in_generate and output_logits) else None # None
        decoder_attentions = () if (return_dict_in_generate and output_attentions) else None # None
        cross_attentions = () if (return_dict_in_generate and output_attentions) else None # None
        decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None # None

        # if model is an encoder-decoder, retrieve encoder attention weights and hidden states
        if return_dict_in_generate and self.config.is_encoder_decoder:
            encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
            encoder_hidden_states = (
                model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None
            )

        # keep track of which sequences are already finished
        batch_size, cur_len = input_ids.shape[:2]
        this_peer_finished = False
        unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=input_ids.device)
        model_kwargs = self._get_initial_cache_position(cur_len, input_ids.device, model_kwargs)

        model_forward = self.__call__
        compile_forward = self._valid_auto_compile_criteria(model_kwargs, generation_config) # False
        if compile_forward:
            os.environ["TOKENIZERS_PARALLELISM"] = "0"
            model_forward = self.get_compiled_call(generation_config.compile_config)

        if generation_config.prefill_chunk_size is not None:
            model_kwargs = self._prefill_chunking(input_ids, generation_config, **model_kwargs)
            is_prefill = False
        else:
            is_prefill = True

        ###############################################
        ############### Setting For LRM ###############
        latent_flag = torch.ones(batch_size, dtype=torch.bool, device=input_ids.device)
        if self.tuning_type == "latent":
            stop_latent = torch.zeros(batch_size, dtype=torch.bool, device=input_ids.device)
            start_think_id = torch.tensor([self.config.bol_id], device=input_ids.device).squeeze(-1)
            answer_id = self.tokenizer("####", add_special_tokens=False)['input_ids']
            answer_id = torch.tensor(answer_id, device=input_ids.device).squeeze(-1)
        ############### Setting For LRM ###############
        ###############################################

        while self._has_unfinished_sequences(this_peer_finished, synced_gpus, device=input_ids.device):
            # prepare model inputs
            model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)

            # prepare variable output controls (note: some models won't accept all output controls)
            model_inputs.update({"output_attentions": output_attentions} if output_attentions else {})
            model_inputs.update({"output_hidden_states": output_hidden_states} if output_hidden_states else {})
            
            if is_prefill:
                outputs = self(
                    **model_inputs,
                    latent_flag=latent_flag,
                    inference_flag=True,
                    return_dict=True
                )
                is_prefill = False
            else:
                outputs = model_forward(
                    **model_inputs,
                    latent_flag=latent_flag,
                    inference_flag=True,
                    return_dict=True
                )

            # synced_gpus: don't waste resources running the code we don't need; kwargs must be updated before skipping
            model_kwargs = self._update_model_kwargs_for_generation(
                outputs,
                model_kwargs,
                is_encoder_decoder=self.config.is_encoder_decoder,
            )
            if synced_gpus and this_peer_finished:
                continue

            # Clone is needed to avoid keeping a hanging ref to outputs.logits which may be very large for first iteration
            # (the clone itself is always small)
            next_token_logits = outputs.logits[:, -1, :].to(copy=True, dtype=torch.float32, device=input_ids.device)

            # pre-process distribution
            next_token_scores = logits_processor(input_ids, next_token_logits)
            
            # Store scores, attentions and hidden_states when required
            if return_dict_in_generate:
                if output_scores:
                    scores += (next_token_scores,)
                if output_logits:
                    raw_logits += (next_token_logits,)
                if output_attentions:
                    decoder_attentions += (
                        (outputs.decoder_attentions,) if self.config.is_encoder_decoder else (outputs.attentions,)
                    )
                    if self.config.is_encoder_decoder:
                        cross_attentions += (outputs.cross_attentions,)

                if output_hidden_states:
                    decoder_hidden_states += (
                        (outputs.decoder_hidden_states,)
                        if self.config.is_encoder_decoder
                        else (outputs.hidden_states,)
                    )

            # token selection
            if do_sample:
                probs = nn.functional.softmax(next_token_scores, dim=-1)
                # TODO (joao): this OP throws "skipping cudagraphs due to ['incompatible ops']", find solution
                next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
            else:
                next_tokens = torch.argmax(next_token_scores, dim=-1)

            # finished sentences should have their next token be a padding token
            if has_eos_stopping_criteria:
                next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)
            
            # update generated ids, model inputs, and length for next step
            input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)

            if self.tuning_type == "latent":
                is_answer = torch.isin(next_tokens, answer_id)
                stop_latent |= is_answer
                start_think = torch.isin(next_tokens, start_think_id) & (~stop_latent)
                latent_flag[:] = start_think
                mask = start_think.bool().unsqueeze(1)

                if torch.any(start_think):
                    # Add new latent/pad block info
                    pad_block = torch.full((batch_size, self.config.num_latent), self.tokenizer.pad_token_id, device=input_ids.device)
                    latent_block = torch.full((batch_size, self.config.num_latent), self.config.latent_id, device=input_ids.device)

                    # Do the similar process to input_ids to track the position of last latent block
                    pad_input_ids = torch.cat([input_ids[:, :-1], pad_block, input_ids[:, -1:]], dim=1)
                    latent_input_ids = torch.cat([input_ids, latent_block], dim=1)
                    input_ids = torch.where(mask, latent_input_ids, pad_input_ids)

                    attention_mask = model_kwargs["attention_mask"]

                    zeros_pad = attention_mask.new_zeros((batch_size, self.config.num_latent))
                    ones_pad = attention_mask.new_ones((batch_size, self.config.num_latent))
                    left_padded_mask = torch.cat([attention_mask[:, :-1], zeros_pad, attention_mask[:, -1:]], dim=-1)
                    right_padded_mask = torch.cat([attention_mask, ones_pad], dim=-1)

                    expanded_mask = mask.expand(-1, attention_mask.size(1) + self.config.num_latent)

                    model_kwargs["attention_mask"] = torch.where(expanded_mask, right_padded_mask, left_padded_mask)
                    
                    past_cache_positions = model_kwargs["cache_position"]
                    q_len = 1 + self.config.num_latent
                    new_cache_positions = torch.arange(
                        past_cache_positions[-1], 
                        past_cache_positions[-1] + q_len, 
                        dtype=past_cache_positions.dtype, 
                        device=past_cache_positions.device
                    )
                    model_kwargs["cache_position"] = new_cache_positions

            if streamer is not None:
                streamer.put(next_tokens.cpu())

            unfinished_sequences = unfinished_sequences & ~stopping_criteria(input_ids, scores)
            this_peer_finished = unfinished_sequences.max() == 0
            cur_len += 1

            # This is needed to properly delete outputs.logits which may be very large for first iteration
            # Otherwise a reference to outputs is kept which keeps the logits alive in the next iteration
            del outputs

        if streamer is not None:
            streamer.end()

        if return_dict_in_generate:
            if self.config.is_encoder_decoder:
                return GenerateEncoderDecoderOutput(
                    sequences=input_ids,
                    scores=scores,
                    logits=raw_logits,
                    encoder_attentions=encoder_attentions,
                    encoder_hidden_states=encoder_hidden_states,
                    decoder_attentions=decoder_attentions,
                    cross_attentions=cross_attentions,
                    decoder_hidden_states=decoder_hidden_states,
                    past_key_values=model_kwargs.get("past_key_values"),
                )
            else:
                return GenerateDecoderOnlyOutput(
                    sequences=input_ids,
                    scores=scores,
                    logits=raw_logits,
                    attentions=decoder_attentions,
                    hidden_states=decoder_hidden_states,
                    past_key_values=model_kwargs.get("past_key_values"),
                )
        else:
            return input_ids
    

    def _update_model_kwargs_for_generation(
        self,
        outputs: ModelOutput,
        model_kwargs: dict[str, Any],
        is_encoder_decoder: bool = False,
        num_new_tokens: int = 1,
    ) -> dict[str, Any]:
        # update past_key_values keeping its naming used in model code
        for possible_cache_name in ALL_CACHE_NAMES:
            if possible_cache_name in outputs:
                # TODO (joao): remove output/input mismatch when these old models (xlnet, reformer) are deprecated
                if possible_cache_name in ("past_buckets_states", "mems"):
                    cache_name = "past_key_values"
                else:
                    cache_name = possible_cache_name
                model_kwargs[cache_name] = getattr(outputs, possible_cache_name)
                break

        # update token_type_ids with last value
        if "token_type_ids" in model_kwargs:
            token_type_ids = model_kwargs["token_type_ids"]
            model_kwargs["token_type_ids"] = torch.cat([token_type_ids, token_type_ids[:, -1].unsqueeze(-1)], dim=-1)

        if not is_encoder_decoder:
            # update attention mask
            if "attention_mask" in model_kwargs:
                attention_mask = model_kwargs["attention_mask"]
                model_kwargs["attention_mask"] = torch.cat(
                    [attention_mask, attention_mask.new_ones((attention_mask.shape[0], 1))], dim=-1
                )
        else:
            # update decoder attention mask
            if "decoder_attention_mask" in model_kwargs:
                decoder_attention_mask = model_kwargs["decoder_attention_mask"]
                model_kwargs["decoder_attention_mask"] = torch.cat(
                    [decoder_attention_mask, decoder_attention_mask.new_ones((decoder_attention_mask.shape[0], 1))],
                    dim=-1,
                )

        if model_kwargs.get("use_cache", True):
            model_kwargs["cache_position"] = model_kwargs["cache_position"][-1:] + num_new_tokens
        else:
            past_positions = model_kwargs.pop("cache_position")
            new_positions = torch.arange(
                past_positions[-1] + 1, past_positions[-1] + num_new_tokens + 1, dtype=past_positions.dtype
            ).to(past_positions.device)
            model_kwargs["cache_position"] = torch.cat((past_positions, new_positions))
        return model_kwargs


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
        if self._supports_cache_class:
            model_inputs["cache_position"] = cache_position
        # - `cache_position` was not a mandatory input in `prepare_inputs_for_generation` for those models, and this
        #   function may be called outside of `generate`. Handle most use cases by creating `cache_position` on the fly
        #   (this alternative is not as robust as calling `generate` and letting it create `cache_position`)
        elif cache_position is None:
            past_length = past_key_values[0][0].shape[2] if past_key_values is not None else 0
            cache_position = torch.arange(past_length, input_ids.shape[1], dtype=torch.long, device=input_ids.device)

        # 2. Generic cache-dependent input preparation
        if past_key_values is not None:
            model_inputs["past_key_values"] = past_key_values
            inputs_embeds, input_ids = self._cache_dependant_input_preparation(
                input_ids, inputs_embeds, cache_position
            )

        # 3. Prepare base model inputs
        input_ids_key = "decoder_input_ids" if self.config.is_encoder_decoder else "input_ids"
        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step for every prompt.
        if not self.config.is_encoder_decoder:
            if inputs_embeds is not None and len(cache_position) == inputs_embeds.shape[1]:
                model_inputs[input_ids_key] = None
                model_inputs["inputs_embeds"] = inputs_embeds
            else:
                # `clone` calls in this function ensure a consistent stride. See #32227
                model_inputs[input_ids_key] = input_ids.clone(memory_format=torch.contiguous_format)
                model_inputs["inputs_embeds"] = None
        else:
            model_inputs[input_ids_key] = input_ids.clone(memory_format=torch.contiguous_format)

        # 4. Create missing `position_ids` on the fly
        encoder_attention_mask = attention_mask if self.config.is_encoder_decoder else None
        attention_mask = (
            kwargs.pop("decoder_attention_mask", None) if self.config.is_encoder_decoder else attention_mask
        )
        attention_mask_key = "decoder_attention_mask" if self.config.is_encoder_decoder else "attention_mask"
        position_ids_key = "decoder_position_ids" if self.config.is_encoder_decoder else "position_ids"
        if (
            attention_mask is not None
            and kwargs.get(position_ids_key) is None
            and position_ids_key in set(inspect.signature(self.forward).parameters.keys())
        ):
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            kwargs[position_ids_key] = position_ids # placed in kwargs for further processing (see below)


        # 5. Slice model inputs if it's an input that should have the same length as `input_ids`
        for model_input_name in ["position_ids", "token_type_ids", "decoder_position_ids"]:
            model_input = kwargs.get(model_input_name)
            if model_input is not None:
                if past_key_values is not None:
                    current_input_length = (
                        model_inputs["inputs_embeds"].shape[1]
                        if model_inputs.get("inputs_embeds") is not None
                        else model_inputs[input_ids_key].shape[1]
                    )
                    model_input = model_input[:, -current_input_length:]
                    model_input = model_input.clone(memory_format=torch.contiguous_format)
                model_inputs[model_input_name] = model_input

        # 6. Create 4D attention mask is we are using a compilable cache (important for performant compiled forward
        # pass)
        if (
            isinstance(past_key_values, Cache)
            and past_key_values.is_compileable
            and attention_mask is not None
            and attention_mask.ndim == 2
        ):
            if not self.config.is_encoder_decoder and model_inputs["inputs_embeds"] is not None:
                batch_size, sequence_length, _ = model_inputs["inputs_embeds"].shape
            else:
                batch_size, sequence_length = model_inputs[input_ids_key].shape[:2]

            # Create the causal mask with fixed shape in advance, to reduce recompilations. If the function to create
            # the 4D causal mask exists, it should be present in the base model (XXXModel class) or in its decoder.
            base_model = getattr(self, self.base_model_prefix, self)
            decoder = base_model.get_decoder() if hasattr(base_model, "get_decoder") else None
            causal_mask_creation_function = getattr(
                base_model, "_prepare_4d_causal_attention_mask_with_cache_position", None
            )
            if causal_mask_creation_function is None and decoder is not None: # it may be in the decoder
                causal_mask_creation_function = getattr(
                    decoder, "_prepare_4d_causal_attention_mask_with_cache_position", None
                )

            # If it's not defined, it means the model uses the new general mask API
            if causal_mask_creation_function is None: # can't be found
                token_type_ids = getattr(model_input, "token_type_ids", None)
                position_ids = getattr(model_input, position_ids_key, None)
                # Some models may overwrite the general one
                causal_mask_creation_function = getattr(self, "create_masks_for_generate", create_masks_for_generate)
                attention_mask = causal_mask_creation_function(
                    config=self.config,
                    # we only need batch size, seq_length and dtype here - we don't care about the values of the embeddings
                    input_embeds=torch.empty((batch_size, sequence_length), dtype=self.dtype),
                    attention_mask=attention_mask,
                    cache_position=cache_position,
                    past_key_values=past_key_values,
                    position_ids=position_ids,
                    token_type_ids=token_type_ids,
                )
            else:
                attention_mask = causal_mask_creation_function(
                    attention_mask,
                    sequence_length=sequence_length,
                    target_length=past_key_values.get_max_cache_shape(),
                    dtype=self.dtype,
                    cache_position=cache_position,
                    batch_size=batch_size,
                    config=self.config,
                    past_key_values=past_key_values,
                )
        if attention_mask is not None:
            model_inputs[attention_mask_key] = attention_mask

        if encoder_attention_mask is not None:
            model_inputs["attention_mask"] = encoder_attention_mask

        # 7. Forward ALL kwargs that are uninitialized (e.g. `use_cache`).
        for key, value in kwargs.items():
            if key not in model_inputs:
                model_inputs[key] = value

        # 8. Remove unexpected `generate` inputs (TODO @joao: fix trainer and examples)
        model_inputs.pop("labels", None)
        return model_inputs
