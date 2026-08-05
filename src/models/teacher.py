import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt_utils
from chronos import ChronosPipeline
from .layers import SpatialAdapter


class AttentionPooling(nn.Module):
    """
    Learnable attention pooling over the sequence dimension.
    Instead of mean pooling (equal weight to all timesteps),
    learns which timesteps are most important.

    query: learnable vector [D]
    keys/values: hidden states [SeqLen, D]
    output: weighted sum [D]
    """
    def __init__(self, embed_dim):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.scale = embed_dim ** -0.5

    def forward(self, hidden_states, attention_mask=None):
        """
        Args:
            hidden_states: [B, SeqLen, D]
            attention_mask: [B, SeqLen] optional, 1=valid, 0=pad
        Returns:
            pooled: [B, D]
        """
        scores = torch.matmul(self.query.expand(hidden_states.size(0), -1, -1),
                              hidden_states.transpose(1, 2)) * self.scale

        if attention_mask is not None:
            mask = (1 - attention_mask.unsqueeze(1).float()) * -1e9
            scores = scores + mask

        weights = torch.softmax(scores, dim=-1)  # [B, 1, SeqLen]
        pooled = torch.matmul(weights, hidden_states).squeeze(1)  # [B, D]
        return pooled


class STChronosTeacher(nn.Module):
    """
    Spatio-Temporal Chronos Teacher Model (v2).
    Wraps a Chronos model with a trainable Spatial Adapter.

    v2 improvements (all backward-compatible, controlled by flags):
    - Selective unfreezing of last N T5 encoder layers
    - Attention pooling instead of mean pooling
    - Multi-layer GAT spatial adapter
    - Gradient checkpointing on unfrozen encoder blocks (saves VRAM)
    """
    def __init__(self,
                 chronos_model_id="amazon/chronos-t5-small",
                 num_nodes=None,
                 prediction_length=12,
                 context_length=12,
                 use_spatial=True,
                 # v2 options
                 unfreeze_layers=0,
                 pool_mode="mean",        # "mean" or "attention"
                 gat_layers=1,
                 gat_hidden_dim=64,
                 gat_heads=4,
                 # A100 options
                 gradient_checkpointing=False,
                 # ablation options
                 random_init=False):
        super().__init__()

        self.num_nodes = num_nodes
        self.prediction_length = prediction_length
        self.context_length = context_length
        self.use_spatial = use_spatial
        self.unfreeze_layers = unfreeze_layers
        self.pool_mode = pool_mode
        self.gradient_checkpointing = gradient_checkpointing

        print(f"Loading Chronos model: {chronos_model_id}")
        _dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.pipeline = ChronosPipeline.from_pretrained(
            chronos_model_id,
            device_map="cuda" if torch.cuda.is_available() else "cpu",
            dtype=_dtype,
        )

        # Access underlying models
        self.chronos_wrapper = self.pipeline.model
        self.t5_model = self.chronos_wrapper.model

        # === Random Init Ablation ===
        if random_init:
            from transformers import T5EncoderModel
            config = self.t5_model.config
            fresh_encoder = T5EncoderModel(config).encoder
            self.t5_model.encoder.load_state_dict(fresh_encoder.state_dict())
            print("ABLATION: T5 encoder reinitialized with random weights")

        # === Freezing Strategy ===
        for param in self.chronos_wrapper.parameters():
            param.requires_grad = False

        if unfreeze_layers > 0:
            encoder_blocks = self.t5_model.encoder.block
            total_blocks = len(encoder_blocks)
            unfreeze_start = max(0, total_blocks - unfreeze_layers)

            for i in range(unfreeze_start, total_blocks):
                for param in encoder_blocks[i].parameters():
                    param.requires_grad = True

            for param in self.t5_model.encoder.final_layer_norm.parameters():
                param.requires_grad = True

            unfrozen = sum(p.numel() for p in self.chronos_wrapper.parameters() if p.requires_grad)
            frozen = sum(p.numel() for p in self.chronos_wrapper.parameters() if not p.requires_grad)
            print(f"Selective unfreeze: {unfreeze_layers}/{total_blocks} encoder blocks")
            print(f"  Unfrozen T5 params: {unfrozen:,}")
            print(f"  Frozen T5 params:   {frozen:,}")

            # Gradient checkpointing trades compute for VRAM — useful for larger batches
            if gradient_checkpointing:
                self.t5_model.encoder.gradient_checkpointing_enable()
                print("  Gradient checkpointing: ENABLED on T5 encoder")
        else:
            print("Chronos model fully frozen.")

        # Dimension of Chronos structure
        self.embed_dim = self.t5_model.config.d_model

        # === Temporal Pooling ===
        if pool_mode == "attention":
            self.attention_pool = AttentionPooling(self.embed_dim)
            print(f"Using attention pooling (learnable)")
        else:
            self.attention_pool = None
            print(f"Using mean pooling")

        # === Spatial Adapter ===
        if self.use_spatial:
            self.spatial_adapter = SpatialAdapter(
                input_dim=self.embed_dim,
                hidden_dim=gat_hidden_dim,
                heads=gat_heads,
                num_layers=gat_layers,
            )
            adapter_params = sum(p.numel() for p in self.spatial_adapter.parameters())
            print(f"Spatial adapter: {gat_layers}-layer GATv2 "
                  f"(hidden={gat_hidden_dim}, heads={gat_heads}, "
                  f"params={adapter_params:,})")

        # Prediction Head
        self.head = nn.Linear(self.embed_dim, prediction_length)

        total_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total_all = sum(p.numel() for p in self.parameters())
        print(f"Total params: {total_all:,} | Trainable: {total_trainable:,}")

    def train(self, mode=True):
        """Override train() to keep frozen T5 layers in eval mode."""
        super().train(mode)
        self.chronos_wrapper.eval()

        if self.unfreeze_layers > 0 and mode:
            encoder_blocks = self.t5_model.encoder.block
            total_blocks = len(encoder_blocks)
            unfreeze_start = max(0, total_blocks - self.unfreeze_layers)
            for i in range(unfreeze_start, total_blocks):
                encoder_blocks[i].train()
            self.t5_model.encoder.final_layer_norm.train()

        return self

    def _encode_temporal(self, batch_series):
        """
        Encode time series through Chronos T5 encoder.

        Args:
            batch_series: [B, N, L]
        Returns:
            node_embeddings: [B*N, D]
        """
        B, N, L = batch_series.shape
        context_tensor = batch_series.reshape(B * N, L)

        # Tokenize (Chronos tokenizer runs on CPU)
        input_ids, attention_mask, _scale = self.pipeline.tokenizer.context_input_transform(
            context_tensor.cpu()
        )
        input_ids = input_ids.to(self.t5_model.device)
        attention_mask = attention_mask.to(self.t5_model.device)

        # T5 Encoder forward
        if self.unfreeze_layers > 0:
            encoder_outputs = self.t5_model.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True
            )
        else:
            with torch.no_grad():
                encoder_outputs = self.t5_model.encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    return_dict=True
                )

        embeddings = encoder_outputs.last_hidden_state  # [B*N, SeqLen, D]

        # Temporal Pooling
        if self.pool_mode == "attention" and self.attention_pool is not None:
            node_embeddings = self.attention_pool(embeddings, attention_mask)
        else:
            node_embeddings = torch.mean(embeddings, dim=1)

        return node_embeddings

    @staticmethod
    def _make_batched_edge_index(edge_index, B, N):
        """
        Expand a single-graph edge_index to a batched graph for vectorized GAT.
        All B graphs share the same topology; we offset node IDs by i*N per graph.
        """
        E = edge_index.shape[1]
        ei_rep = edge_index.repeat(1, B)
        offsets = (torch.arange(B, device=edge_index.device) * N).repeat_interleave(E)
        return ei_rep + offsets.unsqueeze(0)  # [2, B*E]

    def forward(self, batch_series, edge_index):
        """
        Args:
            batch_series: Input time series [Batch, Num_Nodes, Context_Length]
            edge_index: Graph structure [2, Num_Edges]
        """
        B, N, L = batch_series.shape

        node_embeddings = self._encode_temporal(batch_series)  # [B*N, D]

        if self.use_spatial:
            edge_index_batched = self._make_batched_edge_index(edge_index, B, N)
            node_embeddings = self.spatial_adapter(node_embeddings, edge_index_batched)

        forecast = self.head(node_embeddings)
        forecast = forecast.view(B, N, self.prediction_length)
        return forecast

    def forward_with_attention(self, batch_series, edge_index):
        """
        Same as forward(), but also returns GAT attention weights as dense N×N matrices.
        Used for attention transfer Knowledge Distillation.

        Returns:
            forecast: [B, N, Horizon]
            attn_dense: [B, heads, N, N] dense attention matrix
        """
        B, N, L = batch_series.shape
        E = edge_index.shape[1]

        node_embeddings = self._encode_temporal(batch_series)  # [B*N, D]

        attn_dense = None
        if self.use_spatial:
            edge_index_batched = self._make_batched_edge_index(edge_index, B, N)

            node_embeddings, (attn_edge_index, alpha) = self.spatial_adapter(
                node_embeddings, edge_index_batched, return_attention=True
            )
            heads = alpha.shape[1]

            attn_dense = torch.zeros(B, heads, N, N, device=alpha.device)
            for b in range(B):
                s, e = b * E, (b + 1) * E
                src = attn_edge_index[0, s:e] - b * N
                dst = attn_edge_index[1, s:e] - b * N
                attn_dense[b, :, dst, src] = alpha[s:e].t()

        forecast = self.head(node_embeddings)
        forecast = forecast.view(B, N, self.prediction_length)
        return forecast, attn_dense
