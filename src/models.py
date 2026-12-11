import math
import numpy as np
import torch
import torch.nn as nn
from mamba_ssm import Mamba
from src.graph import SkeletonGraph
from src.stgcn import STGCNBlock
from src.stgcn import DecoupledSTGCNBlock
from src.frontend import HandTreeEncoder, HaMeRFrontEnd, TemporalResidual, VertexPooling, BODY_PARTS, face_parts, ChangePointLayer
from src.frontend import HandShapePrototypeEncoder, FaceRegionEncoder
from src.face_subsets import face_subset_for_vertex_count
from src.skeleton_encoders import build_stream_encoder, SKATE_BODY_PARTS, STREAM_ENCODERS
from src.skeleton_angles import skeleton_angle_features, ANGLE_FEATURE_DIM
from src.moryossef2026 import UNetRoPETemporalEncoder
from src.sign_cascade import (SignLevelDecoder, TEMPO_DIM, combine_with_frames, segment_targets,
                              soft_tempo_features, starts_from_labels, starts_from_logits)


class STGCN_MLP_Mamba(nn.Module):
    """
    ST-GCN + MLP Bridge + Mamba Architecture.
    Expands the flattened spatial graph using a Multi-Layer Perceptron (MLP) 
    before compressing it down to d_model for the Mamba sequence parser.
    """
    def __init__(self, num_vertices=65, in_channels=3, stgcn_channels=64, d_model=256, n_layers=4, num_classes=3, mlp_expansion_factor=4, dropout=0.2, hamer_dim=None, hamer_proj_dim=64, dinov2_dim=None, dinov2_proj_dim=128, mamba_d_state=16, mamba_d_conv=4, mamba_expand=2):
        super().__init__()
        graph = SkeletonGraph(num_vertices=num_vertices)
        A = graph.A
        self.stgcn_blocks = nn.Sequential(
            STGCNBlock(in_channels, stgcn_channels, A),
            STGCNBlock(stgcn_channels, stgcn_channels, A)
        )
        
        self.bridge_dim = num_vertices * stgcn_channels
        hidden_dim = d_model * mlp_expansion_factor

        # Optional separate HaMeR branch -- see STGCN_Mamba's comment for why this is
        # fused here (before the MLP bridge) rather than folded into the graph.
        self.hamer_dim = hamer_dim
        if hamer_dim is not None:
            self.hamer_encoder = nn.Sequential(
                nn.Linear(hamer_dim, hamer_proj_dim),
                nn.LayerNorm(hamer_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.bridge_dim += hamer_proj_dim

        # Optional separate DINOv2 branch: a self-supervised ViT embedding of the
        # hand crop itself (SHuBERT/SignMusketeers-style) -- an APPEARANCE feature,
        # not a geometric/kinematic one, so it's fused the same way as HaMeR (own
        # MLP branch, concatenated before the temporal backbone) but is a genuinely
        # different information source, combinable independently with HaMeR.
        self.dinov2_dim = dinov2_dim
        if dinov2_dim is not None:
            self.dinov2_encoder = nn.Sequential(
                nn.Linear(dinov2_dim, dinov2_proj_dim),
                nn.LayerNorm(dinov2_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.bridge_dim += dinov2_proj_dim
        
        # --- NEW: MLP Bridge ---
        self.feature_proj = nn.Sequential(
            nn.Linear(self.bridge_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout)
        )
        
        self.mamba_layers = nn.ModuleList([
            Mamba(d_model=d_model, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand) for _ in range(n_layers)
        ])
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x, hamer=None, dinov2=None):
        B, C, T, V = x.shape
        x = self.stgcn_blocks(x) 
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.view(B, T, -1) 

        if self.hamer_dim is not None:
            if hamer is None:
                raise ValueError("This model was built with hamer_dim set, but forward() "
                                  "was called without a `hamer` tensor.")
            hamer_feat = self.hamer_encoder(hamer.permute(0, 2, 1))  # (B, T, hamer_proj_dim)
            x = torch.cat([x, hamer_feat], dim=-1)

        if self.dinov2_dim is not None:
            if dinov2 is None:
                raise ValueError("This model was built with dinov2_dim set, but forward() "
                                  "was called without a `dinov2` tensor.")
            dinov2_feat = self.dinov2_encoder(dinov2.permute(0, 2, 1))  # (B, T, dinov2_proj_dim)
            x = torch.cat([x, dinov2_feat], dim=-1)
        
        x = self.feature_proj(x + 1e-5) 
        
        for layer in self.mamba_layers:
            x = layer(x)
            
        embeddings = x.permute(0, 2, 1) 
        logits = self.classifier(x)
        logits = logits.permute(0, 2, 1) 
        return logits, embeddings
    

# ==============================================================================
# TRANSFORMER UTILITIES
# ==============================================================================
class PositionalEncoding(nn.Module):
    """
    Injects information about the relative or absolute position of the tokens 
    in the sequence. Required for pure Transformers since they have no inherent 
    sense of time/order.
    """
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ x shape: (Batch, Sequence Length, d_model) """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ==============================================================================
# ARCHITECTURES
# ==============================================================================

class TransformerBaseline(nn.Module):
    """
    A pure Multi-Head Self-Attention model. 
    Flattens the spatial graph entirely and relies purely on standard Transformer 
    Encoders and Positional Encodings to map temporal dependencies.
    Also used for pure-HaMeR training (input (288, T, 1) -> 288 features/frame).

    Optional DINOv2 side branch (dinov2_dim): own Linear+LayerNorm projection,
    concatenated with the main per-frame features before the shared projection.
    """
    def __init__(self, in_channels, num_vertices, num_classes=3, d_model=256, n_layers=4, nhead=8,
                 dim_feedforward=1024, dropout=0.2, dinov2_dim=None, dinov2_proj_dim=128):
        super().__init__()
        
        self.feature_dim = in_channels * num_vertices

        self.dinov2_dim = dinov2_dim
        proj_in_dim = self.feature_dim
        if dinov2_dim is not None:
            self.dinov2_encoder = nn.Sequential(
                nn.Linear(dinov2_dim, dinov2_proj_dim),
                nn.LayerNorm(dinov2_proj_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            proj_in_dim += dinov2_proj_dim

        self.projection = nn.Sequential(
            nn.Linear(proj_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout, 
            batch_first=True 
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=n_layers)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x, dinov2=None):
        B, C, T, V = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, C * V) 

        if self.dinov2_dim is not None:
            if dinov2 is None:
                raise ValueError("This model was built with dinov2_dim set, but forward() "
                                 "was called without a `dinov2` tensor.")
            dinov2_feat = self.dinov2_encoder(dinov2.permute(0, 2, 1))  # (B, T, dinov2_proj_dim)
            x = torch.cat([x, dinov2_feat], dim=-1)

        features = self.projection(x + 1e-5) # Epsilon addition prevents NaN
        
        features = self.pos_encoder(features)
        
        # Raw, un-checkpointed Global Self-Attention
        embeddings = self.transformer_encoder(features) 
        
        logits = self.classifier(embeddings)            
        return logits.permute(0, 2, 1), embeddings.permute(0, 2, 1)


class STGCN_Transformer(nn.Module):
    """
    Hybrid Architecture: 
    Extracts isolated spatial kinetics using a Graph Convolutional Network, 
    then applies global temporal attention using a Transformer Encoder.
    """
    def __init__(self, in_channels, num_vertices, num_classes=3, stgcn_channels=64, d_model=256, n_layers=4, nhead=8, dim_feedforward=1024, dropout=0.2, hamer_dim=None, hamer_proj_dim=64, dinov2_dim=None, dinov2_proj_dim=128, stgcn_proj_dim=None, face_only=False):
        super().__init__()
        
        # face_only=True: input holds ONLY face vertices (dataset face_only mode)
        graph = SkeletonGraph(num_vertices=num_vertices, face_only=face_only)
        A = graph.A
        self.stgcn_blocks = nn.Sequential(
            STGCNBlock(in_channels, stgcn_channels, A),
            STGCNBlock(stgcn_channels, stgcn_channels, A)
        )

        # Optional graph-feature projection ("stream balancing"): without it, the
        # flattened ST-GCN output (num_vertices * stgcn_channels, e.g. 4160) is
        # concatenated directly with the much smaller HaMeR/DINOv2 branches, so it
        # dominates the shared projection simply by having far more dimensions.
        # With stgcn_proj_dim set, the graph features get their own branch
        # (Linear -> LayerNorm -> GELU -> Dropout, same design as the HaMeR branch)
        # down to stgcn_proj_dim before the concatenation. None = original behaviour
        # (keeps old checkpoints loadable).
        self.stgcn_proj_dim = stgcn_proj_dim
        if stgcn_proj_dim is not None:
            self.stgcn_proj = nn.Sequential(
                nn.Linear(num_vertices * stgcn_channels, stgcn_proj_dim),
                nn.LayerNorm(stgcn_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.bridge_dim = stgcn_proj_dim
        else:
            self.bridge_dim = num_vertices * stgcn_channels

        # Optional separate HaMeR branch -- see STGCN_Mamba's comment for why this is
        # fused here (before feature_proj) rather than folded into the graph.
        self.hamer_dim = hamer_dim
        if hamer_dim is not None:
            self.hamer_encoder = nn.Sequential(
                nn.Linear(hamer_dim, hamer_proj_dim),
                nn.LayerNorm(hamer_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.bridge_dim += hamer_proj_dim

        # Optional separate DINOv2 branch: a self-supervised ViT embedding of the
        # hand crop itself (SHuBERT/SignMusketeers-style) -- an APPEARANCE feature,
        # not a geometric/kinematic one, so it's fused the same way as HaMeR (own
        # MLP branch, concatenated before the temporal backbone) but is a genuinely
        # different information source, combinable independently with HaMeR.
        self.dinov2_dim = dinov2_dim
        if dinov2_dim is not None:
            self.dinov2_encoder = nn.Sequential(
                nn.Linear(dinov2_dim, dinov2_proj_dim),
                nn.LayerNorm(dinov2_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.bridge_dim += dinov2_proj_dim

        self.feature_proj = nn.Sequential(
            nn.Linear(self.bridge_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout, 
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=n_layers)
        
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x, hamer=None, dinov2=None):
        B, C, T, V = x.shape
        
        x = self.stgcn_blocks(x) 
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.view(B, T, -1)
        if self.stgcn_proj_dim is not None:
            x = self.stgcn_proj(x)  # (B, T, stgcn_proj_dim)

        if self.hamer_dim is not None:
            if hamer is None:
                raise ValueError("This model was built with hamer_dim set, but forward() "
                                  "was called without a `hamer` tensor.")
            hamer_feat = self.hamer_encoder(hamer.permute(0, 2, 1))  # (B, T, hamer_proj_dim)
            x = torch.cat([x, hamer_feat], dim=-1)

        if self.dinov2_dim is not None:
            if dinov2 is None:
                raise ValueError("This model was built with dinov2_dim set, but forward() "
                                  "was called without a `dinov2` tensor.")
            dinov2_feat = self.dinov2_encoder(dinov2.permute(0, 2, 1))  # (B, T, dinov2_proj_dim)
            x = torch.cat([x, dinov2_feat], dim=-1)

        features = self.feature_proj(x + 1e-5) 
        
        features = self.pos_encoder(features)
        
        # Raw, un-checkpointed Global Self-Attention
        embeddings = self.transformer_encoder(features)
        
        logits = self.classifier(embeddings)
        return logits.permute(0, 2, 1), embeddings.permute(0, 2, 1)


class STGCN_Mamba(nn.Module):
    def __init__(self, num_vertices=65, in_channels=3, stgcn_channels=64, d_model=256, n_layers=4, num_classes=3, hamer_dim=None, hamer_proj_dim=64, dinov2_dim=None, dinov2_proj_dim=128, mamba_d_state=16, mamba_d_conv=4, mamba_expand=2):
        super().__init__()
        graph = SkeletonGraph(num_vertices=num_vertices)
        A = graph.A
        self.stgcn_blocks = nn.Sequential(
            STGCNBlock(in_channels, stgcn_channels, A),
            STGCNBlock(stgcn_channels, stgcn_channels, A)
        )
        self.bridge_dim = num_vertices * stgcn_channels

        # Optional separate HaMeR branch (2025 Hands-On paper's design: HaMeR gets its
        # own MLP, fused with the graph-based stream BEFORE the shared temporal
        # backbone -- not folded into the per-vertex graph itself, since HaMeR's MANO
        # rotation parameters aren't per-vertex 3D coordinates the graph conv expects).
        self.hamer_dim = hamer_dim
        if hamer_dim is not None:
            self.hamer_encoder = nn.Sequential(
                nn.Linear(hamer_dim, hamer_proj_dim),
                nn.LayerNorm(hamer_proj_dim),
                nn.GELU(),
                nn.Dropout(0.1)
            )
            self.bridge_dim += hamer_proj_dim

        # Optional separate DINOv2 branch: a self-supervised ViT embedding of the
        # hand crop itself (SHuBERT/SignMusketeers-style) -- an APPEARANCE feature,
        # not a geometric/kinematic one, so it's fused the same way as HaMeR (own
        # MLP branch, concatenated before the temporal backbone) but is a genuinely
        # different information source, combinable independently with HaMeR.
        self.dinov2_dim = dinov2_dim
        if dinov2_dim is not None:
            self.dinov2_encoder = nn.Sequential(
                nn.Linear(dinov2_dim, dinov2_proj_dim),
                nn.LayerNorm(dinov2_proj_dim),
                nn.GELU(),
                nn.Dropout(0.1)
            )
            self.bridge_dim += dinov2_proj_dim

        self.feature_proj = nn.Sequential(
            nn.Linear(self.bridge_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.1) 
        )
        self.mamba_layers = nn.ModuleList([
            Mamba(d_model=d_model, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand) for _ in range(n_layers)
        ])
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x, hamer=None, dinov2=None):
        B, C, T, V = x.shape
        x = self.stgcn_blocks(x) 
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.view(B, T, -1) 

        if self.hamer_dim is not None:
            if hamer is None:
                raise ValueError("This model was built with hamer_dim set, but forward() "
                                  "was called without a `hamer` tensor.")
            hamer_feat = self.hamer_encoder(hamer.permute(0, 2, 1))  # (B, T, hamer_proj_dim)
            x = torch.cat([x, hamer_feat], dim=-1)

        if self.dinov2_dim is not None:
            if dinov2 is None:
                raise ValueError("This model was built with dinov2_dim set, but forward() "
                                  "was called without a `dinov2` tensor.")
            dinov2_feat = self.dinov2_encoder(dinov2.permute(0, 2, 1))  # (B, T, dinov2_proj_dim)
            x = torch.cat([x, dinov2_feat], dim=-1)

        x = self.feature_proj(x + 1e-5) 
        
        # Raw, sequential state-space memory calculation
        for layer in self.mamba_layers:
            x = layer(x)
            
        embeddings = x.permute(0, 2, 1) 
        logits = self.classifier(x)
        logits = logits.permute(0, 2, 1) 
        return logits, embeddings


class Decoupled_STGCN_Mamba(nn.Module):
    def __init__(self, num_vertices=65, in_channels=3, stgcn_channels=64, d_model=256, n_layers=4, num_classes=3, hamer_dim=None, hamer_proj_dim=64, dinov2_dim=None, dinov2_proj_dim=128, mamba_d_state=16, mamba_d_conv=4, mamba_expand=2):
        super().__init__()
        self.stgcn_blocks = nn.Sequential(
            DecoupledSTGCNBlock(in_channels, stgcn_channels, num_vertices=num_vertices),
            DecoupledSTGCNBlock(stgcn_channels, stgcn_channels, num_vertices=num_vertices)
        )
        self.bridge_dim = num_vertices * stgcn_channels

        # Optional separate HaMeR branch -- see STGCN_Mamba's comment for why this is
        # fused here (before feature_proj) rather than folded into the graph.
        self.hamer_dim = hamer_dim
        if hamer_dim is not None:
            self.hamer_encoder = nn.Sequential(
                nn.Linear(hamer_dim, hamer_proj_dim),
                nn.LayerNorm(hamer_proj_dim),
                nn.GELU(),
                nn.Dropout(0.1)
            )
            self.bridge_dim += hamer_proj_dim

        # Optional separate DINOv2 branch: a self-supervised ViT embedding of the
        # hand crop itself (SHuBERT/SignMusketeers-style) -- an APPEARANCE feature,
        # not a geometric/kinematic one, so it's fused the same way as HaMeR (own
        # MLP branch, concatenated before the temporal backbone) but is a genuinely
        # different information source, combinable independently with HaMeR.
        self.dinov2_dim = dinov2_dim
        if dinov2_dim is not None:
            self.dinov2_encoder = nn.Sequential(
                nn.Linear(dinov2_dim, dinov2_proj_dim),
                nn.LayerNorm(dinov2_proj_dim),
                nn.GELU(),
                nn.Dropout(0.1)
            )
            self.bridge_dim += dinov2_proj_dim

        self.feature_proj = nn.Sequential(
            nn.Linear(self.bridge_dim, d_model),
            nn.LayerNorm(d_model), 
            nn.GELU(),
            nn.Dropout(0.1)
        )
        self.mamba_layers = nn.ModuleList([
            Mamba(d_model=d_model, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand) for _ in range(n_layers)
        ])
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x, hamer=None, dinov2=None):
        x = self.stgcn_blocks(x) 
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.view(x.size(0), x.size(1), -1) 

        if self.hamer_dim is not None:
            if hamer is None:
                raise ValueError("This model was built with hamer_dim set, but forward() "
                                  "was called without a `hamer` tensor.")
            hamer_feat = self.hamer_encoder(hamer.permute(0, 2, 1))  # (B, T, hamer_proj_dim)
            x = torch.cat([x, hamer_feat], dim=-1)

        if self.dinov2_dim is not None:
            if dinov2 is None:
                raise ValueError("This model was built with dinov2_dim set, but forward() "
                                  "was called without a `dinov2` tensor.")
            dinov2_feat = self.dinov2_encoder(dinov2.permute(0, 2, 1))  # (B, T, dinov2_proj_dim)
            x = torch.cat([x, dinov2_feat], dim=-1)

        x = self.feature_proj(x + 1e-5)
        
        embeddings = x
        for layer in self.mamba_layers:
            embeddings = layer(embeddings)
            
        logits = self.classifier(embeddings)
        return logits.permute(0, 2, 1), embeddings.permute(0, 2, 1)


class STGCN_BiMamba(nn.Module):
    def __init__(self, num_vertices=65, in_channels=3, stgcn_channels=64, d_model=256, n_layers=4, num_classes=3, hamer_dim=None, hamer_proj_dim=64, dinov2_dim=None, dinov2_proj_dim=128, mamba_d_state=16, mamba_d_conv=4, mamba_expand=2):
        super().__init__()
        graph = SkeletonGraph(num_vertices=num_vertices)
        A = graph.A
        self.stgcn_blocks = nn.Sequential(
            STGCNBlock(in_channels, stgcn_channels, A),
            STGCNBlock(stgcn_channels, stgcn_channels, A)
        )
        self.bridge_dim = num_vertices * stgcn_channels

        # Optional separate HaMeR branch -- see STGCN_Mamba's comment for why this is
        # fused here (before feature_proj) rather than folded into the graph.
        self.hamer_dim = hamer_dim
        if hamer_dim is not None:
            self.hamer_encoder = nn.Sequential(
                nn.Linear(hamer_dim, hamer_proj_dim),
                nn.LayerNorm(hamer_proj_dim),
                nn.GELU(),
                nn.Dropout(0.1)
            )
            self.bridge_dim += hamer_proj_dim

        # Optional separate DINOv2 branch: a self-supervised ViT embedding of the
        # hand crop itself (SHuBERT/SignMusketeers-style) -- an APPEARANCE feature,
        # not a geometric/kinematic one, so it's fused the same way as HaMeR (own
        # MLP branch, concatenated before the temporal backbone) but is a genuinely
        # different information source, combinable independently with HaMeR.
        self.dinov2_dim = dinov2_dim
        if dinov2_dim is not None:
            self.dinov2_encoder = nn.Sequential(
                nn.Linear(dinov2_dim, dinov2_proj_dim),
                nn.LayerNorm(dinov2_proj_dim),
                nn.GELU(),
                nn.Dropout(0.1)
            )
            self.bridge_dim += dinov2_proj_dim

        self.feature_proj = nn.Sequential(
            nn.Linear(self.bridge_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        self.mamba_fwd = nn.ModuleList([
            Mamba(d_model=d_model, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand) for _ in range(n_layers)
        ])
        self.mamba_bwd = nn.ModuleList([
            Mamba(d_model=d_model, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand) for _ in range(n_layers)
        ])
        self.classifier = nn.Linear(d_model * 2, num_classes)

    def forward(self, x, hamer=None, dinov2=None):
        x = self.stgcn_blocks(x) 
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.view(x.size(0), x.size(1), -1) 

        if self.hamer_dim is not None:
            if hamer is None:
                raise ValueError("This model was built with hamer_dim set, but forward() "
                                  "was called without a `hamer` tensor.")
            hamer_feat = self.hamer_encoder(hamer.permute(0, 2, 1))  # (B, T, hamer_proj_dim)
            x = torch.cat([x, hamer_feat], dim=-1)

        if self.dinov2_dim is not None:
            if dinov2 is None:
                raise ValueError("This model was built with dinov2_dim set, but forward() "
                                  "was called without a `dinov2` tensor.")
            dinov2_feat = self.dinov2_encoder(dinov2.permute(0, 2, 1))  # (B, T, dinov2_proj_dim)
            x = torch.cat([x, dinov2_feat], dim=-1)

        x = self.feature_proj(x + 1e-5)
        
        fwd_emb = x
        bwd_emb = torch.flip(x, dims=[1]) 
        
        for fwd_layer, bwd_layer in zip(self.mamba_fwd, self.mamba_bwd):
            fwd_emb = fwd_layer(fwd_emb)
            bwd_emb = bwd_layer(bwd_emb)
            
        bwd_emb = torch.flip(bwd_emb, dims=[1])
        embeddings = torch.cat([fwd_emb, bwd_emb], dim=-1)
        
        logits = self.classifier(embeddings)
        return logits.permute(0, 2, 1), embeddings.permute(0, 2, 1)


class STGCN_BiLSTM(nn.Module):
    def __init__(self, num_vertices=65, in_channels=3, stgcn_channels=64, d_model=256, n_layers=4, num_classes=3, dropout=0.2, hamer_dim=None, hamer_proj_dim=64, dinov2_dim=None, dinov2_proj_dim=128, stgcn_proj_dim=None, face_only=False):
        super(STGCN_BiLSTM, self).__init__()
        graph = SkeletonGraph(num_vertices=num_vertices, face_only=face_only)  # face_only: face vertices only
        A = graph.A
        self.stgcn_blocks = nn.Sequential(
            STGCNBlock(in_channels, stgcn_channels, A),
            STGCNBlock(stgcn_channels, stgcn_channels, A)
        )
        # Optional graph-feature projection ("stream balancing"): without it, the
        # flattened ST-GCN output (num_vertices * stgcn_channels, e.g. 4160) is
        # concatenated directly with the much smaller HaMeR/DINOv2 branches, so it
        # dominates the shared projection simply by having far more dimensions.
        # With stgcn_proj_dim set, the graph features get their own branch
        # (Linear -> LayerNorm -> GELU -> Dropout, same design as the HaMeR branch)
        # down to stgcn_proj_dim before the concatenation. None = original behaviour
        # (keeps old checkpoints loadable).
        self.stgcn_proj_dim = stgcn_proj_dim
        if stgcn_proj_dim is not None:
            self.stgcn_proj = nn.Sequential(
                nn.Linear(num_vertices * stgcn_channels, stgcn_proj_dim),
                nn.LayerNorm(stgcn_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.bridge_dim = stgcn_proj_dim
        else:
            self.bridge_dim = num_vertices * stgcn_channels

        # Optional separate HaMeR branch -- see STGCN_Mamba's comment for why this is
        # fused here (before the LSTM) rather than folded into the graph.
        self.hamer_dim = hamer_dim
        if hamer_dim is not None:
            self.hamer_encoder = nn.Sequential(
                nn.Linear(hamer_dim, hamer_proj_dim),
                nn.LayerNorm(hamer_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.bridge_dim += hamer_proj_dim

        # Optional separate DINOv2 branch: a self-supervised ViT embedding of the
        # hand crop itself (SHuBERT/SignMusketeers-style) -- an APPEARANCE feature,
        # not a geometric/kinematic one, so it's fused the same way as HaMeR (own
        # MLP branch, concatenated before the temporal backbone) but is a genuinely
        # different information source, combinable independently with HaMeR.
        self.dinov2_dim = dinov2_dim
        if dinov2_dim is not None:
            self.dinov2_encoder = nn.Sequential(
                nn.Linear(dinov2_dim, dinov2_proj_dim),
                nn.LayerNorm(dinov2_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.bridge_dim += dinov2_proj_dim

        # Matches the 2023 paper's exact spec: "flattened and projected into a
        # standard dimension (256), then fed through an LSTM encoder" -- project
        # to d_model, NOT d_model*2 (that was doubling the LSTM's actual input
        # size relative to what the paper describes and what their own
        # hyperparameter sweep found optimal for this hidden size).
        self.projection = nn.Sequential(
            nn.Linear(self.bridge_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
            bidirectional=True
        )
        self.classifier = nn.Linear(d_model * 2, num_classes)

    def forward(self, x, hamer=None, dinov2=None):
        B, C, T, V = x.shape
        x = self.stgcn_blocks(x) 
        x = x.permute(0, 2, 3, 1).contiguous() 
        x = x.view(B, T, -1)
        if self.stgcn_proj_dim is not None:
            x = self.stgcn_proj(x)  # (B, T, stgcn_proj_dim)

        if self.hamer_dim is not None:
            if hamer is None:
                raise ValueError("This model was built with hamer_dim set, but forward() "
                                  "was called without a `hamer` tensor.")
            hamer_feat = self.hamer_encoder(hamer.permute(0, 2, 1))  # (B, T, hamer_proj_dim)
            x = torch.cat([x, hamer_feat], dim=-1)

        if self.dinov2_dim is not None:
            if dinov2 is None:
                raise ValueError("This model was built with dinov2_dim set, but forward() "
                                  "was called without a `dinov2` tensor.")
            dinov2_feat = self.dinov2_encoder(dinov2.permute(0, 2, 1))  # (B, T, dinov2_proj_dim)
            x = torch.cat([x, dinov2_feat], dim=-1)

        features = self.projection(x + 1e-5)      
        lstm_out, _ = self.lstm(features)      
        logits = self.classifier(lstm_out)     
        return logits.permute(0, 2, 1), lstm_out.permute(0, 2, 1)


class BiLSTM_Baseline(nn.Module):
    """
    Graph-free BiLSTM baseline. Flattens (C, V) per frame and runs a BiLSTM.
    Also used for pure-HaMeR training (input (288, T, 1) -> 288 features/frame).

    Optional DINOv2 side branch (dinov2_dim): DINOv2 hand-crop embeddings get their
    own Linear+LayerNorm projection (to dinov2_proj_dim) and are concatenated with the
    main per-frame features BEFORE the shared projection -- same fusion design as the
    graph models' DINOv2 branch, so a large unnormalized appearance vector can't
    dominate the smaller main input.
    """
    def __init__(self, in_channels, num_vertices, num_classes=3, d_model=256, n_layers=4, dropout=0.2,
                 dinov2_dim=None, dinov2_proj_dim=128):
        super(BiLSTM_Baseline, self).__init__()
        self.feature_dim = in_channels * num_vertices

        self.dinov2_dim = dinov2_dim
        proj_in_dim = self.feature_dim
        if dinov2_dim is not None:
            self.dinov2_encoder = nn.Sequential(
                nn.Linear(dinov2_dim, dinov2_proj_dim),
                nn.LayerNorm(dinov2_proj_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            proj_in_dim += dinov2_proj_dim

        # Matches the 2023 paper's spec: project to d_model (256), not d_model*2 --
        # see STGCN_BiLSTM's comment for the full reasoning.
        self.projection = nn.Sequential(
            nn.Linear(proj_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
            bidirectional=True
        )
        self.classifier = nn.Linear(d_model * 2, num_classes)

    def forward(self, x, dinov2=None):
        B, C, T, V = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, C * V)

        if self.dinov2_dim is not None:
            if dinov2 is None:
                raise ValueError("This model was built with dinov2_dim set, but forward() "
                                 "was called without a `dinov2` tensor.")
            dinov2_feat = self.dinov2_encoder(dinov2.permute(0, 2, 1))  # (B, T, dinov2_proj_dim)
            x = torch.cat([x, dinov2_feat], dim=-1)

        features = self.projection(x + 1e-5)
        lstm_out, _ = self.lstm(features)
        logits = self.classifier(lstm_out)
        return logits.permute(0, 2, 1), lstm_out.permute(0, 2, 1)


class PureMambaBaseline(nn.Module):
    def __init__(self, in_channels, num_vertices, num_classes=3, d_model=256, n_layers=4, dropout=0.2, mamba_d_state=16, mamba_d_conv=4, mamba_expand=2):
        super().__init__()
        self.feature_dim = in_channels * num_vertices
        self.projection = nn.Sequential(
            nn.Linear(self.feature_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.mamba_layers = nn.ModuleList([
            Mamba(d_model=d_model, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand) for _ in range(n_layers)
        ])
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x):
        B, C, T, V = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, C * V)
        features = self.projection(x + 1e-5)
        
        embeddings = features
        for layer in self.mamba_layers:
            embeddings = layer(embeddings)
            
        logits = self.classifier(embeddings)
        return logits.permute(0, 2, 1), embeddings.permute(0, 2, 1)


class BiMambaBaseline(nn.Module):
    def __init__(self, in_channels, num_vertices, num_classes=3, d_model=256, n_layers=4, dropout=0.2, mamba_d_state=16, mamba_d_conv=4, mamba_expand=2):
        super().__init__()
        self.feature_dim = in_channels * num_vertices
        self.projection = nn.Sequential(
            nn.Linear(self.feature_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.fwd_mamba = nn.ModuleList([
            Mamba(d_model=d_model, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand) for _ in range(n_layers)
        ])
        self.bwd_mamba = nn.ModuleList([
            Mamba(d_model=d_model, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand) for _ in range(n_layers)
        ])
        self.fusion = nn.Linear(d_model * 2, d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x):
        B, C, T, V = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, C * V)
        features = self.projection(x + 1e-5) 
        
        fwd_emb = features
        bwd_emb = torch.flip(features, dims=[1])
        
        for fwd_layer, bwd_layer in zip(self.fwd_mamba, self.bwd_mamba):
            fwd_emb = fwd_layer(fwd_emb)
            bwd_emb = bwd_layer(bwd_emb)
            
        bwd_emb = torch.flip(bwd_emb, dims=[1])
        combined = torch.cat([fwd_emb, bwd_emb], dim=-1)
        
        embeddings = self.fusion(combined)
        logits = self.classifier(embeddings)
        
        return logits.permute(0, 2, 1), embeddings.permute(0, 2, 1)

class Latent_STGCN_Mamba(nn.Module):
    """
    Discriminative adaptation of 'Sign-Mamba' Latent Space Extractor.
    Compresses the spatial graph into a dense continuous latent space, 
    uses a dedicated Mamba block to extract temporal latent dynamics, 
    then up-projects to the main sequence modeler.
    """
    def __init__(self, num_vertices=65, in_channels=3, stgcn_channels=64, latent_dim=128, d_model=256, n_layers=4, num_classes=3, dropout=0.2, hamer_dim=None, hamer_proj_dim=64, dinov2_dim=None, dinov2_proj_dim=128, mamba_d_state=16, mamba_d_conv=4, mamba_expand=2):
        super().__init__()
        # 1. Spatial Graph Encoder
        graph = SkeletonGraph(num_vertices=num_vertices)
        A = graph.A
        self.stgcn_blocks = nn.Sequential(
            STGCNBlock(in_channels, stgcn_channels, A),
            STGCNBlock(stgcn_channels, stgcn_channels, A)
        )
        
        flat_dim = num_vertices * stgcn_channels

        # Optional separate HaMeR branch -- see STGCN_Mamba's comment for why this is
        # fused here (before the latent bottleneck) rather than folded into the graph.
        self.hamer_dim = hamer_dim
        if hamer_dim is not None:
            self.hamer_encoder = nn.Sequential(
                nn.Linear(hamer_dim, hamer_proj_dim),
                nn.LayerNorm(hamer_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            flat_dim += hamer_proj_dim

        # Optional separate DINOv2 branch: a self-supervised ViT embedding of the
        # hand crop itself (SHuBERT/SignMusketeers-style) -- an APPEARANCE feature,
        # not a geometric/kinematic one, so it's fused the same way as HaMeR (own
        # MLP branch, concatenated before the temporal backbone) but is a genuinely
        # different information source, combinable independently with HaMeR.
        self.dinov2_dim = dinov2_dim
        if dinov2_dim is not None:
            self.dinov2_encoder = nn.Sequential(
                nn.Linear(dinov2_dim, dinov2_proj_dim),
                nn.LayerNorm(dinov2_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            flat_dim += dinov2_proj_dim
        
        # 2. Continuous Latent Space Bottleneck (Encoder)
        self.latent_encoder = nn.Sequential(
            nn.Linear(flat_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # 3. Latent Mamba Extractor (Smooths the latent space dynamically)
        self.latent_mamba = Mamba(d_model=latent_dim, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand)
        
        # 4. Up-Projection to Main Sequence Dimension
        self.latent_to_main = nn.Sequential(
            nn.Linear(latent_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU()
        )
        
        # 5. Main Temporal Sequence Modeler (BiMamba Backend)
        self.fwd_mamba = nn.ModuleList([
            Mamba(d_model=d_model, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand) for _ in range(n_layers)
        ])
        self.bwd_mamba = nn.ModuleList([
            Mamba(d_model=d_model, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand) for _ in range(n_layers)
        ])
        
        self.fusion = nn.Linear(d_model * 2, d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x, hamer=None, dinov2=None):
        B, C, T, V = x.shape
        
        # Spatial Graph Processing
        x = self.stgcn_blocks(x)                   # (B, 64, T, 65)
        x = x.permute(0, 2, 1, 3).reshape(B, T, -1) # Flatten to (B, T, 4160)

        if self.hamer_dim is not None:
            if hamer is None:
                raise ValueError("This model was built with hamer_dim set, but forward() "
                                  "was called without a `hamer` tensor.")
            hamer_feat = self.hamer_encoder(hamer.permute(0, 2, 1))  # (B, T, hamer_proj_dim)
            x = torch.cat([x, hamer_feat], dim=-1)

        if self.dinov2_dim is not None:
            if dinov2 is None:
                raise ValueError("This model was built with dinov2_dim set, but forward() "
                                  "was called without a `dinov2` tensor.")
            dinov2_feat = self.dinov2_encoder(dinov2.permute(0, 2, 1))  # (B, T, dinov2_proj_dim)
            x = torch.cat([x, dinov2_feat], dim=-1)
        
        # Transform into Latent Space
        z = self.latent_encoder(x)                 # (B, T, 128)
        
        # Extract Temporal Latent Dynamics (with residual connection)
        z_smooth = self.latent_mamba(z) + z        # (B, T, 128)
        
        # Project to Deep Sequence Modeler
        features = self.latent_to_main(z_smooth)   # (B, T, 256)
        
        fwd_emb = features
        bwd_emb = torch.flip(features, dims=[1])
        
        for f_layer, b_layer in zip(self.fwd_mamba, self.bwd_mamba):
            fwd_emb = f_layer(fwd_emb)
            bwd_emb = b_layer(bwd_emb)
            
        bwd_emb = torch.flip(bwd_emb, dims=[1])
        merged = torch.cat([fwd_emb, bwd_emb], dim=-1)
        fused = self.fusion(merged)
        
        logits = self.classifier(fused)
        
        # Return Logits -> (B, Classes, T) and final embeddings -> (B, T, d_model)
        return logits.permute(0, 2, 1), fused

    # ==============================================================================
# 🧩 MODERN SPATIAL EXTRACTOR BLOCKS
# ==============================================================================

class CTRGCNBlock(nn.Module):
    """
    Channel-wise Topology Refinement Graph Convolution.
    Learns a dynamic adjacency matrix specific to each feature channel.
    """
    def __init__(self, in_channels, out_channels, A):
        super().__init__()
        self.V = A.shape[-1]
        self.A = nn.Parameter(torch.tensor(A, dtype=torch.float32) + 1e-6)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1)
        self.conv2 = nn.Conv2d(in_channels, out_channels, 1)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.GELU()

    def forward(self, x):
        B, C, T, V = x.shape
        
        # 1. Base Physical Graph
        x_base = torch.einsum('bctv,vw->bctw', x, self.A)
        x_base = self.conv1(x_base)

        # 2. Dynamic Channel-Wise Topology
        x1 = self.conv1(x).mean(dim=2)  # (B, Cout, V)
        x2 = self.conv2(x).mean(dim=2)  # (B, Cout, V)
        dynamic_A = torch.einsum('bcv,bcw->bcvw', x1, x2)
        dynamic_A = torch.softmax(dynamic_A, dim=-1)
        x_dyn = torch.einsum('bctv,bcvw->bctw', self.conv2(x), dynamic_A)

        # 3. Fusion
        out = self.bn(x_base + self.alpha * x_dyn)
        return self.relu(out)


class InfoGCNBlock(nn.Module):
    """
    InfoGCN: Multi-Scale Attention Topology.
    Learns an additive attention-based structural prior.
    """
    def __init__(self, in_channels, out_channels, A):
        super().__init__()
        self.V = A.shape[-1]
        self.A = nn.Parameter(torch.tensor(A, dtype=torch.float32))
        self.spatial_attention = nn.Parameter(torch.ones(self.V, self.V) / self.V)
        self.conv = nn.Conv2d(in_channels, out_channels, 1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.GELU()

    def forward(self, x):
        # Combines the fixed physical bones with data-driven spatial attention
        A_dynamic = self.A + self.spatial_attention
        x_gcn = torch.einsum('bctv,vw->bctw', x, A_dynamic)
        return self.relu(self.bn(self.conv(x_gcn)))


class ShiftGCNBlock(nn.Module):
    """
    ShiftGCN: Eliminates the adjacency matrix entirely.
    Uses receptive field shifting (via 1D Conv) across the spatial dimension.
    """
    def __init__(self, in_channels, out_channels, num_vertices):
        super().__init__()
        # Groups=in_channels mathematically forces a perfect spatial shift
        self.shift = nn.Conv1d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels)
        self.conv = nn.Conv2d(in_channels, out_channels, 1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.GELU()

    def forward(self, x):
        B, C, T, V = x.shape
        x_shift = x.permute(0, 2, 1, 3).reshape(B*T, C, V)
        x_shift = self.shift(x_shift)
        x_shift = x_shift.reshape(B, T, C, V).permute(0, 2, 1, 3)
        return self.relu(self.bn(self.conv(x_shift)))


class SpatialTransformerBlock(nn.Module):
    """
    Treats vertices as tokens and computes global Self-Attention across the body.
    """
    def __init__(self, in_channels, out_channels, num_vertices, heads=4):
        super().__init__()
        self.proj = nn.Linear(in_channels, out_channels)
        self.pos_emb = nn.Parameter(torch.randn(1, num_vertices, out_channels))
        encoder_layer = nn.TransformerEncoderLayer(d_model=out_channels, nhead=heads, dim_feedforward=out_channels*2, batch_first=True, dropout=0.1)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

    def forward(self, x):
        B, C, T, V = x.shape
        x = x.permute(0, 2, 3, 1)  # (B, T, V, C)
        x = self.proj(x) + self.pos_emb
        
        # Merge Batch and Time to process each frame's spatial graph independently
        x = x.reshape(B*T, V, -1)
        x = self.transformer(x)
        
        # Return to standard shape
        x = x.reshape(B, T, V, -1).permute(0, 3, 1, 2)  # (B, Cout, T, V)
        return x


# ==============================================================================
# 🚀 MAMBA MODEL WRAPPERS
# ==============================================================================
class Base_Latent_Mamba_Wrapper(nn.Module):
    """
    Base shell for all the models to compress the spatial topology into Mamba.
    """
    def __init__(self, num_vertices, stgcn_channels, latent_dim, d_model, n_layers, num_classes, dropout, hamer_dim=None, hamer_proj_dim=64, dinov2_dim=None, dinov2_proj_dim=128, mamba_d_state=16, mamba_d_conv=4, mamba_expand=2):
        super().__init__()
        flat_dim = stgcn_channels * num_vertices

        # Optional separate HaMeR branch -- see STGCN_Mamba's comment for why this is
        # fused here (before the latent bottleneck) rather than folded into the graph.
        self.hamer_dim = hamer_dim
        if hamer_dim is not None:
            self.hamer_encoder = nn.Sequential(
                nn.Linear(hamer_dim, hamer_proj_dim),
                nn.LayerNorm(hamer_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            flat_dim += hamer_proj_dim

        # Optional separate DINOv2 branch: a self-supervised ViT embedding of the
        # hand crop itself (SHuBERT/SignMusketeers-style) -- an APPEARANCE feature,
        # not a geometric/kinematic one, so it's fused the same way as HaMeR (own
        # MLP branch, concatenated before the temporal backbone) but is a genuinely
        # different information source, combinable independently with HaMeR.
        self.dinov2_dim = dinov2_dim
        if dinov2_dim is not None:
            self.dinov2_encoder = nn.Sequential(
                nn.Linear(dinov2_dim, dinov2_proj_dim),
                nn.LayerNorm(dinov2_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            flat_dim += dinov2_proj_dim

        self.latent_encoder = nn.Sequential(
            nn.Linear(flat_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.latent_mamba = Mamba(d_model=latent_dim, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand)
        self.latent_to_main = nn.Sequential(
            nn.Linear(latent_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU()
        )
        self.fwd_mamba = nn.ModuleList([Mamba(d_model=d_model, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand) for _ in range(n_layers)])
        self.bwd_mamba = nn.ModuleList([Mamba(d_model=d_model, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand) for _ in range(n_layers)])
        self.fusion = nn.Linear(d_model * 2, d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x, hamer=None, dinov2=None):
        B, C, T, V = x.shape
        # Spatial Processing (To be defined by subclasses)
        x = self.spatial_blocks(x)
        x = x.permute(0, 2, 1, 3).reshape(B, T, -1)

        if self.hamer_dim is not None:
            if hamer is None:
                raise ValueError("This model was built with hamer_dim set, but forward() "
                                  "was called without a `hamer` tensor.")
            hamer_feat = self.hamer_encoder(hamer.permute(0, 2, 1))  # (B, T, hamer_proj_dim)
            x = torch.cat([x, hamer_feat], dim=-1)

        if self.dinov2_dim is not None:
            if dinov2 is None:
                raise ValueError("This model was built with dinov2_dim set, but forward() "
                                  "was called without a `dinov2` tensor.")
            dinov2_feat = self.dinov2_encoder(dinov2.permute(0, 2, 1))  # (B, T, dinov2_proj_dim)
            x = torch.cat([x, dinov2_feat], dim=-1)
        
        z = self.latent_encoder(x)
        z_smooth = self.latent_mamba(z) + z
        features = self.latent_to_main(z_smooth)
        
        fwd_emb = features
        bwd_emb = torch.flip(features, dims=[1])
        
        for f_layer, b_layer in zip(self.fwd_mamba, self.bwd_mamba):
            fwd_emb = f_layer(fwd_emb)
            bwd_emb = b_layer(bwd_emb)
            
        bwd_emb = torch.flip(bwd_emb, dims=[1])
        fused = self.fusion(torch.cat([fwd_emb, bwd_emb], dim=-1))
        return self.classifier(fused).permute(0, 2, 1), fused


class CTRGCN_Mamba(Base_Latent_Mamba_Wrapper):
    def __init__(self, num_vertices=65, in_channels=5, stgcn_channels=64, latent_dim=128, d_model=256, n_layers=4, num_classes=3, dropout=0.2, hamer_dim=None, hamer_proj_dim=64, dinov2_dim=None, dinov2_proj_dim=128, mamba_d_state=16, mamba_d_conv=4, mamba_expand=2):
        super().__init__(num_vertices, stgcn_channels, latent_dim, d_model, n_layers, num_classes, dropout, hamer_dim, hamer_proj_dim, dinov2_dim, dinov2_proj_dim, mamba_d_state, mamba_d_conv, mamba_expand)
        A = SkeletonGraph(num_vertices=num_vertices).A
        self.spatial_blocks = nn.Sequential(
            CTRGCNBlock(in_channels, stgcn_channels, A),
            CTRGCNBlock(stgcn_channels, stgcn_channels, A)
        )

class InfoGCN_Mamba(Base_Latent_Mamba_Wrapper):
    def __init__(self, num_vertices=65, in_channels=5, stgcn_channels=64, latent_dim=128, d_model=256, n_layers=4, num_classes=3, dropout=0.2, hamer_dim=None, hamer_proj_dim=64, dinov2_dim=None, dinov2_proj_dim=128, mamba_d_state=16, mamba_d_conv=4, mamba_expand=2):
        super().__init__(num_vertices, stgcn_channels, latent_dim, d_model, n_layers, num_classes, dropout, hamer_dim, hamer_proj_dim, dinov2_dim, dinov2_proj_dim, mamba_d_state, mamba_d_conv, mamba_expand)
        A = SkeletonGraph(num_vertices=num_vertices).A
        self.spatial_blocks = nn.Sequential(
            InfoGCNBlock(in_channels, stgcn_channels, A),
            InfoGCNBlock(stgcn_channels, stgcn_channels, A)
        )

class ShiftGCN_Mamba(Base_Latent_Mamba_Wrapper):
    def __init__(self, num_vertices=65, in_channels=5, stgcn_channels=64, latent_dim=128, d_model=256, n_layers=4, num_classes=3, dropout=0.2, hamer_dim=None, hamer_proj_dim=64, dinov2_dim=None, dinov2_proj_dim=128, mamba_d_state=16, mamba_d_conv=4, mamba_expand=2):
        super().__init__(num_vertices, stgcn_channels, latent_dim, d_model, n_layers, num_classes, dropout, hamer_dim, hamer_proj_dim, dinov2_dim, dinov2_proj_dim, mamba_d_state, mamba_d_conv, mamba_expand)
        self.spatial_blocks = nn.Sequential(
            ShiftGCNBlock(in_channels, stgcn_channels, num_vertices),
            ShiftGCNBlock(stgcn_channels, stgcn_channels, num_vertices)
        )

class SpatialTransformer_Mamba(Base_Latent_Mamba_Wrapper):
    def __init__(self, num_vertices=65, in_channels=5, stgcn_channels=64, latent_dim=128, d_model=256, n_layers=4, num_classes=3, dropout=0.2, hamer_dim=None, hamer_proj_dim=64, dinov2_dim=None, dinov2_proj_dim=128, mamba_d_state=16, mamba_d_conv=4, mamba_expand=2):
        super().__init__(num_vertices, stgcn_channels, latent_dim, d_model, n_layers, num_classes, dropout, hamer_dim, hamer_proj_dim, dinov2_dim, dinov2_proj_dim, mamba_d_state, mamba_d_conv, mamba_expand)
        self.spatial_blocks = nn.Sequential(
            SpatialTransformerBlock(in_channels, stgcn_channels, num_vertices),
            SpatialTransformerBlock(stgcn_channels, stgcn_channels, num_vertices)
        )


# ==============================================================================
# 🆕 HD-GCN: hierarchical (multi-hop) graph decomposition + attention aggregation
# ==============================================================================
class HDGCNBlock(nn.Module):
    """
    Core idea from HD-GCN (Lee et al., ICCV 2023): decompose the graph into
    multiple hop-DISTANCE levels (1-hop = direct neighbors, 2-hop, 3-hop, ...),
    each with its own dedicated graph convolution, then combine the levels
    with a learned, per-sample ATTENTION weighting -- "highlight the dominant
    hierarchical edge sets" (the paper's Attention-Guided Hierarchy
    Aggregation / A-HA module).

    NOT implemented (simplified out of scope): the paper's S-EdgeConv
    sample-wise key-relationship extraction, RSAP center-of-mass pooling, and
    6-way joint/bone/motion ensemble. This captures the hierarchical-
    decomposition + attention-aggregation core, not the full benchmark
    pipeline -- describe as "HD-GCN-inspired" in any writeup, not a full
    reproduction.
    """
    def __init__(self, in_channels, out_channels, hop_adjacencies):
        super().__init__()
        self.num_levels = len(hop_adjacencies)
        self.A_levels = nn.ParameterList([
            nn.Parameter(torch.tensor(A, dtype=torch.float32), requires_grad=False)
            for A in hop_adjacencies
        ])
        self.level_convs = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=1) for _ in range(self.num_levels)
        ])
        # Simplified Attention-Guided Hierarchy Aggregation: score each level's
        # (globally-pooled) output, softmax across levels, weighted-sum combine.
        self.level_score = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(out_channels, 1)
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.GELU()

    def forward(self, x):
        # x: (B, C, T, V)
        B = x.shape[0]
        level_outputs = []
        level_scores = []
        for A_h, conv_h in zip(self.A_levels, self.level_convs):
            x_h = conv_h(x)                                  # (B, Cout, T, V)
            x_h = torch.einsum('bctv,vw->bctw', x_h, A_h)     # aggregate over THIS hop level
            level_outputs.append(x_h)
            level_scores.append(self.level_score(x_h))        # (B, 1)

        scores = torch.softmax(torch.cat(level_scores, dim=1), dim=1)  # (B, num_levels)
        stacked = torch.stack(level_outputs, dim=1)            # (B, num_levels, Cout, T, V)
        weights = scores.view(B, self.num_levels, 1, 1, 1)
        fused = (stacked * weights).sum(dim=1)                 # (B, Cout, T, V)

        return self.relu(self.bn(fused))


class HDGCN_Mamba(Base_Latent_Mamba_Wrapper):
    def __init__(self, num_vertices=65, in_channels=5, stgcn_channels=64, latent_dim=128, d_model=256, n_layers=4, num_classes=3, dropout=0.2, hd_max_hop=3, hamer_dim=None, hamer_proj_dim=64, dinov2_dim=None, dinov2_proj_dim=128, mamba_d_state=16, mamba_d_conv=4, mamba_expand=2):
        super().__init__(num_vertices, stgcn_channels, latent_dim, d_model, n_layers, num_classes, dropout, hamer_dim, hamer_proj_dim, dinov2_dim, dinov2_proj_dim, mamba_d_state, mamba_d_conv, mamba_expand)
        graph = SkeletonGraph(num_vertices=num_vertices)
        self.spatial_blocks = nn.Sequential(
            HDGCNBlock(in_channels, stgcn_channels, graph.get_hop_adjacencies(max_hop=hd_max_hop)),
            HDGCNBlock(stgcn_channels, stgcn_channels, graph.get_hop_adjacencies(max_hop=hd_max_hop))
        )


# ==============================================================================
# 🆕 HyperSign: pairwise graph + fixed anatomical hyperedges + learned soft hyperedges
# ==============================================================================
class HyperSignBlock(nn.Module):
    """
    Core idea from HyperSign (hierarchical hypergraph co-occurrence modeling
    for sign language): fuse THREE complementary structures over the same
    vertex set, matching the paper's three pathways:

      1. Standard pairwise graph convolution over the existing skeleton graph
         -- "traditional graph convolutions for modeling physical joint
         connections."
      2. FIXED, hand-designed anatomical hyperedges (e.g. "all 5 left-hand
         fingertips", "the lips as a group", from SkeletonGraph.
         get_anatomical_hyperedges()) -- a simplification of the paper's
         k-NN-built "dynamic geometric hypergraphs encoding local spatial
         patterns": explicit, interpretable groups instead of a
         differentiable k-NN construction.
      3. A LEARNABLE "soft hypergraph": P learnable prototype hyperedges,
         each with a softmax-normalized membership weight over all V
         vertices -- a direct analog of the paper's "soft hypergraphs
         generated by learnable prototypes to reveal latent semantic
         associations."

    NOT implemented: the paper's full multi-scale hierarchy and its specific
    co-occurrence loss terms. This captures the three-pathway fusion idea,
    not the complete paper -- describe as "HyperSign-inspired" in any
    writeup, not a full reproduction.
    """
    def __init__(self, in_channels, out_channels, A, hyperedges, num_vertices, num_soft_hyperedges=8):
        super().__init__()
        self.V = num_vertices

        # 1. Standard pairwise graph path
        self.A = nn.Parameter(torch.tensor(A, dtype=torch.float32), requires_grad=False)
        self.pair_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        # 2. Fixed anatomical hyperedges -> incidence matrix (V, E_fixed)
        H_fixed = np.zeros((num_vertices, len(hyperedges)), dtype=np.float32)
        for e, members in enumerate(hyperedges):
            for v in members:
                H_fixed[v, e] = 1.0
        self.register_buffer("H_fixed", torch.tensor(H_fixed, dtype=torch.float32))
        self.fixed_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        # 3. Learnable soft hyperedges: (V, P) incidence, softmax-normalized per hyperedge
        self.soft_incidence_logits = nn.Parameter(torch.randn(num_vertices, num_soft_hyperedges) * 0.01)
        self.soft_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        self.fuse = nn.Conv2d(out_channels * 3, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.GELU()

    @staticmethod
    def _hypergraph_propagate(x, H):
        """
        Standard hypergraph convolution propagation (Feng et al., HGNN 2019):
        vertex -> hyperedge (averaged over hyperedge members) -> vertex
        (averaged over the hyperedges each vertex belongs to).
        x: (B, C, T, V); H: (V, E) incidence matrix (fixed 0/1, or soft).
        """
        deg_e = H.sum(dim=0).clamp(min=1e-6)              # (E,) hyperedge size
        deg_v = H.sum(dim=1).clamp(min=1e-6)               # (V,) vertex's hyperedge count
        H_norm = H / deg_e.unsqueeze(0)                    # normalize by hyperedge size
        msg = torch.einsum('bctv,ve->bcte', x, H_norm)     # (B, C, T, E) vertex -> hyperedge
        out = torch.einsum('bcte,ve->bctv', msg, H)         # (B, C, T, V) hyperedge -> vertex
        out = out / deg_v.view(1, 1, 1, -1)
        return out

    def forward(self, x):
        # 1. Standard pairwise path
        x_pair = self.pair_conv(x)
        x_pair = torch.einsum('bctv,vw->bctw', x_pair, self.A)

        # 2. Fixed anatomical hyperedges
        x_fixed = self.fixed_conv(x)
        x_fixed = self._hypergraph_propagate(x_fixed, self.H_fixed)

        # 3. Learnable soft hyperedges
        H_soft = torch.softmax(self.soft_incidence_logits, dim=0)  # each hyperedge sums to 1 over vertices
        x_soft = self.soft_conv(x)
        x_soft = self._hypergraph_propagate(x_soft, H_soft)

        fused = self.fuse(torch.cat([x_pair, x_fixed, x_soft], dim=1))
        return self.relu(self.bn(fused))


class HyperSign_Mamba(Base_Latent_Mamba_Wrapper):
    def __init__(self, num_vertices=65, in_channels=5, stgcn_channels=64, latent_dim=128, d_model=256, n_layers=4, num_classes=3, dropout=0.2, num_soft_hyperedges=8, hamer_dim=None, hamer_proj_dim=64, dinov2_dim=None, dinov2_proj_dim=128, mamba_d_state=16, mamba_d_conv=4, mamba_expand=2):
        super().__init__(num_vertices, stgcn_channels, latent_dim, d_model, n_layers, num_classes, dropout, hamer_dim, hamer_proj_dim, dinov2_dim, dinov2_proj_dim, mamba_d_state, mamba_d_conv, mamba_expand)
        graph = SkeletonGraph(num_vertices=num_vertices)
        A = graph.A
        hyperedges = graph.get_anatomical_hyperedges()
        self.spatial_blocks = nn.Sequential(
            HyperSignBlock(in_channels, stgcn_channels, A, hyperedges, num_vertices, num_soft_hyperedges),
            HyperSignBlock(stgcn_channels, stgcn_channels, A, hyperedges, num_vertices, num_soft_hyperedges)
        )

# ==============================================================================
# 🆕 Mamba-Transformer hybrids
# ==============================================================================
class HybridInterleavedBlock(nn.Module):
    """
    One 'hybrid block': a BIDIRECTIONAL Mamba sub-layer (long-range context,
    linear cost) followed by a self-attention sub-layer (precise pairwise
    comparison), each with a pre-norm residual connection -- Jamba/Zamba-style
    interleaving, but Mamba-THEN-attention specifically: attention refines an
    ALREADY-CONTEXTUALIZED representation rather than raw input. Motivated by
    this task's structure: "is this frame a boundary" is fundamentally a
    pairwise question (attention-favorable), evaluated against "what sign is
    currently in progress" (a long-range question, recurrence-favorable) --
    so Mamba builds context first, attention sharpens boundaries using it.
    Stays bidirectional throughout, matching STGCN_BiMamba's proven edge over
    unidirectional Mamba on this task.
    """
    def __init__(self, d_model, mamba_d_state, mamba_d_conv, mamba_expand, nhead, dim_feedforward, dropout):
        super().__init__()
        self.mamba_fwd = Mamba(d_model=d_model, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand)
        self.mamba_bwd = Mamba(d_model=d_model, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand)
        self.mamba_fuse = nn.Linear(d_model * 2, d_model)
        self.norm1 = nn.LayerNorm(d_model)

        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Pre-norm residual bidirectional Mamba sub-layer
        residual = x
        x_norm = self.norm1(x)
        fwd = self.mamba_fwd(x_norm)
        bwd = torch.flip(self.mamba_bwd(torch.flip(x_norm, dims=[1])), dims=[1])
        x = residual + self.dropout(self.mamba_fuse(torch.cat([fwd, bwd], dim=-1)))

        # Pre-norm residual self-attention sub-layer
        residual = x
        x_norm = self.norm2(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, need_weights=False)
        x = residual + self.dropout(attn_out)

        # Pre-norm residual feedforward sub-layer
        residual = x
        x_norm = self.norm3(x)
        x = residual + self.dropout(self.ffn(x_norm))

        return x


class ParallelHybridBlock(nn.Module):
    """
    Runs bidirectional Mamba and self-attention as TWO PARALLEL branches over
    the SAME input, fused via a LEARNED, PER-TIMESTEP sigmoid gate -- not
    fixed concatenation. This lets the network decide, frame by frame, how
    much to rely on Mamba's compressed long-range context versus attention's
    precise pairwise comparison, rather than assuming a fixed sequential
    order is right for every moment. A bigger bet than the interleaved
    variant (more parameters, less production precedent), but it directly
    encodes "different frames need different mechanisms" instead of assuming
    Mamba-then-attention is universally the right order.
    """
    def __init__(self, d_model, mamba_d_state, mamba_d_conv, mamba_expand, nhead, dim_feedforward, dropout):
        super().__init__()
        self.mamba_fwd = Mamba(d_model=d_model, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand)
        self.mamba_bwd = Mamba(d_model=d_model, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand)
        self.mamba_fuse = nn.Linear(d_model * 2, d_model)

        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)

        self.norm_in = nn.LayerNorm(d_model)
        # Per-timestep, per-channel gate in [0,1]: 1 -> fully Mamba, 0 -> fully attention.
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        self.norm_out = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.norm_ffn = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x_norm = self.norm_in(x)

        fwd = self.mamba_fwd(x_norm)
        bwd = torch.flip(self.mamba_bwd(torch.flip(x_norm, dims=[1])), dims=[1])
        mamba_out = self.mamba_fuse(torch.cat([fwd, bwd], dim=-1))

        attn_out, _ = self.attn(x_norm, x_norm, x_norm, need_weights=False)

        g = self.gate(torch.cat([mamba_out, attn_out], dim=-1))
        fused = g * mamba_out + (1 - g) * attn_out

        x = residual + self.dropout(fused)
        x = self.norm_out(x)

        residual = x
        x = residual + self.dropout(self.ffn(x))
        x = self.norm_ffn(x)

        return x


class STGCN_HybridSequential(nn.Module):
    """
    Interleaved Mamba+Attention hybrid (Jamba/Zamba-style). See
    HybridInterleavedBlock for the full reasoning.
    """
    def __init__(self, num_vertices=65, in_channels=3, stgcn_channels=64, d_model=256, n_layers=4,
                 num_classes=3, nhead=8, dim_feedforward=1024, dropout=0.2,
                 hamer_dim=None, hamer_proj_dim=64, dinov2_dim=None, dinov2_proj_dim=128,
                 mamba_d_state=16, mamba_d_conv=4, mamba_expand=2):
        super().__init__()
        graph = SkeletonGraph(num_vertices=num_vertices)
        A = graph.A
        self.stgcn_blocks = nn.Sequential(
            STGCNBlock(in_channels, stgcn_channels, A),
            STGCNBlock(stgcn_channels, stgcn_channels, A)
        )
        self.bridge_dim = num_vertices * stgcn_channels

        self.hamer_dim = hamer_dim
        if hamer_dim is not None:
            self.hamer_encoder = nn.Sequential(
                nn.Linear(hamer_dim, hamer_proj_dim),
                nn.LayerNorm(hamer_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.bridge_dim += hamer_proj_dim

        self.dinov2_dim = dinov2_dim
        if dinov2_dim is not None:
            self.dinov2_encoder = nn.Sequential(
                nn.Linear(dinov2_dim, dinov2_proj_dim),
                nn.LayerNorm(dinov2_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.bridge_dim += dinov2_proj_dim

        self.feature_proj = nn.Sequential(
            nn.Linear(self.bridge_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.hybrid_blocks = nn.ModuleList([
            HybridInterleavedBlock(d_model, mamba_d_state, mamba_d_conv, mamba_expand,
                                    nhead, dim_feedforward, dropout)
            for _ in range(n_layers)
        ])

        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x, hamer=None, dinov2=None):
        B, C, T, V = x.shape
        x = self.stgcn_blocks(x)
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.view(B, T, -1)

        if self.hamer_dim is not None:
            if hamer is None:
                raise ValueError("This model was built with hamer_dim set, but forward() "
                                  "was called without a `hamer` tensor.")
            hamer_feat = self.hamer_encoder(hamer.permute(0, 2, 1))
            x = torch.cat([x, hamer_feat], dim=-1)

        if self.dinov2_dim is not None:
            if dinov2 is None:
                raise ValueError("This model was built with dinov2_dim set, but forward() "
                                  "was called without a `dinov2` tensor.")
            dinov2_feat = self.dinov2_encoder(dinov2.permute(0, 2, 1))
            x = torch.cat([x, dinov2_feat], dim=-1)

        x = self.feature_proj(x + 1e-5)

        for block in self.hybrid_blocks:
            x = block(x)

        embeddings = x
        logits = self.classifier(x)
        return logits.permute(0, 2, 1), embeddings.permute(0, 2, 1)


class STGCN_HybridParallel(nn.Module):
    """
    Parallel Mamba+Attention hybrid with a learned per-timestep gate. See
    ParallelHybridBlock for the full reasoning.
    """
    def __init__(self, num_vertices=65, in_channels=3, stgcn_channels=64, d_model=256, n_layers=4,
                 num_classes=3, nhead=8, dim_feedforward=1024, dropout=0.2,
                 hamer_dim=None, hamer_proj_dim=64, dinov2_dim=None, dinov2_proj_dim=128,
                 mamba_d_state=16, mamba_d_conv=4, mamba_expand=2):
        super().__init__()
        graph = SkeletonGraph(num_vertices=num_vertices)
        A = graph.A
        self.stgcn_blocks = nn.Sequential(
            STGCNBlock(in_channels, stgcn_channels, A),
            STGCNBlock(stgcn_channels, stgcn_channels, A)
        )
        self.bridge_dim = num_vertices * stgcn_channels

        self.hamer_dim = hamer_dim
        if hamer_dim is not None:
            self.hamer_encoder = nn.Sequential(
                nn.Linear(hamer_dim, hamer_proj_dim),
                nn.LayerNorm(hamer_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.bridge_dim += hamer_proj_dim

        self.dinov2_dim = dinov2_dim
        if dinov2_dim is not None:
            self.dinov2_encoder = nn.Sequential(
                nn.Linear(dinov2_dim, dinov2_proj_dim),
                nn.LayerNorm(dinov2_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.bridge_dim += dinov2_proj_dim

        self.feature_proj = nn.Sequential(
            nn.Linear(self.bridge_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.hybrid_blocks = nn.ModuleList([
            ParallelHybridBlock(d_model, mamba_d_state, mamba_d_conv, mamba_expand,
                                 nhead, dim_feedforward, dropout)
            for _ in range(n_layers)
        ])

        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x, hamer=None, dinov2=None):
        B, C, T, V = x.shape
        x = self.stgcn_blocks(x)
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.view(B, T, -1)

        if self.hamer_dim is not None:
            if hamer is None:
                raise ValueError("This model was built with hamer_dim set, but forward() "
                                  "was called without a `hamer` tensor.")
            hamer_feat = self.hamer_encoder(hamer.permute(0, 2, 1))
            x = torch.cat([x, hamer_feat], dim=-1)

        if self.dinov2_dim is not None:
            if dinov2 is None:
                raise ValueError("This model was built with dinov2_dim set, but forward() "
                                  "was called without a `dinov2` tensor.")
            dinov2_feat = self.dinov2_encoder(dinov2.permute(0, 2, 1))
            x = torch.cat([x, dinov2_feat], dim=-1)

        x = self.feature_proj(x + 1e-5)

        for block in self.hybrid_blocks:
            x = block(x)

        embeddings = x
        logits = self.classifier(x)
        return logits.permute(0, 2, 1), embeddings.permute(0, 2, 1)


# ==============================================================================
# 🆕 MLP auxiliary-module encoder (2025 Hands-On paper style, no graph)
# ==============================================================================
class AuxiliaryMLPEncoder(nn.Module):
    """
    Replaces the graph-convolution spatial encoder (STGCNBlock) with a plain
    3-layer trainable MLP applied to the FLATTENED per-frame input (all
    vertices x channels concatenated into one vector per frame) -- matching
    the 2025 Hands-On paper's "auxiliary module" design, which processes
    each feature stream through a dedicated MLP rather than an explicit
    skeleton graph.

    This is a genuine ablation of the STGCN-based approach used everywhere
    else in this codebase: does the explicit graph-topology inductive bias
    actually help, or does a topology-free MLP do just as well (or better)?
    Given this project's own earlier finding that the spatial graph mattered
    more than temporal-backbone choice, this is a real test of that finding,
    not just a style change.
    """
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # x: (B, C, T, V) -- same input convention as STGCNBlock, for drop-in compatibility
        B, C, T, V = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, C * V)  # flatten per-frame: (B, T, C*V)
        return self.net(x)  # (B, T, output_dim)


class MLPAux_Mamba(nn.Module):
    """
    Same overall pipeline as STGCN_Mamba, but the graph-convolution spatial
    encoder is replaced with AuxiliaryMLPEncoder -- see that class's
    docstring for the full motivation. Identical everything else (HaMeR/
    DINOv2 fusion, Mamba backbone, classifier); only the spatial-encoding
    mechanism differs, for a direct, controlled ablation.
    """
    def __init__(self, num_vertices=65, in_channels=3, mlp_hidden_dim=512, d_model=256, n_layers=4,
                 num_classes=3, dropout=0.2, hamer_dim=None, hamer_proj_dim=64,
                 dinov2_dim=None, dinov2_proj_dim=128,
                 mamba_d_state=16, mamba_d_conv=4, mamba_expand=2):
        super().__init__()
        self.spatial_encoder = AuxiliaryMLPEncoder(
            input_dim=num_vertices * in_channels, hidden_dim=mlp_hidden_dim,
            output_dim=d_model, dropout=dropout
        )
        self.bridge_dim = d_model

        self.hamer_dim = hamer_dim
        if hamer_dim is not None:
            self.hamer_encoder = nn.Sequential(
                nn.Linear(hamer_dim, hamer_proj_dim),
                nn.LayerNorm(hamer_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.bridge_dim += hamer_proj_dim

        self.dinov2_dim = dinov2_dim
        if dinov2_dim is not None:
            self.dinov2_encoder = nn.Sequential(
                nn.Linear(dinov2_dim, dinov2_proj_dim),
                nn.LayerNorm(dinov2_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.bridge_dim += dinov2_proj_dim

        # Only need a re-projection if hamer/dinov2 changed bridge_dim away from d_model
        if self.bridge_dim != d_model:
            self.feature_proj = nn.Sequential(
                nn.Linear(self.bridge_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout)
            )
        else:
            self.feature_proj = nn.Identity()

        self.mamba_layers = nn.ModuleList([
            Mamba(d_model=d_model, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand)
            for _ in range(n_layers)
        ])
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x, hamer=None, dinov2=None):
        x = self.spatial_encoder(x)  # (B, T, d_model)

        if self.hamer_dim is not None:
            if hamer is None:
                raise ValueError("This model was built with hamer_dim set, but forward() "
                                  "was called without a `hamer` tensor.")
            hamer_feat = self.hamer_encoder(hamer.permute(0, 2, 1))
            x = torch.cat([x, hamer_feat], dim=-1)

        if self.dinov2_dim is not None:
            if dinov2 is None:
                raise ValueError("This model was built with dinov2_dim set, but forward() "
                                  "was called without a `dinov2` tensor.")
            dinov2_feat = self.dinov2_encoder(dinov2.permute(0, 2, 1))
            x = torch.cat([x, dinov2_feat], dim=-1)

        x = self.feature_proj(x + 1e-5)

        for layer in self.mamba_layers:
            x = layer(x)

        embeddings = x
        logits = self.classifier(x)
        return logits.permute(0, 2, 1), embeddings.permute(0, 2, 1)


class MLPAux_BiMamba(nn.Module):
    """Same as MLPAux_Mamba, but with a bidirectional Mamba backbone (matching
    STGCN_BiMamba's proven edge over unidirectional Mamba on this task)."""
    def __init__(self, num_vertices=65, in_channels=3, mlp_hidden_dim=512, d_model=256, n_layers=4,
                 num_classes=3, dropout=0.2, hamer_dim=None, hamer_proj_dim=64,
                 dinov2_dim=None, dinov2_proj_dim=128,
                 mamba_d_state=16, mamba_d_conv=4, mamba_expand=2):
        super().__init__()
        self.spatial_encoder = AuxiliaryMLPEncoder(
            input_dim=num_vertices * in_channels, hidden_dim=mlp_hidden_dim,
            output_dim=d_model, dropout=dropout
        )
        self.bridge_dim = d_model

        self.hamer_dim = hamer_dim
        if hamer_dim is not None:
            self.hamer_encoder = nn.Sequential(
                nn.Linear(hamer_dim, hamer_proj_dim),
                nn.LayerNorm(hamer_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.bridge_dim += hamer_proj_dim

        self.dinov2_dim = dinov2_dim
        if dinov2_dim is not None:
            self.dinov2_encoder = nn.Sequential(
                nn.Linear(dinov2_dim, dinov2_proj_dim),
                nn.LayerNorm(dinov2_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.bridge_dim += dinov2_proj_dim

        if self.bridge_dim != d_model:
            self.feature_proj = nn.Sequential(
                nn.Linear(self.bridge_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout)
            )
        else:
            self.feature_proj = nn.Identity()

        self.mamba_fwd = nn.ModuleList([
            Mamba(d_model=d_model, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand)
            for _ in range(n_layers)
        ])
        self.mamba_bwd = nn.ModuleList([
            Mamba(d_model=d_model, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand)
            for _ in range(n_layers)
        ])
        self.classifier = nn.Linear(d_model * 2, num_classes)

    def forward(self, x, hamer=None, dinov2=None):
        x = self.spatial_encoder(x)

        if self.hamer_dim is not None:
            if hamer is None:
                raise ValueError("This model was built with hamer_dim set, but forward() "
                                  "was called without a `hamer` tensor.")
            hamer_feat = self.hamer_encoder(hamer.permute(0, 2, 1))
            x = torch.cat([x, hamer_feat], dim=-1)

        if self.dinov2_dim is not None:
            if dinov2 is None:
                raise ValueError("This model was built with dinov2_dim set, but forward() "
                                  "was called without a `dinov2` tensor.")
            dinov2_feat = self.dinov2_encoder(dinov2.permute(0, 2, 1))
            x = torch.cat([x, dinov2_feat], dim=-1)

        x = self.feature_proj(x + 1e-5)

        fwd_emb = x
        bwd_emb = torch.flip(x, dims=[1])
        for fwd_layer, bwd_layer in zip(self.mamba_fwd, self.mamba_bwd):
            fwd_emb = fwd_layer(fwd_emb)
            bwd_emb = bwd_layer(bwd_emb)
        bwd_emb = torch.flip(bwd_emb, dims=[1])
        embeddings = torch.cat([fwd_emb, bwd_emb], dim=-1)

        logits = self.classifier(embeddings)
        return logits.permute(0, 2, 1), embeddings.permute(0, 2, 1)


class MLPAux_BiLSTM(nn.Module):
    """Same overall pipeline as STGCN_BiLSTM, but with AuxiliaryMLPEncoder
    instead of the graph-convolution spatial encoder."""
    def __init__(self, num_vertices=65, in_channels=3, mlp_hidden_dim=512, d_model=256, n_layers=4,
                 num_classes=3, dropout=0.2, hamer_dim=None, hamer_proj_dim=64,
                 dinov2_dim=None, dinov2_proj_dim=128):
        super().__init__()
        self.spatial_encoder = AuxiliaryMLPEncoder(
            input_dim=num_vertices * in_channels, hidden_dim=mlp_hidden_dim,
            output_dim=d_model, dropout=dropout
        )
        self.bridge_dim = d_model

        self.hamer_dim = hamer_dim
        if hamer_dim is not None:
            self.hamer_encoder = nn.Sequential(
                nn.Linear(hamer_dim, hamer_proj_dim),
                nn.LayerNorm(hamer_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.bridge_dim += hamer_proj_dim

        self.dinov2_dim = dinov2_dim
        if dinov2_dim is not None:
            self.dinov2_encoder = nn.Sequential(
                nn.Linear(dinov2_dim, dinov2_proj_dim),
                nn.LayerNorm(dinov2_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.bridge_dim += dinov2_proj_dim

        if self.bridge_dim != d_model:
            self.feature_proj = nn.Sequential(
                nn.Linear(self.bridge_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout)
            )
        else:
            self.feature_proj = nn.Identity()

        self.lstm = nn.LSTM(
            input_size=d_model, hidden_size=d_model, num_layers=n_layers,
            batch_first=True, dropout=dropout if n_layers > 1 else 0, bidirectional=True
        )
        self.classifier = nn.Linear(d_model * 2, num_classes)

    def forward(self, x, hamer=None, dinov2=None):
        x = self.spatial_encoder(x)

        if self.hamer_dim is not None:
            if hamer is None:
                raise ValueError("This model was built with hamer_dim set, but forward() "
                                  "was called without a `hamer` tensor.")
            hamer_feat = self.hamer_encoder(hamer.permute(0, 2, 1))
            x = torch.cat([x, hamer_feat], dim=-1)

        if self.dinov2_dim is not None:
            if dinov2 is None:
                raise ValueError("This model was built with dinov2_dim set, but forward() "
                                  "was called without a `dinov2` tensor.")
            dinov2_feat = self.dinov2_encoder(dinov2.permute(0, 2, 1))
            x = torch.cat([x, dinov2_feat], dim=-1)

        features = self.feature_proj(x + 1e-5)
        lstm_out, _ = self.lstm(features)
        logits = self.classifier(lstm_out)
        return logits.permute(0, 2, 1), lstm_out.permute(0, 2, 1)


class MLPAux_Transformer(nn.Module):
    """Same overall pipeline as STGCN_Transformer, but with AuxiliaryMLPEncoder
    instead of the graph-convolution spatial encoder."""
    def __init__(self, num_vertices=65, in_channels=3, mlp_hidden_dim=512, d_model=256, n_layers=4,
                 num_classes=3, nhead=8, dim_feedforward=1024, dropout=0.2,
                 hamer_dim=None, hamer_proj_dim=64, dinov2_dim=None, dinov2_proj_dim=128):
        super().__init__()
        self.spatial_encoder = AuxiliaryMLPEncoder(
            input_dim=num_vertices * in_channels, hidden_dim=mlp_hidden_dim,
            output_dim=d_model, dropout=dropout
        )
        self.bridge_dim = d_model

        self.hamer_dim = hamer_dim
        if hamer_dim is not None:
            self.hamer_encoder = nn.Sequential(
                nn.Linear(hamer_dim, hamer_proj_dim),
                nn.LayerNorm(hamer_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.bridge_dim += hamer_proj_dim

        self.dinov2_dim = dinov2_dim
        if dinov2_dim is not None:
            self.dinov2_encoder = nn.Sequential(
                nn.Linear(dinov2_dim, dinov2_proj_dim),
                nn.LayerNorm(dinov2_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            )
            self.bridge_dim += dinov2_proj_dim

        if self.bridge_dim != d_model:
            self.feature_proj = nn.Sequential(
                nn.Linear(self.bridge_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout)
            )
        else:
            self.feature_proj = nn.Identity()

        self.pos_encoder = PositionalEncoding(d_model, dropout)
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=n_layers)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x, hamer=None, dinov2=None):
        x = self.spatial_encoder(x)

        if self.hamer_dim is not None:
            if hamer is None:
                raise ValueError("This model was built with hamer_dim set, but forward() "
                                  "was called without a `hamer` tensor.")
            hamer_feat = self.hamer_encoder(hamer.permute(0, 2, 1))
            x = torch.cat([x, hamer_feat], dim=-1)

        if self.dinov2_dim is not None:
            if dinov2 is None:
                raise ValueError("This model was built with dinov2_dim set, but forward() "
                                  "was called without a `dinov2` tensor.")
            dinov2_feat = self.dinov2_encoder(dinov2.permute(0, 2, 1))
            x = torch.cat([x, dinov2_feat], dim=-1)

        features = self.feature_proj(x + 1e-5)
        features = self.pos_encoder(features)
        embeddings = self.transformer_encoder(features)
        logits = self.classifier(embeddings)
        return logits.permute(0, 2, 1), embeddings.permute(0, 2, 1)


# ==============================================================================
# 🆕 2025 Hands-On paper architecture ("Hands-On: Segmenting Individual Signs from
#    Continuous Sequences"), trainable in train.py as basename "handson_2025"
# ==============================================================================
class SequenceMLP3(nn.Module):
    """Three-layer MLP applied per frame to a (B, T, D) sequence.
    Same Linear-LayerNorm-GELU-Dropout block as AuxiliaryMLPEncoder.net (the paper does not
    state norm/activation, so this follows the codebase's convention)."""
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class HandsOn2025(nn.Module):
    """
    Architecture of the 2025 Hands-On sign segmentation paper (Sec. III-C, Fig. 2):

        HaMeR (288)  --> 3-layer MLP adapter --> 512 --+
                                                         +-> temporal downsample x2 -> concat (1024)
        pose stream  --> 3-layer MLP adapter --> 512 --+      -> 3-layer MLP mixer -> d_model
        -> Transformer encoder -> per-frame BIO logits   (+ a CTC head for the sign-level CTC loss)

    HaMeR is a mandatory input (use_hamer_features=True): the model refuses to build or run without it.

    POSE STREAM (`pose_stream`). The paper's second stream is a 104-d 3D-skeleton-angle vector from a separate
    pose model, which this project does not have. Instead the angles are COMPUTED from the MediaPipe xyz
    coordinates already in x (src/skeleton_angles.py: finger/elbow flexion, finger spread, shoulder/wrist angles,
    limb directions, palm normals; ANGLE_FEATURE_DIM features). Options:
        "angles"      joint angles only                     (closest to the paper)
        "xyz"         flattened skeleton coordinates        (all in_channels x num_vertices)
        "xyz+angles"  both concatenated
    The angle features read channels 0-2 of x, which must be x/y/z (base_features = ["x-cord","y-cord","z-cord"]).
    `angle_y_scale` = video height / width corrects MediaPipe's normalised-image anisotropy (see skeleton_angles).

    CTC: a separate Linear head on the Transformer output (ctc_num_tokens + 1 classes, blank = 0, at the
    DOWNSAMPLED frame rate) is exposed after every forward() as `self.ctc_logits` (B, T', ctc_num_tokens + 1);
    forward() keeps returning (logits, embeddings) like every other model. Set ctc_num_tokens=0 to drop it.

    Not stated in the paper, so chosen here and exposed as arguments: MLP hidden widths, mixer output width
    (= d_model), Transformer size, norm/activation, dropout, pre-LN vs post-LN (`norm_first`).

    Downsampling is done inside the model (every `downsample`-th frame, parameter-free) and the BIO logits are
    repeated back to the input frame rate, so the dataset/labels/metrics keep their usual (B, 3, T) shape.
    Input convention (same as every other model here): x (B, C, T, V), hamer (B, hamer_dim, T).
    """
    POSE_STREAMS = ("angles", "xyz", "xyz+angles")

    def __init__(self, num_vertices=65, in_channels=3, num_classes=3, d_model=256, n_layers=4,
                 nhead=8, dim_feedforward=None, dropout=0.2, adapter_dim=512, adapter_hidden=None,
                 mixer_hidden=512, downsample=2, pose_stream="angles", angle_y_scale=1.0,
                 ctc_num_tokens=1, norm_first=True, hamer_dim=None, dinov2_dim=None):
        super().__init__()
        if hamer_dim is None:
            raise ValueError("HandsOn2025 needs HaMeR features: set use_hamer_features=True.")
        if dinov2_dim is not None:
            raise ValueError("HandsOn2025 has no DINOv2 stream; set use_dinov2_features=False.")
        if pose_stream not in self.POSE_STREAMS:
            raise ValueError(f"pose_stream must be one of {self.POSE_STREAMS}, got '{pose_stream}'.")
        if "angles" in pose_stream and (in_channels < 3 or num_vertices < 65):
            raise ValueError("angle features need x/y/z in channels 0-2 and the 65-vertex skeleton.")
        adapter_hidden = adapter_hidden or adapter_dim
        dim_feedforward = dim_feedforward or d_model * 4
        self.downsample = max(1, int(downsample))
        self.hamer_dim = hamer_dim
        self.pose_stream = pose_stream
        self.angle_y_scale = float(angle_y_scale)
        self.ctc_logits = None

        pose_in = {"angles": ANGLE_FEATURE_DIM,
                   "xyz": in_channels * num_vertices,
                   "xyz+angles": in_channels * num_vertices + ANGLE_FEATURE_DIM}[pose_stream]
        self.hamer_adapter = SequenceMLP3(hamer_dim, adapter_hidden, adapter_dim, dropout)
        self.pose_adapter = SequenceMLP3(pose_in, adapter_hidden, adapter_dim, dropout)
        self.mixer = SequenceMLP3(2 * adapter_dim, mixer_hidden, d_model, dropout)

        self.pos_encoder = PositionalEncoding(d_model, dropout)
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=norm_first
        )
        # norm_first=True (pre-LN) trains far more stably than post-LN without a long warm-up; it needs a final LayerNorm.
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layers, num_layers=n_layers, norm=nn.LayerNorm(d_model) if norm_first else None,
            enable_nested_tensor=False)
        self.classifier = nn.Linear(d_model, num_classes)
        self.ctc_head = nn.Linear(d_model, ctc_num_tokens + 1) if ctc_num_tokens > 0 else None

    def pose_features(self, x):
        """x: (B, C, T', V) already downsampled -> (B, T', pose_dim)."""
        B, C, T, V = x.shape
        parts = []
        if "xyz" in self.pose_stream:
            parts.append(x.permute(0, 2, 1, 3).reshape(B, T, C * V))
        if "angles" in self.pose_stream:
            with torch.no_grad():                                  # fixed geometry, no learnable parameters
                xyz = x[:, :3].permute(0, 2, 3, 1).float()         # (B, T', V, 3)
                parts.append(skeleton_angle_features(xyz, y_scale=self.angle_y_scale).to(x.dtype))
        return torch.cat(parts, dim=-1)

    def forward(self, x, hamer=None, dinov2=None):
        if hamer is None:
            raise ValueError("HandsOn2025.forward() was called without a `hamer` tensor.")
        if dinov2 is not None:
            raise ValueError("HandsOn2025 has no DINOv2 stream.")
        T = x.shape[2]
        ham = hamer.permute(0, 2, 1)                             # (B, T, hamer_dim)
        if self.downsample > 1:                                  # downsample first: everything before the Transformer is per-frame
            x = x[:, :, ::self.downsample]
            ham = ham[:, ::self.downsample]

        fused = torch.cat([self.hamer_adapter(ham), self.pose_adapter(self.pose_features(x))], dim=-1)   # (B, T', 1024)
        feats = self.pos_encoder(self.mixer(fused))              # (B, T', d_model)
        emb = self.transformer_encoder(feats)                    # (B, T', d_model)
        logits = self.classifier(emb)                            # (B, T', 3)
        self.ctc_logits = self.ctc_head(emb) if self.ctc_head is not None else None   # (B, T', K), downsampled rate

        if self.downsample > 1:                                  # back to the input frame rate
            logits = logits.repeat_interleave(self.downsample, dim=1)[:, :T]
            emb = emb.repeat_interleave(self.downsample, dim=1)[:, :T]
        return logits.permute(0, 2, 1), emb.permute(0, 2, 1)


# ==============================================================================
# RELATIVE-POSITION TRANSFORMER ENCODER (RoPE / ALiBi / sinusoidal / none)
# ==============================================================================
def _alibi_slopes(n_heads):
    """Per-head ALiBi slopes (Press et al., 2022): geometric sequence 2^(-8/n), 2^(-16/n), ..."""
    def pow2_slopes(n):
        start = 2 ** (-8.0 / n)
        return [start ** (i + 1) for i in range(n)]
    if math.log2(n_heads).is_integer():
        return pow2_slopes(n_heads)
    closest = 2 ** math.floor(math.log2(n_heads))
    return pow2_slopes(closest) + pow2_slopes(2 * closest)[0::2][: n_heads - closest]


class RotaryEmbedding(nn.Module):
    """
    RoPE (Su et al., 2021): rotates each query/key feature pair by an angle proportional
    to the frame index, so q.k depends only on the DISTANCE between two frames, not on
    where they sit inside the (arbitrarily cut) window.
    """
    def __init__(self, head_dim, base=10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE needs an even head dimension, got {head_dim}.")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def cos_sin(self, T, device, dtype):
        t = torch.arange(T, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))      # (T, head_dim/2)
        return freqs.cos().to(dtype), freqs.sin().to(dtype)

    @staticmethod
    def apply(x, cos, sin):
        """x: (B, H, T, head_dim) -- rotate-half formulation."""
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class RelPosSelfAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout, pos_encoding, rope_base=10000.0):
        super().__init__()
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.pos_encoding = pos_encoding
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.attn_dropout = dropout
        self.rope = RotaryEmbedding(self.head_dim, rope_base) if pos_encoding == "rope" else None
        if pos_encoding == "alibi":
            self.register_buffer("alibi_slopes", torch.tensor(_alibi_slopes(nhead), dtype=torch.float32),
                                 persistent=False)
        self.store_attention = False  # set True to keep the last attention map (analysis only)
        self.last_attention = None

    def _alibi_bias(self, T, device, dtype):
        pos = torch.arange(T, device=device)
        dist = (pos[None, :] - pos[:, None]).abs().to(torch.float32)          # (T, T)
        return (-self.alibi_slopes.to(device)[:, None, None] * dist).to(dtype)  # (H, T, T)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        if self.rope is not None:
            cos, sin = self.rope.cos_sin(T, x.device, q.dtype)
            q, k = RotaryEmbedding.apply(q, cos, sin), RotaryEmbedding.apply(k, cos, sin)
        bias = self._alibi_bias(T, x.device, q.dtype) if self.pos_encoding == "alibi" else None

        if self.store_attention:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if bias is not None:
                scores = scores + bias
            attn = scores.softmax(dim=-1)
            self.last_attention = attn.detach()                                 # (B, H, T, T)
            attn = nn.functional.dropout(attn, self.attn_dropout, self.training)
            y = attn @ v
        else:
            y = nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=bias, dropout_p=self.attn_dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class RelPosEncoderLayer(nn.Module):
    """Transformer encoder layer with pre- or post-norm and a ReLU feed-forward (as nn.TransformerEncoderLayer)."""
    def __init__(self, d_model, nhead, dim_feedforward, dropout, pos_encoding, norm="pre", rope_base=10000.0):
        super().__init__()
        self.norm_first = norm == "pre"
        self.attn = RelPosSelfAttention(d_model, nhead, dropout, pos_encoding, rope_base)
        self.ff = nn.Sequential(nn.Linear(d_model, dim_feedforward), nn.ReLU(), nn.Dropout(dropout),
                                nn.Linear(dim_feedforward, d_model))
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop1, self.drop2 = nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, x):
        if self.norm_first:
            x = x + self.drop1(self.attn(self.norm1(x)))
            x = x + self.drop2(self.ff(self.norm2(x)))
        else:
            x = self.norm1(x + self.drop1(self.attn(x)))
            x = self.norm2(x + self.drop2(self.ff(x)))
        return x


class RelPosTransformerEncoder(nn.Module):
    """
    pos_encoding:
      "sinusoidal" -- absolute sine/cosine added to the input (classic Transformer)
      "rope"       -- rotary embedding inside every attention layer (relative distance)
      "alibi"      -- per-head linear distance penalty on attention scores (relative, favours nearby frames)
      "none"       -- no position information (attention is order-blind)
    norm: "pre" (LayerNorm before each sublayer, + final LayerNorm) or "post".
    """
    POS_ENCODINGS = ("sinusoidal", "rope", "alibi", "none")

    def __init__(self, d_model, nhead, n_layers, dim_feedforward, dropout, pos_encoding="rope",
                 norm="pre", rope_base=10000.0):
        super().__init__()
        if pos_encoding not in self.POS_ENCODINGS:
            raise ValueError(f"pos_encoding must be one of {self.POS_ENCODINGS}, got '{pos_encoding}'.")
        if norm not in ("pre", "post"):
            raise ValueError(f"transformer_norm must be 'pre' or 'post', got '{norm}'.")
        self.pos_encoding = pos_encoding
        self.input_pos = PositionalEncoding(d_model, dropout) if pos_encoding == "sinusoidal" else nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            RelPosEncoderLayer(d_model, nhead, dim_feedforward, dropout, pos_encoding, norm, rope_base)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model) if norm == "pre" else nn.Identity()

    def set_attention_capture(self, on=True):
        for layer in self.layers:
            layer.attn.store_attention = on
            if not on:
                layer.attn.last_attention = None

    def attention_maps(self):
        """List (one per layer) of the last stored (B, H, T, T) attention maps."""
        return [layer.attn.last_attention for layer in self.layers]

    def forward(self, x):
        x = self.input_pos(x)
        for layer in self.layers:
            x = layer(x)
        return self.final_norm(x)


# ==============================================================================
# MULTI-STREAM MODELS: (body + hands) / face / HaMeR as separately switchable streams
# ==============================================================================
class Moryossef2023_BiLSTM(nn.Module):
    """
    Faithful re-implementation of the phrase part of Moryossef et al. (2023) E1s / E2s
    (sign-language-processing/segmentation, src/model.py at the 2024 migration commit):
      per frame: flatten (C, V) -> plain Linear to pose_projection_dim (256; no norm,
      activation or dropout) -> BiLSTM with hidden_dim // 2 = 128 units PER DIRECTION,
      encoder_depth = 4 layers, no dropout -> Linear(256 -> 3) BIO head.
    Differences to the paper, by design: only the phrase head is trained (theirs also has
    a sign head on the same encoder, trained jointly).
    d_model = pose projection size = total BiLSTM output size (their hidden_dim);
    n_layers = encoder depth.

    Input combinations (for the stream-combination study): their design has ONE input
    path -- every pose component is flattened and concatenated per frame before the single
    Linear projection (early fusion). Extra inputs follow the same rule:
      use_pose_input=False : ignore the keypoint tensor (e.g. HaMeR only)
      hamer_dim            : HaMeR vector (288) concatenated to the flattened keypoints
    The face is part of the keypoint tensor (use_face_keypoints / face_only in the data).

    Temporal-mixing control (not in the paper; off by default = the faithful model):
      temporal_kernel > 1 : temporal_layers residual temporal-conv blocks (TemporalResidual,
                            LN -> Conv1d(k) -> GELU -> dropout, the same block the multistream
                            HaMeR stream uses) on the FUSED per-frame vector, between the
                            Linear projection and the BiLSTM. Fusion stays early (one input
                            path); only short temporal context is added. 2 blocks of k=9 give
                            the same 17-frame receptive field as the 2-block ST-GCN streams.
    """

    def __init__(self, in_channels, num_vertices, num_classes=3, d_model=256, n_layers=4,
                 hamer_dim=None, use_pose_input=True, temporal_kernel=1, temporal_layers=2,
                 temporal_dropout=0.0, modality_norm=False, joint_temporal_layers=0,
                 joint_temporal_channels=64, body_vertices=65, joint_temporal_per_modality=False,
                 hamer_branch=False, hamer_branch_dim=256, hamer_branch_dropout=0.2,
                 lstm_hidden=None, **unused):
        super().__init__()
        if d_model % 2:
            raise ValueError("d_model (their hidden_dim) must be even.")
        self.use_pose_input = bool(use_pose_input)
        self.hamer_dim = int(hamer_dim) if hamer_dim else 0
        # Fusion-mechanism controls (EARLY_FUSION_MECHANISM_STUDY; both off = unchanged model):
        #   modality_norm          LayerNorm on each modality's flattened vector (body+hands keypoints,
        #                          face keypoints, HaMeR) before the shared Linear projection -- the
        #                          per-stream normalisation the multistream branches have, nothing else
        #   joint_temporal_layers  > 0: that many ST-GCN blocks with an IDENTITY graph (= the multistream
        #                          "tcn" encoder: per-joint temporal conv k=9, joint_temporal_channels
        #                          channels) on the keypoints BEFORE flattening; fusion stays early (one
        #                          Linear over all modalities, no per-stream branches)
        # What separates EF-joint from multi-stream (STRUCTURE_STUDY, 2026-11-13; both off = unchanged):
        #   joint_temporal_per_modality  the per-joint temporal blocks get SEPARATE weights (and BatchNorm)
        #                          for the body+hands vertices and the face vertices, instead of one set
        #                          shared by every joint
        #   hamer_branch           HaMeR goes through the multi-stream HaMeR branch (Linear -> LayerNorm ->
        #                          GELU -> Dropout, to hamer_branch_dim) before the concatenation, instead
        #                          of entering raw
        self.modality_norm = bool(modality_norm)
        self.body_vertices = int(body_vertices)
        self.joint_tcn = None
        self.joint_tcn_body = self.joint_tcn_face = None
        c_pose = in_channels
        n_body0 = min(self.body_vertices, num_vertices)
        if joint_temporal_per_modality and not (int(joint_temporal_layers) > 0 and num_vertices > n_body0):
            raise ValueError("joint_temporal_per_modality needs joint_temporal_layers > 0 and face vertices.")
        if int(joint_temporal_layers) > 0 and self.use_pose_input:
            ch = int(joint_temporal_channels)

            def tcn(n_v):
                return nn.Sequential(*[STGCNBlock(in_channels if i == 0 else ch, ch, np.eye(n_v))
                                       for i in range(int(joint_temporal_layers))])
            if joint_temporal_per_modality:
                self.joint_tcn_body = tcn(n_body0)
                self.joint_tcn_face = tcn(num_vertices - n_body0)
            else:
                self.joint_tcn = tcn(num_vertices)
            c_pose = ch
        self.hamer_proj = None
        if hamer_branch:
            if not self.hamer_dim:
                raise ValueError("hamer_branch needs HaMeR input (use_hamer_features=True).")
            self.hamer_proj = nn.Sequential(nn.Linear(self.hamer_dim, int(hamer_branch_dim)),
                                            nn.LayerNorm(int(hamer_branch_dim)), nn.GELU(),
                                            nn.Dropout(float(hamer_branch_dropout)))
        self.parts_dims = []
        if self.use_pose_input:
            n_body = min(self.body_vertices, num_vertices)
            self.parts_dims.append(c_pose * n_body)
            if num_vertices > n_body:
                self.parts_dims.append(c_pose * (num_vertices - n_body))
        if self.hamer_dim:
            self.parts_dims.append(int(hamer_branch_dim) if self.hamer_proj is not None else self.hamer_dim)
        if self.modality_norm:
            self.part_norms = nn.ModuleList([nn.LayerNorm(d) for d in self.parts_dims])
        in_dim = sum(self.parts_dims)
        if in_dim == 0:
            raise ValueError("bilstm_2023 has no input: use_pose_input=False and no HaMeR.")
        self.pose_projection = nn.Linear(in_dim, d_model)
        self.temporal = None
        if int(temporal_kernel) > 1 and int(temporal_layers) > 0:
            self.temporal = nn.Sequential(*[TemporalResidual(d_model, int(temporal_kernel), float(temporal_dropout))
                                            for _ in range(int(temporal_layers))])
        # lstm_hidden (SIZE_MATCH_STUDY, 2026-11-24): units PER DIRECTION. None = d_model // 2, the faithful
        # model (their hidden_dim = total BiLSTM output). lstm_hidden = d_model matches the multistream model:
        # BiLSTM input d_model (256), output 2 * d_model (512).
        self.lstm_hidden = int(lstm_hidden) if lstm_hidden else d_model // 2
        self.encoder = nn.LSTM(d_model, self.lstm_hidden, num_layers=n_layers, batch_first=True,
                               bidirectional=True)
        self.phrase_bio_head = nn.Linear(2 * self.lstm_hidden, num_classes)

    def forward(self, x, hamer=None, **unused):
        B, C, T, V = x.shape
        parts = []
        if self.use_pose_input:
            nb = min(self.body_vertices, V)
            if self.joint_tcn_body is not None:                                 # separate filters
                xp = torch.cat([self.joint_tcn_body(x[..., :nb]), self.joint_tcn_face(x[..., nb:])], dim=-1)
            else:
                xp = self.joint_tcn(x) if self.joint_tcn is not None else x      # (B, C', T, V)
            Cp = xp.shape[1]
            parts.append(xp[..., :nb].permute(0, 2, 1, 3).reshape(B, T, Cp * nb))
            if V > nb:
                parts.append(xp[..., nb:].permute(0, 2, 1, 3).reshape(B, T, Cp * (V - nb)))
        if self.hamer_dim:
            if hamer is None:
                raise ValueError("bilstm_2023 was built with HaMeR input but got hamer=None.")
            h_in = hamer.permute(0, 2, 1)[:, :T]                       # (B, D, T) -> (B, T, D)
            parts.append(self.hamer_proj(h_in) if self.hamer_proj is not None else h_in)
        if self.modality_norm:
            parts = [n(p_) for n, p_ in zip(self.part_norms, parts)]
        h = self.pose_projection(torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0])
        if self.temporal is not None:
            h = self.temporal(h)                                       # (B, T, d_model)
        enc, _ = self.encoder(h)
        logits = self.phrase_bio_head(enc)
        return logits.permute(0, 2, 1), enc.permute(0, 2, 1)


class GroupedCueBranch(nn.Module):
    """
    Feature-specific encoders INSIDE the cue stream (unattended/plan.py, arms C1 / C2): the cue channels
    are split into groups (e.g. rigid head pose vs. the 52 face blendshapes) and every group gets its own
    branch (Linear -> LayerNorm -> GELU -> Dropout, x branch_layers); the outputs are concatenated, so
    the fusion sees one cue stream of width sum(group dims). groups = [(channel indices, out_dim), ...]
    must cover every cue channel exactly once (src/model_factory.resolve_cue_groups builds them from
    channel-name prefixes). The depthwise temporal conv before the branch is per channel anyway.
    """
    def __init__(self, groups, dropout=0.2, branch_layers=1):
        super().__init__()
        self.dims = [int(d) for _, d in groups]
        self.branches = nn.ModuleList()
        for i, (idx, d) in enumerate(groups):
            idx = [int(j) for j in idx]
            layers = [nn.Linear(len(idx), int(d)), nn.LayerNorm(int(d)), nn.GELU(), nn.Dropout(dropout)]
            for _ in range(int(branch_layers) - 1):
                layers += [nn.Linear(int(d), int(d)), nn.LayerNorm(int(d)), nn.GELU(), nn.Dropout(dropout)]
            self.branches.append(nn.Sequential(*layers))
            # not saved in the state dict: rebuilt from the config, like every other layer size
            self.register_buffer(f"idx_{i}", torch.tensor(idx, dtype=torch.long), persistent=False)
        self.out_dim = sum(self.dims)

    def forward(self, x):                       # x: (B, T, C) -> (B, T, out_dim)
        return torch.cat([br(x.index_select(-1, getattr(self, f"idx_{i}")))
                          for i, br in enumerate(self.branches)], dim=-1)


class MultiStreamSegmenter(nn.Module):
    """
    Up to four input streams, each switchable on/off:
      body_hands : ST-GCN on the 65 body + hand vertices        -> own branch
      face       : ST-GCN on the face vertices (face-only graph) -> own branch
      hamer      : MLP on the 288-dim HaMeR vector               -> own branch
      cues       : interpretable per-frame cues (src/cue_sets.py, e.g. eye openness, brow
                   height, head nod, wrist height, finger flexion) -- NOT a skeleton, so no
                   ST-GCN: projection branch only, optionally after a depthwise temporal
                   convolution (cue_temporal_kernel > 1, residual) that gives each cue the
                   same short temporal context the ST-GCN's temporal kernel (9) has.
                   With every other stream off this is the "cues only" model.
    Each branch is Linear -> LayerNorm -> GELU -> Dropout, so every stream enters the
    fusion normalised and at a size you choose.

    fusion="concat"     (option A): branches -> sizes *_proj_dim, concatenated, then ONE
                                    shared projection to d_model (encoder width stays
                                    d_model whichever streams are on).
    fusion="gated_sum"  (option B): every branch -> d_model, multiplied by a learnable
                                    scalar gate per stream, summed, LayerNorm. Encoder
                                    width is d_model whichever streams are on; the gates
                                    show how much each stream is used (stream_gates()).

    d_model = the size going into the encoder (BiLSTM hidden size / Transformer width).

    Input layout (from the dataset): x is (B, C, T, V) with the 65 body+hand vertices
    first and, when face keypoints are loaded, the face vertices after them
    (V = 65 + face subset size). The face stream uses x[..., 65:].

    For check_stream_balance.py the model can report each stream's contribution to the
    fused representation (set_capture) and replace one stream by a constant (set_ablation).

    Front-end options (src/frontend.py; all off by default = the original model):
      vertex_pooling      "flatten" (V x C -> Linear, original) | "part_mean" | "part_attn":
                          ST-GCN output pooled into body-part tokens (head, left/right arm,
                          left/right hand; face: eyes, brows, mouth) before the branch
      hamer_rep           "matrix" (raw 288) | "rot6d" (192, continuous 6D rotations)
      hamer_mask          + per-hand "detected" channel
      hamer_motion        + per-joint rotation speed between t and t - hamer_motion_lag
      hamer_temporal_kernel  > 1: residual temporal conv after the HaMeR branch (the body /
                          face streams get temporal context from their ST-GCN; HaMeR had none)
      hamer_temporal_layers / hamer_temporal_dilations: how many such blocks (default 1) and
                          their dilations, e.g. [1, 1] = 17 frames like the 2 ST-GCN blocks
      stgcn_temporal_dilations  e.g. [1, 2, 4]: one ST-GCN block per entry, the temporal conv of
                          block i with dilation d_i -> receptive field 1 + 8 * sum(d) frames
                          (default [1, 1] = 17 frames = 0.34 s; [1, 2] = 25; [1, 2, 4] = 57 = 1.1 s).
                          Body + hands and face streams (stream_encoder stgcn / tcn)
      stream_dropout      training only: each stream of each sample is zeroed with this
                          probability (at least one stream is always kept)
      stream_encoder      "stgcn" (original) | "tcn" (ST-GCN without graph) | "blockgcn" |
                          "skateformer" | "linear" (no graph, no temporal conv): the
                          encoder of the body_hands and face streams (src/skeleton_encoders.py;
                          same width stgcn_channels, depth stream_encoder_layers)
      change_point_scales e.g. (5, 10, 25): after fusion, add future-minus-past feature
                          differences at these scales (frames) before the encoder
                          (ChangePointLayer; identity at initialization). None/() = off.
      aux_heads           Idea B, e.g. {"mouth": {"stream": "face", "classes": 3},
                          "signcat": {"stream": "hamer", "classes": 7}}: a small head per task on
                          ONE stream's branch output ("fused" = on the fused representation, the
                          control arm): depthwise temporal conv (aux_temporal_kernel) + GELU +
                          1x1 conv. Computed before stream dropout; logits (B, C, T) are left in
                          self._aux_logits[task] -- forward() still returns (logits, emb). The
                          heads exist only when aux_heads is set (old checkpoints load strictly).
      film_cue_idx        Idea A3: indices (within the cue stream's channels) of video-level cues
                          that FiLM-condition the fused representation, fused * (1 + gamma) + beta,
                          gamma / beta from a 2-layer MLP whose last layer starts at zero
                          (identity). The cues are read at the window's first frame (they are
                          constant per video; padding sits at the end). None = off.

    Modality-specific encoders (TAILORED_ENCODER_STUDY; defaults = the original model):
      body_stream_hands   False: the body_hands stream keeps only the 23 pose vertices (head, arms,
                          wrists; graph = the pose sub-graph), the 42 MediaPipe hand keypoints are not
                          read -> body = location / movement, hand shape is left to HaMeR.
                          stream_encoder stgcn / tcn and vertex_pooling flatten only.
      hamer_encoder       + "proto": HandShapePrototypeEncoder, soft assignment of each hand's finger
                          rotations to hamer_proto_k prototype handshapes (k-means init from
                          hamer_proto_init) -> per-hand temporal blocks; "proto_linear": the same with
                          the prototype layer replaced by Linear(90 -> k) (control)
      face_encoder        "regions": FaceRegionEncoder, separate ST-GCN blocks per articulator (eyes /
                          brows / mouth), each with its own temporal dilation (face_region_dilations,
                          default eyes 1, mouth 2, brows 4). None = the stream_encoder.
      cue_groups          [(channel indices, out_dim), ...]: GroupedCueBranch, one branch per channel group
                          of the cue stream (e.g. head pose | blendshapes); None = one branch (cue_proj_dim).

    Stream-structure options (STRUCTURE_STUDY, 2026-11-13; defaults = the original model):
      body_split          "hands": the body_hands stream becomes three encoders -- pose (23 vertices, pose
                          sub-graph), left hand (21) and right hand (21), each with its own ST-GCN blocks
                          and branch (pose -> body_hands_proj_dim, each hand -> hand_proj_dim), outputs
                          concatenated as the body_hands stream; "hands_shared": the same, but ONE hand
                          encoder + branch for both hands (left hand mirrored on hand_mirror_channels, the
                          x coordinate, so both look like a right hand). stgcn / tcn, flatten, concat only.
      branch_layers       layers of every stream branch: 1 = Linear-LN-GELU-Dropout (original); 3 = that
                          followed by two more Linear(out, out)-LN-GELU-Dropout layers (a 3-layer MLP);
                          0 = NO branch (BRANCH_ABLATION, 2026-11-24): each stream's raw output (flattened
                          ST-GCN output, the HaMeR vector) goes straight into the concat, and the fusion
                          projection takes the full width (body+hands 65*C + face 31*C + HaMeR 288).
                          concat fusion only; not with body_split or hamer_temporal_kernel > 1
      fusion_layers       layers of the concat fusion projection: 1 (original) or more, the same way

    Early-fusion counterpart (EARLY_FUSION_MS, 2026-12-11; off = the original model):
      early_fusion        True: the SAME architecture with every modality fused at the input. The body+hand
                          and face keypoints go through ONE ST-GCN (2 blocks, stgcn_channels, one set of
                          weights) on the joint graph SkeletonGraph(65 + face vertices) -- face z = 0 like
                          every face-local 2D input --, its flattened output is concatenated with the raw
                          HaMeR vector, and ONE shared MLP branch (Linear-LN-GELU-Dropout, early_fusion_dim)
                          replaces the per-stream branches; fusion projection, BiLSTM, head, dropout and
                          recipe are unchanged. The only difference to the feature-specific model is
                          shared vs per-modality encoders and branches.
      early_fusion_dim    width of the shared branch; None = the sum of the branch widths the streams would
                          have (body_hands + face + HaMeR = 768), i.e. the same layer widths as the
                          feature-specific model. 256 = about the same parameter count (size control).
                          concat fusion, stgcn / tcn encoder, flatten pooling, no cue stream, no body_split,
                          no HaMeR front-end options, branch_layers >= 1.
    """
    STREAM_ORDER = ("body_hands", "face", "hamer", "cues")

    def __init__(self, in_channels, num_vertices, num_classes=3, d_model=256, n_layers=4,
                 dropout=0.2, stgcn_channels=64,
                 use_stream_body_hands=True, use_stream_face=False, use_stream_hamer=False,
                 fusion="concat", body_hands_proj_dim=256, face_proj_dim=256, hamer_proj_dim=256,
                 hamer_dim=None, encoder="bilstm", nhead=8, dim_feedforward=None,
                 pos_encoding="sinusoidal", transformer_norm="post", rope_base=10000.0,
                 face_channels=None, attn_layers=1,
                 use_stream_cues=False, cue_dim=None, cue_proj_dim=128, cue_temporal_kernel=1,
                 vertex_pooling="flatten", hamer_rep="matrix", hamer_mask=False, hamer_motion=False,
                 hamer_motion_lag=1, hamer_temporal_kernel=1, stream_dropout=0.0,
                 change_point_scales=None, stream_encoder="stgcn", stream_encoder_layers=2,
                 blockgcn_groups=8, blockgcn_ph=True, skate_local_frames=32,
                 aux_heads=None, aux_temporal_kernel=9, film_cue_idx=None,
                 stgcn_temporal_dilations=None, hamer_temporal_layers=1, hamer_temporal_dilations=None,
                 sign_head=False, sign_cascade=None, sign_cascade_detach=False, sign_cascade_dim=32,
                 sign_level=False, sign_level_pred_p=0.0, sign_level_tol=4, sign_level_min_dist=3,
                 sign_level_pos_weight=3.0, attn_ff_mult=2, attn_dropout=0.1, unet_stage=True,
                 hamer_encoder="mlp", hamer_tree_channels=64, hamer_tree_layers=2,
                 body_stream_hands=True, hamer_proto_k=32, hamer_proto_init=None,
                 face_encoder=None, face_region_dilations=None,
                 body_split=None, hand_proj_dim=64, hand_mirror_channels=(0,),
                 branch_layers=1, fusion_layers=1,
                 balance_heads=None, balance_head_hidden=None, balance_head_layers=1,
                 balance_head_detach=False, cue_groups=None, early_fusion=False, early_fusion_dim=None):
        super().__init__()
        if stream_encoder not in STREAM_ENCODERS:
            raise ValueError(f"stream_encoder must be one of {STREAM_ENCODERS}, got '{stream_encoder}'.")
        self.stream_encoder = stream_encoder
        enc_opts = dict(blockgcn_groups=blockgcn_groups, blockgcn_ph=blockgcn_ph,
                        skate_local_frames=skate_local_frames)

        def graph_encoder(c_in, A, parts):
            """Keypoint stream encoder: the original 2 ST-GCN blocks, or an alternative
            (src/skeleton_encoders.py) with the same in/out shape and width."""
            if stream_encoder in ("stgcn", "tcn"):
                # "tcn": identical blocks, adjacency = identity -> temporal conv only, no graph
                A_use = np.eye(np.asarray(A).shape[0]) if stream_encoder == "tcn" else A
                # one ST-GCN block per dilation; default (1, 1) = the original 2 blocks (17 frames)
                dil = [int(d) for d in (stgcn_temporal_dilations or (1, 1))]
                return nn.Sequential(*[STGCNBlock(c_in if i == 0 else stgcn_channels, stgcn_channels, A_use,
                                                  temporal_dilation=d) for i, d in enumerate(dil)])
            if stgcn_temporal_dilations:
                raise ValueError(f"stgcn_temporal_dilations is implemented for stream_encoder 'stgcn' / 'tcn', "
                                 f"not '{stream_encoder}'.")
            return build_stream_encoder(stream_encoder, c_in, A, parts, stgcn_channels,
                                        int(stream_encoder_layers), dropout=0.0, **enc_opts)
        if fusion not in ("concat", "gated_sum"):
            raise ValueError(f"fusion must be 'concat' or 'gated_sum', got '{fusion}'.")
        if encoder not in ("bilstm", "transformer", "bilstm_attn", "unet_rope"):
            raise ValueError(f"encoder must be 'bilstm', 'transformer', 'bilstm_attn' or 'unet_rope', got '{encoder}'.")
        self.streams = [name for name, on in zip(self.STREAM_ORDER,
                                                 (use_stream_body_hands, use_stream_face, use_stream_hamer,
                                                  use_stream_cues)) if on]
        if not self.streams:
            raise ValueError("At least one stream must be on (use_stream_body_hands / "
                             "use_stream_face / use_stream_hamer / use_stream_cues).")
        self.fusion = fusion
        self.encoder_type = encoder
        self.d_model = d_model
        self.vertex_pooling = vertex_pooling
        if vertex_pooling not in ("flatten", "part_mean", "part_attn"):
            raise ValueError(f"vertex_pooling must be 'flatten', 'part_mean' or 'part_attn', got '{vertex_pooling}'.")
        self.stream_dropout = float(stream_dropout)

        if int(branch_layers) < 0 or int(fusion_layers) < 1:
            raise ValueError("branch_layers must be >= 0 and fusion_layers >= 1.")
        self.no_branch = int(branch_layers) == 0
        if self.no_branch and (fusion != "concat" or body_split or int(hamer_temporal_kernel) > 1):
            raise ValueError("branch_layers=0 needs fusion='concat', no body_split and hamer_temporal_kernel <= 1.")
        self._branch_in = []

        def branch(in_dim, out_dim):
            if self.no_branch:                    # identity: the stream keeps its own width
                self._branch_in.append(int(in_dim))
                return nn.Identity()
            # branch_layers = 1: the original single layer (same module layout, old checkpoints load)
            layers = [nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU(), nn.Dropout(dropout)]
            for _ in range(int(branch_layers) - 1):
                layers += [nn.Linear(out_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU(), nn.Dropout(dropout)]
            return nn.Sequential(*layers)

        out_dims = {
            "body_hands": body_hands_proj_dim, "face": face_proj_dim, "hamer": hamer_proj_dim,
            "cues": cue_proj_dim,
        } if fusion == "concat" else {name: d_model for name in self.STREAM_ORDER}

        self.branches = nn.ModuleDict()

        # early fusion: one shared keypoint encoder + one shared branch, as the single stream "early"
        self.early_fusion = bool(early_fusion)
        if self.early_fusion:
            bad = []
            if fusion != "concat":
                bad.append("fusion='concat'")
            if "body_hands" not in self.streams:
                bad.append("the body_hands stream")
            if "cues" in self.streams:
                bad.append("no cue stream")
            if body_split or not body_stream_hands:
                bad.append("no body_split / body_stream_hands=True")
            if stream_encoder not in ("stgcn", "tcn") or vertex_pooling != "flatten":
                bad.append("stream_encoder 'stgcn'/'tcn' with vertex_pooling 'flatten'")
            if self.no_branch:
                bad.append("branch_layers >= 1")
            if (hamer_rep != "matrix" or hamer_mask or hamer_motion or int(hamer_temporal_kernel) > 1
                    or hamer_encoder != "mlp"):
                bad.append("no HaMeR front-end options")
            if bad:
                raise ValueError("early_fusion needs " + ", ".join(bad) + ".")
            self.ef_streams = list(self.streams)
            self.ef_vertices = num_vertices if "face" in self.streams else 65
            if num_vertices < self.ef_vertices or self.ef_vertices < 65:
                raise ValueError(f"early_fusion: num_vertices={num_vertices} does not hold the keypoints.")
            self.ef_hamer = 0
            if "hamer" in self.streams:
                if hamer_dim is None:
                    raise ValueError("hamer stream is on but hamer_dim is None -- set use_hamer_features=True.")
                self.ef_hamer = int(hamer_dim)
                self.hamer_dim = hamer_dim
            self.early_stgcn = graph_encoder(in_channels, SkeletonGraph(num_vertices=self.ef_vertices).A, None)
            ef_in = self.ef_vertices * stgcn_channels + self.ef_hamer
            ef_dim = int(early_fusion_dim) if early_fusion_dim else int(sum(out_dims[s] for s in self.ef_streams))
            self.branches["early"] = branch(ef_in, ef_dim)
            out_dims["early"] = ef_dim
            self.streams = ["early"]           # every per-stream block below is skipped

        # body_stream_hands=False (TAILORED_ENCODER_STUDY): the body stream reads only the 23 pose vertices
        # body_split (STRUCTURE_STUDY): pose + separate hand encoders inside the body_hands stream
        if body_split not in (None, "hands", "hands_shared"):
            raise ValueError(f"body_split must be None, 'hands' or 'hands_shared', got '{body_split}'.")
        if body_split:
            if not body_stream_hands:
                raise ValueError("body_split splits the hand keypoints off; it cannot be combined with "
                                 "body_stream_hands=False.")
            if stream_encoder not in ("stgcn", "tcn") or vertex_pooling != "flatten" or fusion != "concat":
                raise ValueError("body_split is implemented for stream_encoder 'stgcn' / 'tcn', vertex_pooling "
                                 "'flatten' and fusion 'concat' only.")
        self.body_split = body_split
        self.hand_mirror_channels = [int(c) for c in hand_mirror_channels]
        self.n_body_vertices = 65 if (body_stream_hands and not body_split) else 23
        if "body_hands" in self.streams:
            if num_vertices < 65:
                raise ValueError(f"body_hands stream needs the 65 body+hand vertices (num_vertices={num_vertices}).")
            if self.n_body_vertices == 65:
                A_bh = SkeletonGraph(num_vertices=65).A
            else:
                if stream_encoder not in ("stgcn", "tcn") or vertex_pooling != "flatten":
                    raise ValueError("body_stream_hands=False is implemented for stream_encoder 'stgcn' / 'tcn' "
                                     "with vertex_pooling 'flatten' only.")
                A_bh = SkeletonGraph(num_vertices=65).A_body                  # pose sub-graph, 23 vertices
            self.body_hands_stgcn = graph_encoder(in_channels, A_bh, SKATE_BODY_PARTS)
            if vertex_pooling == "flatten":
                bh_in = self.n_body_vertices * stgcn_channels
            else:
                self.body_hands_pool = VertexPooling(stgcn_channels, BODY_PARTS, vertex_pooling)
                bh_in = self.body_hands_pool.out_dim
            self.branches["body_hands"] = branch(bh_in, out_dims["body_hands"])
            if body_split:
                g65 = SkeletonGraph(num_vertices=65)
                if body_split == "hands":
                    self.lhand_stgcn = graph_encoder(in_channels, g65.A_lh, None)
                    self.rhand_stgcn = graph_encoder(in_channels, g65.A_rh, None)
                    self.hand_branches = nn.ModuleDict({side: branch(21 * stgcn_channels, int(hand_proj_dim))
                                                        for side in ("left", "right")})
                else:
                    self.hand_stgcn = graph_encoder(in_channels, g65.A_rh, None)   # same tree as A_lh
                    self.hand_branch = branch(21 * stgcn_channels, int(hand_proj_dim))
                out_dims["body_hands"] = out_dims["body_hands"] + 2 * int(hand_proj_dim)

        if "face" in self.streams:
            self.num_face = num_vertices - 65
            if self.num_face <= 0:
                raise ValueError("face stream is on but the input has no face vertices -- set "
                                 "use_face_keypoints=True (the queue does this for multistream models).")
            A_face = SkeletonGraph(num_vertices=self.num_face, face_only=True).A
            # face_channels: which input channels carry face data (2D face: x and y only).
            # None = all channels (legacy 3D face runs).
            self.face_channels = list(face_channels) if face_channels is not None else None
            face_in = len(self.face_channels) if self.face_channels is not None else in_channels
            if face_encoder not in (None, "regions"):
                raise ValueError(f"face_encoder must be None (= stream_encoder) or 'regions', got '{face_encoder}'.")
            if face_encoder == "regions":
                if stgcn_temporal_dilations:
                    raise ValueError("face_encoder 'regions' sets its own dilations (face_region_dilations); "
                                     "leave stgcn_temporal_dilations unset.")
                self.face_stgcn = FaceRegionEncoder(face_in, stgcn_channels, self.num_face,
                                                    dilations=face_region_dilations)
            else:
                if face_region_dilations:
                    raise ValueError("face_region_dilations needs face_encoder='regions'.")
                self.face_stgcn = graph_encoder(
                    face_in, A_face,
                    [idx for _, idx in face_parts(face_subset_for_vertex_count(self.num_face))]
                    if stream_encoder == "skateformer" else None)
            if vertex_pooling == "flatten":
                face_in_dim = self.num_face * stgcn_channels
            else:
                self.face_pool = VertexPooling(stgcn_channels, face_parts(face_subset_for_vertex_count(self.num_face)),
                                               vertex_pooling)
                face_in_dim = self.face_pool.out_dim
            self.branches["face"] = branch(face_in_dim, out_dims["face"])

        if "hamer" in self.streams:
            if hamer_dim is None:
                raise ValueError("hamer stream is on but hamer_dim is None -- set use_hamer_features=True.")
            self.hamer_dim = hamer_dim
            hamer_in = hamer_dim
            # hamer_encoder (HAMER_ENCODER_STUDY): "mlp" = the original per-frame branch on the flat vector;
            # "tree" / "joint" = HandTreeEncoder (ST-GCN per hand over the MANO tree / per joint only) before it
            if hamer_encoder not in ("mlp", "tree", "joint", "proto", "proto_linear"):
                raise ValueError(f"hamer_encoder must be 'mlp', 'tree', 'joint', 'proto' or 'proto_linear', "
                                 f"got '{hamer_encoder}'.")
            if hamer_encoder != "mlp":
                if hamer_rep != "matrix" or hamer_mask or hamer_motion or int(hamer_temporal_kernel) > 1:
                    raise ValueError(f"hamer_encoder '{hamer_encoder}' has its own rotation / mask / temporal "
                                     "processing; leave hamer_rep / hamer_mask / hamer_motion / "
                                     "hamer_temporal_kernel at their defaults.")
            if hamer_encoder in ("proto", "proto_linear"):
                # TAILORED_ENCODER_STUDY: prototype handshapes (or the Linear control) + per-hand temporal blocks
                self.hamer_shape = HandShapePrototypeEncoder(
                    "proto" if hamer_encoder == "proto" else "linear", int(hamer_proto_k),
                    int(hamer_tree_channels), int(hamer_tree_layers),
                    init_path=hamer_proto_init if hamer_encoder == "proto" else None)
                hamer_in = self.hamer_shape.out_dim
            elif hamer_encoder != "mlp":
                self.hamer_tree = HandTreeEncoder(hamer_encoder, int(hamer_tree_channels), int(hamer_tree_layers))
                hamer_in = self.hamer_tree.out_dim
            elif hamer_rep != "matrix" or hamer_mask or hamer_motion:
                self.hamer_frontend = HaMeRFrontEnd(hamer_dim, rep=hamer_rep, mask=hamer_mask,
                                                    motion=hamer_motion, motion_lag=hamer_motion_lag)
                hamer_in = self.hamer_frontend.out_dim
            self.branches["hamer"] = branch(hamer_in, out_dims["hamer"])
            if int(hamer_temporal_kernel) > 1:
                # hamer_temporal_dilations (one block each) or hamer_temporal_layers blocks of dilation 1.
                # One undilated block keeps the original module (old checkpoints load unchanged).
                h_dil = [int(d) for d in (hamer_temporal_dilations or [1] * max(1, int(hamer_temporal_layers)))]
                if h_dil == [1]:
                    self.hamer_temporal = TemporalResidual(out_dims["hamer"], hamer_temporal_kernel, dropout)
                else:
                    self.hamer_temporal = nn.Sequential(*[
                        TemporalResidual(out_dims["hamer"], hamer_temporal_kernel, dropout, dilation=d) for d in h_dil])
            elif hamer_temporal_dilations or int(hamer_temporal_layers) > 1:
                raise ValueError("hamer_temporal_layers / hamer_temporal_dilations need hamer_temporal_kernel > 1.")

        if "cues" in self.streams:
            if not cue_dim:
                raise ValueError("cues stream is on but cue_dim is not set -- set use_cue_features=True.")
            self.cue_dim = cue_dim
            self.cue_temporal_kernel = int(cue_temporal_kernel)
            if self.cue_temporal_kernel > 1:
                k = self.cue_temporal_kernel | 1
                self.cue_temporal = nn.Conv1d(cue_dim, cue_dim, k, padding=k // 2, groups=cue_dim)
                nn.init.zeros_(self.cue_temporal.weight)   # starts as identity (residual)
                nn.init.zeros_(self.cue_temporal.bias)
            if cue_groups:
                # feature-specific encoders inside the cue stream (GroupedCueBranch)
                if fusion != "concat" or self.no_branch:
                    raise ValueError("cue_groups needs fusion='concat' and branch MLPs (branch_layers >= 1).")
                covered = sorted(int(j) for idx, _ in cue_groups for j in idx)
                if covered != list(range(int(cue_dim))):
                    raise ValueError(f"cue_groups must cover each of the {cue_dim} cue channels exactly once.")
                self.branches["cues"] = GroupedCueBranch(cue_groups, dropout=dropout,
                                                         branch_layers=int(branch_layers))
                out_dims["cues"] = self.branches["cues"].out_dim
            else:
                self.branches["cues"] = branch(cue_dim, out_dims["cues"])

        if self.no_branch:                        # stream widths = their raw output sizes, in build order
            if len(self._branch_in) != len(self.branches):
                raise RuntimeError("branch_layers=0: could not match stream widths to streams.")
            for name, d in zip(self.branches.keys(), self._branch_in):
                out_dims[name] = d
        if fusion == "concat":
            self.stream_dims = {name: out_dims[name] for name in self.streams}
            self.concat_dim = sum(self.stream_dims.values())
            fl = [nn.Linear(self.concat_dim, d_model), nn.LayerNorm(d_model), nn.ReLU(), nn.Dropout(dropout)]
            for _ in range(int(fusion_layers) - 1):     # fusion_layers = 1: the original projection
                fl += [nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.ReLU(), nn.Dropout(dropout)]
            self.fusion_proj = nn.Sequential(*fl)
        else:
            self.stream_dims = {name: d_model for name in self.streams}
            self.gates = nn.Parameter(torch.ones(len(self.streams)))
            self.fusion_norm = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout))

        if change_point_scales:
            self.change_point = ChangePointLayer(d_model, change_point_scales, dropout)

        # Idea A3: FiLM conditioning on video-level cues (identity at initialization)
        self.film_cue_idx = [int(i) for i in film_cue_idx] if film_cue_idx else None
        if self.film_cue_idx:
            if "cues" not in self.streams:
                raise ValueError("film_cue_idx needs the cue stream (use_stream_cues=True).")
            if max(self.film_cue_idx) >= self.cue_dim or min(self.film_cue_idx) < 0:
                raise ValueError(f"film_cue_idx {self.film_cue_idx} out of range for {self.cue_dim} cue channels.")
            self.film = nn.Sequential(nn.Linear(len(self.film_cue_idx), 64), nn.GELU(), nn.Linear(64, 2 * d_model))
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)

        # Idea B: stream-specific auxiliary heads (only created when requested)
        self.aux_streams = {}
        self._aux_logits = {}
        if aux_heads:
            self.aux_heads = nn.ModuleDict()
            k = int(aux_temporal_kernel) | 1
            for task, spec in aux_heads.items():
                stream, n_cls = spec["stream"], int(spec["classes"])
                if stream == "fused":
                    dim = d_model
                elif stream == "sequence":                 # on the encoder output, like the BIO classifier
                    dim = d_model * 2 if encoder == "bilstm" else d_model
                elif stream in self.streams:
                    dim = self.stream_dims[stream]
                else:
                    raise ValueError(f"aux head '{task}' sits on stream '{stream}', which is off "
                                     f"(streams: {self.streams}, 'fused' or 'sequence').")
                self.aux_heads[task] = nn.Sequential(
                    nn.Conv1d(dim, dim, k, padding=k // 2, groups=dim), nn.GELU(), nn.Conv1d(dim, n_cls, 1))
                self.aux_streams[task] = stream

        if encoder == "bilstm":
            self.lstm = nn.LSTM(input_size=d_model, hidden_size=d_model, num_layers=n_layers,
                                batch_first=True, dropout=dropout if n_layers > 1 else 0, bidirectional=True)
            self.classifier = nn.Linear(d_model * 2, num_classes)
        elif encoder == "unet_rope":
            # The temporal part of Moryossef et al.'s 2026 model (src/moryossef2026.py): stage-2 UNet over
            # time (each of the d_model units as a 1-channel signal) -> RMSNorm -> n_layers pre-norm RoPE
            # layers (FFN d_model * attn_ff_mult, dropout attn_dropout); unet_stage=False: RoPE layers only
            if d_model % nhead != 0:
                raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead}).")
            self.unet_rope = UNetRoPETemporalEncoder(d_model, n_layers, nhead, int(attn_ff_mult),
                                                     float(attn_dropout), rope_base, unet=bool(unet_stage))
            self.classifier = nn.Linear(d_model, num_classes)
        elif encoder == "bilstm_attn":
            # BiLSTM followed by `attn_layers` self-attention layers. RoPE / ALiBi only exist
            # inside attention, so position encodings are compared on this attention head;
            # the BiLSTM below it already supplies order, which "none" relies on.
            if d_model % nhead != 0:
                raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead}).")
            self.lstm = nn.LSTM(input_size=d_model, hidden_size=d_model, num_layers=n_layers,
                                batch_first=True, dropout=dropout if n_layers > 1 else 0, bidirectional=True)
            self.lstm_proj = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Dropout(dropout))
            self.pos_encoding = pos_encoding
            self.legacy_encoder = False
            self.rel_encoder = RelPosTransformerEncoder(
                d_model, nhead, attn_layers, dim_feedforward or d_model * 4, dropout,
                pos_encoding=pos_encoding, norm=transformer_norm, rope_base=rope_base)
            self.classifier = nn.Linear(d_model, num_classes)
        else:
            if d_model % nhead != 0:
                raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead}).")
            self.pos_encoding = pos_encoding
            # sinusoidal + post-norm = the original PyTorch encoder (old checkpoints keep loading);
            # every other combination uses RelPosTransformerEncoder.
            self.legacy_encoder = (pos_encoding == "sinusoidal" and transformer_norm == "post")
            if self.legacy_encoder:
                self.pos_encoder = PositionalEncoding(d_model, dropout)
                layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                   dim_feedforward=dim_feedforward or d_model * 4,
                                                   dropout=dropout, batch_first=True)
                self.transformer_encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
            else:
                self.rel_encoder = RelPosTransformerEncoder(
                    d_model, nhead, n_layers, dim_feedforward or d_model * 4, dropout,
                    pos_encoding=pos_encoding, norm=transformer_norm, rope_base=rope_base)
            self.classifier = nn.Linear(d_model, num_classes)

        # ---- sign head and what the phrase decision may take from it (SIGN_HEAD_STUDY) ----------
        #   sign_head            O/I/B sign classifier on the encoder output, next to the phrase
        #                        classifier (logits in self._sign_logits; the loss is in train_phrase.py)
        #   sign_cascade         "probs": the phrase classifier also reads the sign probabilities
        #                        (through a k=9 temporal conv); "tempo": + soft pause features from
        #                        them (src/sign_cascade.py). sign_cascade_detach: no phrase gradient
        #                        into the sign head through this path
        #   sign_level           phrase starts decided per predicted SIGN by a BiLSTM over the signs;
        #                        trained on gold sign starts with prob 1 - sign_level_pred_p
        #                        (teacher forcing), always on predicted ones at evaluation
        if sign_cascade not in (None, "probs", "tempo"):
            raise ValueError(f"sign_cascade must be None, 'probs' or 'tempo', got '{sign_cascade}'.")
        if (sign_cascade or sign_level) and not sign_head:
            raise ValueError("sign_cascade / sign_level need sign_head=True.")
        seq_dim = d_model * 2 if encoder == "bilstm" else d_model
        self.sign_head = bool(sign_head)
        self.sign_cascade = sign_cascade
        self.sign_cascade_detach = bool(sign_cascade_detach)
        self.sign_level = bool(sign_level)
        self.sign_level_pred_p = float(sign_level_pred_p)
        self.sign_level_tol = int(sign_level_tol)
        self.sign_level_min_dist = int(sign_level_min_dist)
        self.sign_level_pos_weight = float(sign_level_pos_weight)
        if self.sign_head:
            self.sign_classifier = nn.Linear(seq_dim, 3)
        if sign_cascade:
            f_in = TEMPO_DIM if sign_cascade == "tempo" else 3
            self.sign_feat = nn.Sequential(nn.Conv1d(f_in, int(sign_cascade_dim), 9, padding=4), nn.GELU())
            self.classifier = nn.Linear(seq_dim + int(sign_cascade_dim), num_classes)
        if self.sign_level:
            self.sign_level_decoder = SignLevelDecoder(seq_dim, dropout=dropout)
        self._sign_logits = None
        self._extra_losses = {}
        self._targets = None

        self._capture = None   # callable(stream_inputs, stream_contributions) for diagnostics
        self._ablation = None  # (stream_name, constant vector) or a list of them, for diagnostics
        # balance_study: callable(z dict) -> z dict applied to the stream features right before the
        # fusion (training-time masking / mean replacement / detaching). None = the original model.
        self._stream_override = None

        # balance_study (modality-imbalance methods): one small BIO head per listed stream on its branch
        # output. Training only -- never part of the prediction. Created LAST, so every other module gets
        # exactly the initialisation it gets without them, and only when requested, so older checkpoints
        # load unchanged. balance_head_detach=True: the heads only monitor (no gradient into the streams).
        self.bal_head_streams = []
        self.bal_head_detach = bool(balance_head_detach)
        self._bal_logits = {}
        if balance_heads:
            from balance_study.heads import StreamBIOHead
            self.bal_heads = nn.ModuleDict()
            for s in balance_heads:
                if s not in self.streams:
                    raise ValueError(f"balance head on stream '{s}', which is off (streams: {self.streams}).")
                self.bal_heads[s] = StreamBIOHead(self.stream_dims[s], int(balance_head_hidden or d_model),
                                                  int(balance_head_layers), dropout=dropout,
                                                  num_classes=num_classes)
            self.bal_head_streams = list(balance_heads)

    def set_targets(self, phrase=None, sign=None):
        """Training only (sign_level): hard phrase / sign BIO targets (B, T) of the NEXT forward pass."""
        self._targets = {"phrase": phrase, "sign": sign}

    # ---- diagnostics hooks (used by check_stream_balance.py) ----------------
    def set_capture(self, fn):
        self._capture = fn

    def set_ablation(self, stream_name=None, value=None):
        self._ablation = None if stream_name is None else (stream_name, value)

    def set_ablations(self, pairs=None):
        """Several streams at once: [(stream_name, constant vector), ...]; None / [] = off."""
        self._ablation = list(pairs) if pairs else None

    def stream_gates(self):
        """Gated-sum only: {stream: gate value}."""
        if self.fusion != "gated_sum":
            return {}
        return {name: float(g) for name, g in zip(self.streams, self.gates.detach().cpu())}

    # ---- forward ------------------------------------------------------------
    def _graph_stream(self, stgcn, x, pool=None):
        B, C, T, V = x.shape
        h = stgcn(x)                                   # (B, stgcn_channels, T, V)
        if pool is not None:
            return pool(h)                             # (B, T, parts * stgcn_channels)
        return h.permute(0, 2, 3, 1).reshape(B, T, -1)  # (B, T, V * stgcn_channels)

    def forward(self, x, hamer=None, dinov2=None, cues=None):
        # Two halves (balance_study calls them separately, e.g. to decode one set of stream features
        # several times with different streams masked); together they are the original forward.
        z, cues_in, aux_logits = self._encode_streams(x, hamer=hamer, dinov2=dinov2, cues=cues)
        return self._decode_streams(z, cues_in, aux_logits)

    def _encode_streams(self, x, hamer=None, dinov2=None, cues=None):
        """Stream encoders + branches (+ per-stream auxiliary / balance heads). Returns (z, cues_in, aux_logits)."""
        B, C, T, V = x.shape
        z = {}
        if self.early_fusion:                    # one shared encoder + branch over all modalities
            parts = [self._graph_stream(self.early_stgcn, x[..., :self.ef_vertices])]
            if self.ef_hamer:
                if hamer is None:
                    raise ValueError("hamer stream is on but forward() got no `hamer` tensor.")
                parts.append(hamer.permute(0, 2, 1).to(parts[0].dtype))
            z["early"] = self.branches["early"](torch.cat(parts, dim=-1))
            self._bal_logits = {}
            return z, cues, {}
        if "body_hands" in self.streams:
            z["body_hands"] = self.branches["body_hands"](self._graph_stream(
                self.body_hands_stgcn, x[..., :self.n_body_vertices], getattr(self, "body_hands_pool", None)))
            if self.body_split:                                   # pose | left hand | right hand
                xl, xr = x[..., 23:44], x[..., 44:65]
                if self.body_split == "hands":
                    zl = self.hand_branches["left"](self._graph_stream(self.lhand_stgcn, xl))
                    zr = self.hand_branches["right"](self._graph_stream(self.rhand_stgcn, xr))
                else:                                             # one encoder, left hand mirrored
                    xl = xl.clone()
                    xl[:, self.hand_mirror_channels] = -xl[:, self.hand_mirror_channels]
                    zl = self.hand_branch(self._graph_stream(self.hand_stgcn, xl))
                    zr = self.hand_branch(self._graph_stream(self.hand_stgcn, xr))
                z["body_hands"] = torch.cat([z["body_hands"], zl, zr], dim=-1)
        if "face" in self.streams:
            xf = x[..., 65:]
            if self.face_channels is not None:
                xf = xf[:, self.face_channels]
            z["face"] = self.branches["face"](self._graph_stream(self.face_stgcn, xf,
                                                                 getattr(self, "face_pool", None)))
        if "hamer" in self.streams:
            if hamer is None:
                raise ValueError("hamer stream is on but forward() got no `hamer` tensor.")
            if hasattr(self, "hamer_shape"):
                z["hamer"] = self.branches["hamer"](self.hamer_shape(hamer))      # (B, T, dim)
            elif hasattr(self, "hamer_tree"):
                z["hamer"] = self.branches["hamer"](self.hamer_tree(hamer))       # (B, T, dim)
            elif hasattr(self, "hamer_frontend"):
                z["hamer"] = self.branches["hamer"](self.hamer_frontend(hamer))   # (B, T, dim)
            else:
                z["hamer"] = self.branches["hamer"](hamer.permute(0, 2, 1))       # (B, T, dim)
            if hasattr(self, "hamer_temporal"):
                z["hamer"] = self.hamer_temporal(z["hamer"])
        cues_in = cues
        if "cues" in self.streams:
            if cues is None:
                raise ValueError("cues stream is on but forward() got no `cues` tensor.")
            if self.cue_temporal_kernel > 1:
                cues = cues + self.cue_temporal(cues)                     # (B, C, T)
            z["cues"] = self.branches["cues"](cues.permute(0, 2, 1))      # (B, T, cue_proj_dim)

        # auxiliary heads on the stream branches: before stream dropout / ablation, so the
        # auxiliary loss never sees a zeroed stream
        aux_logits = {}
        for task, stream in self.aux_streams.items():
            if stream not in ("fused", "sequence"):
                aux_logits[task] = self.aux_heads[task](z[stream].transpose(1, 2))   # (B, C, T)

        # balance_study heads: training only, on the unmasked stream features
        self._bal_logits = {}
        if self.bal_head_streams and self.training:
            for s in self.bal_head_streams:
                self._bal_logits[s] = self.bal_heads[s](z[s].detach() if self.bal_head_detach else z[s])
        return z, cues_in, aux_logits

    def _decode_streams(self, z, cues_in, aux_logits):
        """Stream dropout / ablation / override, fusion, temporal encoder, heads. Returns (logits, emb).
        Never modifies the caller's dicts, so the same z can be decoded several times."""
        z = dict(z)
        aux_logits = dict(aux_logits)
        first = next(iter(z.values()))
        B = first.shape[0]
        if self.training and self.stream_dropout > 0 and len(self.streams) > 1:
            keep = (torch.rand(B, len(self.streams), device=first.device) >= self.stream_dropout)
            none_kept = ~keep.any(dim=1)
            if none_kept.any():   # never drop every stream of a sample: keep one at random
                pick = torch.randint(len(self.streams), (int(none_kept.sum()),), device=first.device)
                keep[none_kept.nonzero(as_tuple=True)[0], pick] = True
            for j, name in enumerate(self.streams):
                z[name] = z[name] * keep[:, j].to(z[name].dtype)[:, None, None]

        if self._ablation is not None:
            for name, value in (self._ablation if isinstance(self._ablation, list) else [self._ablation]):
                z[name] = value.to(z[name].dtype).expand_as(z[name])

        if self._stream_override is not None:
            z = self._stream_override(z)

        if self.fusion == "concat":
            cat = torch.cat([z[name] for name in self.streams], dim=-1)
            fused = self.fusion_proj(cat)
            if self._capture is not None:
                W = self.fusion_proj[0].weight
                contrib, start = {}, 0
                for name in self.streams:
                    d = self.stream_dims[name]
                    contrib[name] = z[name] @ W[:, start:start + d].T
                    start += d
                self._capture(z, contrib)
        else:
            contrib = {name: g * z[name] for name, g in zip(self.streams, self.gates)}
            fused = self.fusion_norm(sum(contrib.values()))
            if self._capture is not None:
                self._capture(z, contrib)

        if self.film_cue_idx:
            v = cues_in[:, self.film_cue_idx, 0].to(fused.dtype)              # (B, n_film), constant per video
            gamma, beta = self.film(v).chunk(2, dim=-1)
            fused = fused * (1 + gamma[:, None]) + beta[:, None]
        for task, stream in self.aux_streams.items():
            if stream == "fused":
                aux_logits[task] = self.aux_heads[task](fused.transpose(1, 2))
        self._aux_logits = aux_logits

        if hasattr(self, "change_point"):
            fused = self.change_point(fused)

        if self.encoder_type == "bilstm":
            emb, _ = self.lstm(fused)
        elif self.encoder_type == "unet_rope":
            emb = self.unet_rope(fused)
        elif self.encoder_type == "bilstm_attn":
            h, _ = self.lstm(fused)
            emb = self.rel_encoder(self.lstm_proj(h))
        elif self.legacy_encoder:
            emb = self.transformer_encoder(self.pos_encoder(fused))
        else:
            emb = self.rel_encoder(fused)

        self._extra_losses = {}
        self._sign_logits = None
        if self.sign_head:
            self._sign_logits = self.sign_classifier(emb).permute(0, 2, 1)          # (B, 3, T)
        if self.sign_cascade:
            sp = torch.softmax(self._sign_logits.float(), dim=1)
            if self.sign_cascade_detach:
                sp = sp.detach()
            f = soft_tempo_features(sp) if self.sign_cascade == "tempo" else sp
            g = self.sign_feat(f.to(emb.dtype)).transpose(1, 2)                    # (B, T, cascade_dim)
            logits = self.classifier(torch.cat([emb, g], dim=-1))
        else:
            logits = self.classifier(emb)
        logits = logits.permute(0, 2, 1)
        for task, stream in self.aux_streams.items():
            if stream == "sequence":
                aux_logits[task] = self.aux_heads[task](emb.transpose(1, 2))

        if self.sign_level:
            tg = self._targets or {}
            self._targets = None
            use_gold = (self.training and tg.get("sign") is not None
                        and torch.rand(1).item() >= self.sign_level_pred_p)
            starts = (starts_from_labels(tg["sign"]) if use_gold
                      else starts_from_logits(self._sign_logits, self.sign_level_min_dist))
            tempo = soft_tempo_features(torch.softmax(self._sign_logits.float(), dim=1).detach())
            seg = self.sign_level_decoder(emb, tempo.to(emb.dtype), starts)
            if self.training and tg.get("phrase") is not None:
                lg, y = torch.cat(seg), torch.cat(segment_targets(starts, tg["phrase"], self.sign_level_tol))
                if len(lg):
                    self._extra_losses["sign_level"] = nn.functional.binary_cross_entropy_with_logits(
                        lg.float(), y, pos_weight=torch.tensor(self.sign_level_pos_weight, device=lg.device))
            if not self.training:
                # P(B) only at predicted sign starts (= the sign-level decision), O / I from the frame head
                logits = combine_with_frames(logits, starts, seg)
        return logits, emb.permute(0, 2, 1)


class MultiStream_BiLSTM(MultiStreamSegmenter):
    def __init__(self, **kwargs):
        kwargs.pop("encoder", None)
        super().__init__(encoder="bilstm", **kwargs)


class MultiStream_Transformer(MultiStreamSegmenter):
    def __init__(self, **kwargs):
        kwargs.pop("encoder", None)
        super().__init__(encoder="transformer", **kwargs)


class MultiStream_BiLSTMAttn(MultiStreamSegmenter):
    """BiLSTM + self-attention layer(s) on top, with a selectable position encoding."""
    def __init__(self, **kwargs):
        kwargs.pop("encoder", None)
        super().__init__(encoder="bilstm_attn", **kwargs)


class MultiStream_UNetRoPE(MultiStreamSegmenter):
    """Multi-stream front-end + the temporal part of the 2026 model (UNet over time + RoPE transformer)."""
    def __init__(self, **kwargs):
        kwargs.pop("encoder", None)
        super().__init__(encoder="unet_rope", **kwargs)
