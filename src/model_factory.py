"""
Single source of truth for building a model from a run's config.

Used by BOTH train_phrase.py and evaluate_phrase.py, so an evaluated model is
always constructed with exactly the same hyperparameters (d_model, n_layers,
nhead, dim_feedforward, mamba settings, latent_dim, hamer_dim, dinov2_dim, ...)
as the one that was trained. The logic is moved here unchanged from
train_phrase.py.
"""
import inspect
import json
import os

from src.models import (PureMambaBaseline, BiMambaBaseline, STGCN_Mamba, STGCN_MLP_Mamba,
                        STGCN_BiMamba, Decoupled_STGCN_Mamba, BiLSTM_Baseline, STGCN_BiLSTM,
                        TransformerBaseline, STGCN_Transformer, Latent_STGCN_Mamba,
                        CTRGCN_Mamba, InfoGCN_Mamba, ShiftGCN_Mamba, SpatialTransformer_Mamba,
                        HDGCN_Mamba, HyperSign_Mamba, STGCN_HybridSequential, STGCN_HybridParallel,
                        MultiStreamSegmenter, MultiStream_BiLSTM, MultiStream_Transformer,
                        MultiStream_BiLSTMAttn, MultiStream_UNetRoPE, Moryossef2023_BiLSTM)
from src.moryossef2026 import Moryossef2026
# fusion study (fusion_study/): frame-wise gate, time-lagged face, late fusion, face FiLM
from fusion_study.models_fusion import MultiStream_Fusion, fusion_model_kwargs

MODEL_REGISTRY = {
    "pure_mamba": PureMambaBaseline,
    "bi_mamba": BiMambaBaseline,
    "stgcn_mamba": STGCN_Mamba,
    "stgcn_mlp_mamba": STGCN_MLP_Mamba,
    "stgcn_bimamba": STGCN_BiMamba,
    "decoupled_stgcn_mamba": Decoupled_STGCN_Mamba,
    "bilstm_baseline": BiLSTM_Baseline,
    "stgcn_bilstm": STGCN_BiLSTM,
    "transformer_baseline": TransformerBaseline,
    "stgcn_transformer": STGCN_Transformer,
    "latent_stgcn_mamba": Latent_STGCN_Mamba,
    "ctrgcn_mamba": CTRGCN_Mamba,
    "infogcn_mamba": InfoGCN_Mamba,
    "shiftgcn_mamba": ShiftGCN_Mamba,
    "spatial_transformer_mamba": SpatialTransformer_Mamba,
    "hdgcn_mamba": HDGCN_Mamba,
    "hypersign_mamba": HyperSign_Mamba,
    "stgcn_hybrid_seq": STGCN_HybridSequential,
    "stgcn_hybrid_parallel": STGCN_HybridParallel,
    "multistream_bilstm": MultiStream_BiLSTM,
    "multistream_transformer": MultiStream_Transformer,
    "multistream_bilstm_attn": MultiStream_BiLSTMAttn,
    "multistream_fusion": MultiStream_Fusion,   # fusion_study/models_fusion.py (config key fusion_mode)
    # Moryossef et al. 2023 E1s / E2s (phrase head), see src/models.py
    "bilstm_2023": Moryossef2023_BiLSTM,
    # Moryossef et al. 2026 (CNN-medium-attn + RoPE), src/moryossef2026.py: the whole model, and its
    # temporal part (UNet over time + RoPE transformer) as the encoder of the multi-stream model
    "moryossef_2026": Moryossef2026,
    "multistream_unet_rope": MultiStream_UNetRoPE,
}

MULTISTREAM_MODELS = ["multistream_bilstm", "multistream_transformer", "multistream_bilstm_attn",
                      "multistream_fusion", "multistream_unet_rope"]

MAMBA_BASED_MODELS = ["pure_mamba", "bi_mamba", "stgcn_mamba", "stgcn_mlp_mamba", "stgcn_bimamba",
                      "decoupled_stgcn_mamba", "latent_stgcn_mamba", "ctrgcn_mamba", "infogcn_mamba",
                      "shiftgcn_mamba", "spatial_transformer_mamba", "hdgcn_mamba", "hypersign_mamba",
                      "stgcn_hybrid_seq", "stgcn_hybrid_parallel"]

HAMER_SUPPORTED_MODELS = ["stgcn_mamba", "latent_stgcn_mamba", "ctrgcn_mamba", "infogcn_mamba",
                          "shiftgcn_mamba", "spatial_transformer_mamba", "hdgcn_mamba", "hypersign_mamba",
                          "stgcn_bilstm", "stgcn_transformer", "bilstm_2023",
                          "stgcn_mlp_mamba", "stgcn_bimamba", "decoupled_stgcn_mamba",
                          "stgcn_hybrid_seq", "stgcn_hybrid_parallel",
                          "multistream_bilstm", "multistream_transformer", "multistream_bilstm_attn",
                          "multistream_fusion", "multistream_unet_rope", "moryossef_2026"]

# Own list (not an alias of HAMER_SUPPORTED_MODELS, so appending can't mutate it):
# the graph-free baselines also accept DINOv2, e.g. for pure_hamer + DINOv2 runs.
DINOV2_SUPPORTED_MODELS = list(HAMER_SUPPORTED_MODELS) + ["bilstm_baseline", "transformer_baseline"]


def resolve_cue_dim(config, detected_cue_dim=None):
    """Number of cue channels of the run's cue_set: config "cue_dim" > the dataset's count >
    the cue files' _names.json (so evaluation scripts need no extra argument)."""
    if config.get("cue_dim"):
        return int(config["cue_dim"])
    if detected_cue_dim:
        return int(detected_cue_dim)
    from src.cue_sets import resolve_cue_set
    from src.cue_sets import cue_names_path
    names_path = cue_names_path(config.get("cue_dir", "processed_data/cue_features"))
    file_names = None
    if os.path.exists(names_path):
        with open(names_path) as f:
            file_names = json.load(f)
    names, _ = resolve_cue_set(config.get("cue_set", "selected"), file_names)
    return len(names)


def resolve_film_cue_idx(config):
    """Idea A3: positions of config["film_cue_names"] within the run's cue_set channels."""
    from src.cue_sets import resolve_cue_set, cue_names_path
    names_path = cue_names_path(config.get("cue_dir", "processed_data/cue_features"))
    if not os.path.exists(names_path):
        raise FileNotFoundError(f"film_cue_names needs {names_path} (run the cue / tempo extractor first).")
    with open(names_path) as f:
        file_names = json.load(f)
    names, _ = resolve_cue_set(config.get("cue_set", "selected"), file_names)
    missing = [n for n in config["film_cue_names"] if n not in names]
    if missing:
        raise ValueError(f"film_cue_names {missing} are not among the run's cue channels {names}.")
    return [names.index(n) for n in config["film_cue_names"]]


def resolve_cue_groups(config):
    """
    config["cue_groups"] = [[channel-name prefix, out_dim], ...], e.g. [["head_", 128], ["bs_", 128]]
    -> [(channel indices within the run's cue_set, out_dim), ...] for GroupedCueBranch. Every cue channel
    must belong to exactly one group (checked here and in the model).
    """
    from src.cue_sets import resolve_cue_set, cue_names_path
    names_path = cue_names_path(config.get("cue_dir", "processed_data/cue_features"))
    if not os.path.exists(names_path):
        raise FileNotFoundError(f"cue_groups needs {names_path} (build the cue files first).")
    with open(names_path) as f:
        file_names = json.load(f)
    names, _ = resolve_cue_set(config.get("cue_set", "selected"), file_names)
    groups, seen = [], set()
    for prefix, dim in config["cue_groups"]:
        idx = [i for i, n in enumerate(names) if n.startswith(prefix) and i not in seen]
        if not idx:
            raise ValueError(f"cue_groups: no cue channel starts with '{prefix}' (channels: {names}).")
        seen.update(idx)
        groups.append((idx, int(dim)))
    if len(seen) != len(names):
        rest = [n for i, n in enumerate(names) if i not in seen]
        raise ValueError(f"cue_groups leave cue channels without a group: {rest}")
    return groups


def build_model_kwargs(config, detected_hamer_dim=None, detected_dinov2_dim=None, detected_cue_dim=None):
    """
    Returns (model_class, model_kwargs) for a run config.

    detected_hamer_dim / detected_dinov2_dim: the dimensions observed in the data
    (SignSegmentationDataset.detected_hamer_dim / detected_dinov2_dim). An explicit
    "hamer_dim" / "dinov2_dim" in the config overrides them, exactly as before.
    """
    model_name = config["basename"]
    model_class = MODEL_REGISTRY.get(model_name)
    if model_class is None:
        raise ValueError(f"Model '{model_name}' not found in MODEL_REGISTRY.")

    d_model = config["d_model"]
    model_kwargs = {
        "in_channels": config["in_channels"],
        "num_vertices": config["num_vertices"],
        "num_classes": 3,
        "d_model": d_model,
        "n_layers": config["n_layers"],
    }

    if model_name in ["transformer_baseline", "stgcn_transformer", "multistream_transformer",
                      "multistream_bilstm_attn"]:
        model_kwargs["nhead"] = config.get("nhead", 8)
        model_kwargs["dim_feedforward"] = config.get("dim_feedforward", d_model * 4)

    if model_name in ("moryossef_2026", "multistream_unet_rope"):
        # 2026 attention settings (their defaults: 8 heads, FFN x2, dropout 0.1, RoPE base 10000)
        model_kwargs["nhead"] = int(config.get("nhead", 8))
        model_kwargs["attn_ff_mult"] = int(config.get("attn_ff_mult", 2))
        model_kwargs["attn_dropout"] = float(config.get("attn_dropout", 0.1))
        model_kwargs["rope_base"] = float(config.get("rope_base", 10000.0))
        if model_name == "multistream_unet_rope":
            model_kwargs["unet_stage"] = bool(config.get("unet_stage", True))
        else:
            model_kwargs["sign_head"] = bool(config.get("sign_head", False))
            if config.get("sign_cascade") or config.get("sign_level") or config.get("aux_heads"):
                raise ValueError("moryossef_2026 supports sign_head only (no sign_cascade / sign_level / aux_heads).")

    if model_name == "stgcn_mlp_mamba":
        model_kwargs["mlp_expansion_factor"] = config.get("mlp_expansion_factor", 4)

    if model_name in ["latent_stgcn_mamba", "ctrgcn_mamba", "infogcn_mamba", "shiftgcn_mamba",
                      "spatial_transformer_mamba", "hdgcn_mamba", "hypersign_mamba"]:
        model_kwargs["latent_dim"] = config.get("latent_dim", 128)

    if model_name in MAMBA_BASED_MODELS:
        model_kwargs["mamba_d_state"] = config.get("mamba_d_state", 16)
        model_kwargs["mamba_d_conv"] = config.get("mamba_d_conv", 4)
        model_kwargs["mamba_expand"] = config.get("mamba_expand", 2)

    if model_name == "bilstm_2023":
        # HaMeR only: the keypoint tensor is still loaded but not fed to the model
        model_kwargs["use_pose_input"] = bool(config.get("use_pose_input", True))
        # optional temporal conv on the fused vector (1 = off, the faithful 2023 model)
        model_kwargs["temporal_kernel"] = int(config.get("temporal_kernel", 1))
        model_kwargs["temporal_layers"] = int(config.get("temporal_layers", 2))
        model_kwargs["temporal_dropout"] = float(config.get("temporal_dropout", 0.0))
        # SIZE_BRANCH_STUDY: BiLSTM units per direction (default d_model // 2); only passed when set
        if config.get("lstm_hidden"):
            model_kwargs["lstm_hidden"] = int(config["lstm_hidden"])
        # fusion-mechanism controls: only passed when on, so older configs rebuild unchanged
        if config.get("modality_norm"):
            model_kwargs["modality_norm"] = True
        if int(config.get("joint_temporal_layers", 0) or 0) > 0:
            model_kwargs["joint_temporal_layers"] = int(config["joint_temporal_layers"])
            model_kwargs["joint_temporal_channels"] = int(config.get("joint_temporal_channels", 64))
        # STRUCTURE_STUDY (EF-joint vs multi-stream gap): only passed when on
        if config.get("joint_temporal_per_modality"):
            model_kwargs["joint_temporal_per_modality"] = True
        if config.get("hamer_branch"):
            model_kwargs["hamer_branch"] = True
            model_kwargs["hamer_branch_dim"] = int(config.get("hamer_branch_dim", 256))

    if config.get("use_hamer_features", False):
        if model_name not in HAMER_SUPPORTED_MODELS:
            raise ValueError(
                f"use_hamer_features=True but model '{model_name}' doesn't have a hamer_dim "
                f"argument implemented yet. Supported models: {HAMER_SUPPORTED_MODELS}."
            )
        hamer_dim = config.get("hamer_dim", detected_hamer_dim)
        if hamer_dim is None:
            raise RuntimeError("use_hamer_features=True but no hamer_dim was detected in the data "
                               "and none is set in the config.")
        model_kwargs["hamer_dim"] = hamer_dim

    if config.get("use_dinov2_features", False):
        if model_name not in DINOV2_SUPPORTED_MODELS:
            raise ValueError(
                f"use_dinov2_features=True but model '{model_name}' doesn't have a dinov2_dim "
                f"argument implemented yet. Supported models: {DINOV2_SUPPORTED_MODELS}."
            )
        dinov2_dim = config.get("dinov2_dim", detected_dinov2_dim)
        if dinov2_dim is None:
            raise RuntimeError("use_dinov2_features=True but no dinov2_dim was detected in the data "
                               "and none is set in the config.")
        model_kwargs["dinov2_dim"] = dinov2_dim

    # Optional per-stream branch sizes (stream balancing). Only passed when set in the
    # config, so old configs/checkpoints build exactly as before. A model that doesn't
    # support a requested size raises instead of silently ignoring it.
    sig_class = MultiStreamSegmenter if issubclass(model_class, MultiStreamSegmenter) else model_class
    accepted = inspect.signature(sig_class.__init__).parameters
    for key in ("stgcn_proj_dim", "hamer_proj_dim", "dinov2_proj_dim"):
        value = config.get(key)
        if value is None:
            continue
        if key not in accepted:
            raise ValueError(f"Config sets {key}={value}, but model '{model_name}' has no "
                             f"'{key}' argument. Remove it from the config or use a model that supports it.")
        model_kwargs[key] = int(value)

    # Multi-stream models: which streams are on, how they are fused, branch sizes.
    if model_name in MULTISTREAM_MODELS:
        if config.get("face_only", False):
            raise ValueError("face_only=True is not used with multistream models -- turn the other "
                             "streams off instead (use_stream_body_hands / use_stream_hamer = False).")
        streams = {
            "use_stream_body_hands": bool(config.get("use_stream_body_hands", True)),
            "use_stream_face": bool(config.get("use_stream_face", False)),
            "use_stream_hamer": bool(config.get("use_stream_hamer", False)),
            "use_stream_cues": bool(config.get("use_stream_cues", False)),
        }
        if not any(streams.values()):
            raise ValueError("All streams are off -- turn on at least one of use_stream_body_hands / "
                             "use_stream_face / use_stream_hamer / use_stream_cues.")
        if streams["use_stream_cues"]:
            if not config.get("use_cue_features", False):
                raise ValueError("use_stream_cues=True needs use_cue_features=True (the queue sets it automatically).")
            model_kwargs["cue_dim"] = resolve_cue_dim(config, detected_cue_dim)
            model_kwargs["cue_proj_dim"] = int(config.get("cue_proj_dim", 128))
            model_kwargs["cue_temporal_kernel"] = int(config.get("cue_temporal_kernel", 1))
            # feature-specific encoders inside the cue stream: only passed when set, so older
            # configs / checkpoints rebuild unchanged
            if config.get("cue_groups"):
                model_kwargs["cue_groups"] = resolve_cue_groups(config)
        if streams["use_stream_face"] and not config.get("use_face_keypoints", False):
            raise ValueError("use_stream_face=True needs use_face_keypoints=True (the queue sets it automatically).")
        if streams["use_stream_hamer"] and not config.get("use_hamer_features", False):
            raise ValueError("use_stream_hamer=True needs use_hamer_features=True (the queue sets it automatically).")
        model_kwargs.update(streams)
        model_kwargs["fusion"] = config.get("fusion", "concat")
        if streams["use_stream_face"] and int(config.get("face_dims", 3)) == 2:
            # 2D face: the face stream reads only the x / y channels (see dataset.py).
            coord_order = [f for f in config["base_features"] if f in ("x-cord", "y-cord", "z-cord")]
            model_kwargs["face_channels"] = [coord_order.index(f) for f in ("x-cord", "y-cord")
                                             if f in coord_order]
        for key in ("body_hands_proj_dim", "face_proj_dim"):  # hamer_proj_dim is handled above
            if config.get(key) is not None:
                model_kwargs[key] = int(config[key])
        # Front-end options (src/frontend.py). Defaults = the original model, so older
        # configs / checkpoints rebuild unchanged.
        model_kwargs["vertex_pooling"] = config.get("vertex_pooling", "flatten")
        model_kwargs["stream_encoder"] = config.get("stream_encoder", "stgcn")
        model_kwargs["stream_encoder_layers"] = int(config.get("stream_encoder_layers", 2))
        model_kwargs["blockgcn_groups"] = int(config.get("blockgcn_groups", 8))
        model_kwargs["blockgcn_ph"] = bool(config.get("blockgcn_ph", True))
        model_kwargs["skate_local_frames"] = int(config.get("skate_local_frames", 32))
        model_kwargs["stream_dropout"] = float(config.get("stream_dropout", 0.0))
        # Temporal context of the keypoint streams: one ST-GCN block per dilation (None = [1, 1])
        if config.get("stgcn_temporal_dilations"):
            model_kwargs["stgcn_temporal_dilations"] = [int(d) for d in config["stgcn_temporal_dilations"]]
        if config.get("change_point_scales"):
            model_kwargs["change_point_scales"] = [int(w) for w in config["change_point_scales"]]
        # Modality-specific encoders (TAILORED_ENCODER_STUDY): only passed when not the default, so older
        # configs / checkpoints rebuild unchanged
        if config.get("body_stream_hands", True) is False:
            model_kwargs["body_stream_hands"] = False
        # STRUCTURE_STUDY: split body stream, deeper branches / fusion (only passed when not the default)
        if config.get("body_split"):
            model_kwargs["body_split"] = config["body_split"]
            model_kwargs["hand_proj_dim"] = int(config.get("hand_proj_dim", 64))
            if config["body_split"] == "hands_shared":
                coords = list(config.get("base_features", ["x-cord", "y-cord", "z-cord"]))
                if config.get("kinematic_features") or "x-cord" not in coords:
                    raise ValueError("body_split 'hands_shared' mirrors the x coordinate; it needs base_features "
                                     "with 'x-cord' and no kinematic_features.")
                model_kwargs["hand_mirror_channels"] = [coords.index("x-cord")]
        # branch_layers = 0 (no branch MLPs) must be passed too; 1 is the default and stays out
        if config.get("branch_layers") is not None and int(config["branch_layers"]) != 1:
            model_kwargs["branch_layers"] = int(config["branch_layers"])
        if int(config.get("fusion_layers", 1) or 1) > 1:
            model_kwargs["fusion_layers"] = int(config["fusion_layers"])
        # early-fusion counterpart of the multi-stream model (shared encoder + shared branch); only passed
        # when set, so older configs / checkpoints rebuild unchanged
        if config.get("early_fusion"):
            model_kwargs["early_fusion"] = True
            if config.get("early_fusion_dim"):
                model_kwargs["early_fusion_dim"] = int(config["early_fusion_dim"])
        if config.get("face_encoder"):
            model_kwargs["face_encoder"] = config["face_encoder"]
            if config.get("face_region_dilations"):
                model_kwargs["face_region_dilations"] = {str(k): int(v)
                                                         for k, v in config["face_region_dilations"].items()}
        # Idea B: stream-specific auxiliary heads; Idea A3: FiLM on video-level cues.
        # Both are absent from older configs, so their checkpoints rebuild unchanged.
        if config.get("aux_heads"):
            model_kwargs["aux_heads"] = {t: {"stream": spec["stream"], "classes": int(spec["classes"])}
                                         for t, spec in config["aux_heads"].items()}
            model_kwargs["aux_temporal_kernel"] = int(config.get("aux_temporal_kernel", 9))
        # balance_study: training-only per-stream BIO heads (modality-imbalance methods). Only passed when
        # set, so older configs rebuild unchanged; evaluation rebuilds them so the checkpoint loads strictly.
        if config.get("balance_heads"):
            if model_name != "multistream_bilstm" or config.get("fusion", "concat") != "concat":
                raise ValueError("balance_heads are implemented for multistream_bilstm with fusion 'concat'.")
            model_kwargs["balance_heads"] = list(config["balance_heads"])
            model_kwargs["balance_head_hidden"] = int(config.get("balance_head_hidden") or config["d_model"])
            model_kwargs["balance_head_layers"] = int(config.get("balance_head_layers", 1))
            model_kwargs["balance_head_detach"] = bool(config.get("balance_head_detach", False))
        # Sign head (SIGN_HEAD_STUDY): only passed when on, so older configs rebuild unchanged
        if config.get("sign_head"):
            model_kwargs["sign_head"] = True
            for key in ("sign_cascade", "sign_cascade_detach", "sign_cascade_dim", "sign_level",
                        "sign_level_pred_p", "sign_level_tol", "sign_level_min_dist", "sign_level_pos_weight"):
                if config.get(key) is not None:
                    model_kwargs[key] = config[key]
        elif config.get("sign_cascade") or config.get("sign_level"):
            raise ValueError("sign_cascade / sign_level need sign_head: true.")
        if config.get("film_cue_names"):
            if not streams["use_stream_cues"]:
                raise ValueError("film_cue_names needs use_stream_cues=True.")
            model_kwargs["film_cue_idx"] = resolve_film_cue_idx(config)
        if streams["use_stream_hamer"]:
            model_kwargs["hamer_rep"] = config.get("hamer_rep", "matrix")
            model_kwargs["hamer_mask"] = bool(config.get("hamer_mask", False))
            model_kwargs["hamer_motion"] = bool(config.get("hamer_motion", False))
            model_kwargs["hamer_motion_lag"] = int(config.get("hamer_motion_lag", 1))
            model_kwargs["hamer_temporal_kernel"] = int(config.get("hamer_temporal_kernel", 1))
            # HaMeR encoder (HAMER_ENCODER_STUDY): only passed when not the original MLP branch
            if config.get("hamer_encoder", "mlp") != "mlp":
                model_kwargs["hamer_encoder"] = config["hamer_encoder"]
                model_kwargs["hamer_tree_channels"] = int(config.get("hamer_tree_channels", 64))
                model_kwargs["hamer_tree_layers"] = int(config.get("hamer_tree_layers", 2))
                # TAILORED_ENCODER_STUDY: prototype handshapes (and the Linear control)
                if config["hamer_encoder"] in ("proto", "proto_linear"):
                    model_kwargs["hamer_proto_k"] = int(config.get("hamer_proto_k", 32))
                    if config["hamer_encoder"] == "proto":
                        model_kwargs["hamer_proto_init"] = config.get(
                            "hamer_proto_init", f"processed_data/hamer_prototypes_k{model_kwargs['hamer_proto_k']}.npz")
            if int(config.get("hamer_temporal_layers", 1)) > 1:
                model_kwargs["hamer_temporal_layers"] = int(config["hamer_temporal_layers"])
            if config.get("hamer_temporal_dilations"):
                model_kwargs["hamer_temporal_dilations"] = [int(d) for d in config["hamer_temporal_dilations"]]
        if not streams["use_stream_hamer"]:
            model_kwargs.pop("hamer_dim", None)
        if model_name == "multistream_bilstm_attn":
            # Attention head on top of the BiLSTM: pre-norm by default, 1 layer by default.
            model_kwargs["pos_encoding"] = config.get("pos_encoding", "rope")
            model_kwargs["transformer_norm"] = config.get("transformer_norm", "pre")
            model_kwargs["rope_base"] = float(config.get("rope_base", 10000.0))
            model_kwargs["attn_layers"] = int(config.get("attn_layers", 1))
        if model_name == "multistream_fusion":
            model_kwargs.update(fusion_model_kwargs(config))
        if model_name == "multistream_transformer":
            # Position encoding / norm placement of the Transformer encoder. Defaults
            # (sinusoidal + post) = the original encoder, so older runs rebuild unchanged.
            model_kwargs["pos_encoding"] = config.get("pos_encoding", "sinusoidal")
            model_kwargs["transformer_norm"] = config.get("transformer_norm", "post")
            model_kwargs["rope_base"] = float(config.get("rope_base", 10000.0))

    if model_name not in MULTISTREAM_MODELS + ["moryossef_2026"] and config.get("sign_head"):
        raise ValueError(f"sign_head is implemented for multistream models only, not '{model_name}'.")
    if model_name not in MULTISTREAM_MODELS and (config.get("aux_heads") or config.get("film_cue_names")):
        raise ValueError(f"aux_heads / film_cue_names are implemented for multistream models only, not '{model_name}'.")

    # Face-only input (dataset face_only mode): graph models must build a face-only graph.
    if config.get("face_only", False):
        if "face_only" in accepted:
            model_kwargs["face_only"] = True
        elif model_name not in ("bilstm_baseline", "transformer_baseline", "bilstm_2023"):  # graph-free: any vertex set works
            raise ValueError(f"face_only=True but model '{model_name}' has no face-only graph. "
                             f"Use stgcn_bilstm, stgcn_transformer, bilstm_baseline or transformer_baseline.")

    return model_class, model_kwargs


def call_model(model, config, features, hamer=None, dinov2=None, cues=None):
    """Passes hamer/dinov2/cues only when the run uses them; returns the LOGITS (B, 3, T)."""
    kwargs = {}
    if config.get("use_hamer_features", False):
        kwargs["hamer"] = hamer
    if config.get("use_dinov2_features", False):
        kwargs["dinov2"] = dinov2
    if config.get("use_cue_features", False):
        kwargs["cues"] = cues
    output = model(features, **kwargs)
    return output[0] if isinstance(output, tuple) else output