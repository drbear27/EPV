"""Fixed paper hyperparameters and command-line controls."""
import argparse
from pathlib import Path

PAPER = dict(
    num_epochs=1,
    scheduler_total_epochs=3,
    eval_batch_size=128,
    warmup_ratio=0.1,
    encoder_lr=1e-05,
    others_lr=2e-05,
    entity_span_lr=0.0002,
    encoder_weight_decay=0.01,
    others_weight_decay=0.01,
    max_grad_norm=1.0,
    prefetch_factor=4,
    pin_memory=True,
    deterministic=False,
    allow_tf32=True,
    cudnn_benchmark=True,
    amp=True,
    log_every=20,
    max_length=256,
    dropout=0.1,
    grid_negative_weight=1.0,
    entity_span_loss_weight=0.35,
    entity_span_negative_weight=1.0,
    boundary_aux_loss_weight=0.05,
    boundary_negative_weight=0.2,
    boundary_temperature=0.1,
    max_entity_span=6,
    target_stream_residual_floor=0.15,
    target_stream_boundary_gate_strength=0.5,
    target_stream_grid_gate_strength=0.5,
    target_stream_gate_loss_weight=0.1,
    target_stream_gate_negative_weight=0.1,
    target_stream_background_loss_weight=0.05,
    target_stream_sparsity_loss_weight=0.01,
    target_stream_continuity_loss_weight=0.01,
    entity_span_top_k=7,
    entity_span_margin=0.05,
    entity_span_max_candidates=12,
    closed_loop_link_top_k=5,
    closed_loop_link_margin=0.05,
    closed_loop_link_max_candidates=10,
    closed_loop_max_candidates=64,
    max_gold_triplets=16,
    local_nms_overlap_threshold=0.5,
    null_hidden_size=256,
    null_dropout=0.0,
    verifier_hidden_size=256,
    verifier_dropout=0.1,
    cross_verifier_warmup_epochs=1,
    cross_verifier_encoder_lr=1e-05,
    cross_verifier_head_lr=0.0002,
    cross_verifier_hidden_size=256,
    cross_verifier_dropout=0.1,
    cross_verifier_batch_size=64,
    cross_verifier_temperature=0.5,
    cross_verifier_margin=0.2,
    cross_verifier_negative_query_weight=0.5,
    cross_verifier_negative_top_k=3,
    cross_calibration_hidden_size=128,
    cross_calibration_dropout=0.0,
    cross_calibration_negative_weight=0.5,
    cross_calibration_positive_margin=0.0,
    cross_calibration_negative_margin=0.0,
    joint_decode_sentences_per_batch=4,
    joint_decode_query_rank_weight=1.0,
    joint_decode_sentence_rank_weight=1.0,
    joint_decode_single_sentence_weight=1.0,
    joint_decode_multi_sentence_weight=1.0,
    joint_decode_confusion_weight=0.5,
    joint_decode_boundary_confusion_weight=1.0,
    joint_decode_shared_head_confusion_weight=1.0,
    joint_decode_shared_tail_confusion_weight=1.0,
    joint_decode_role_swap_confusion_weight=1.0,
    joint_decode_count_temperature=0.5,
    joint_decode_sentence_margin=0.2,
    a3_collection_sentences_per_batch=128,
    a3_collection_candidate_batch_size=128,
    global_calibration_epochs=20,
    global_calibration_lr=0.05,
    global_calibration_batch_size=65536,
    global_calibration_min_temperature=0.001,
    global_fusion_epochs=10,
    global_fusion_lr=0.05,
    global_fusion_initial_weight=0.5,
    posthoc_lr=0.0005,
    posthoc_threshold_weight=1.0,
    posthoc_count_weight=0.1,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train or evaluate EPV")
    parser.add_argument("--phase", choices=["stage1", "stage2"], required=True)
    parser.add_argument("--dataset_name", choices=["fewrel", "wikizsl"], default="fewrel")
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--m", type=int, choices=[5, 10, 15], default=10)
    parser.add_argument("--split_id", type=int, choices=range(5))
    parser.add_argument("--num_splits", type=int, choices=(1, 5), default=5)
    parser.add_argument("--stage1_encoder", dest="encoder_name", required=True)
    parser.add_argument("--stage2_encoder", dest="cross_verifier_encoder_name", required=True)
    parser.add_argument("--output_root", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", dest="random_seed", type=int, default=42)
    parser.add_argument("--eval_only", action="store_true")
    parser.set_defaults(**PAPER)
    return parser.parse_args()
