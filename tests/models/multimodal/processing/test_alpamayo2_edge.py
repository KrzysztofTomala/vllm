# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from PIL import Image

from vllm.exceptions import VLLMValidationError
from vllm.model_executor.models.alpamayo2_edge import (
    Alpamayo2EdgeForConditionalGeneration,
)
from vllm.multimodal import MULTIMODAL_REGISTRY

from ...utils import build_model_context

MODEL_ID = "nvidia/Alpamayo2-Edge"
IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"


@pytest.fixture(scope="module")
def processor():
    ctx = build_model_context(MODEL_ID, limit_mm_per_prompt={"image": 2})
    return MULTIMODAL_REGISTRY.create_processor(ctx.model_config)


def test_config_exposes_nested_cosmos3_edge_fields(processor) -> None:
    config = processor.info.get_hf_config()
    assert config.text_config.num_hidden_layers == 28
    assert config.image_token_id == config.vlm_config["image_token_id"]
    assert config.traj_vocab_size == 4000


def test_checkpoint_tokenizer_has_trajectory_tokens(processor) -> None:
    tokenizer = processor.info.get_tokenizer()
    traj_ids = processor.info.get_hf_config().traj_ids
    ids = tokenizer.encode(
        "<|traj_history_start|><i12><i999><|traj_history_end|>",
        add_special_tokens=False,
    )
    assert ids == [
        traj_ids["history_start"],
        traj_ids["history_id0"] + 12,
        traj_ids["history_id0"] + 999,
        traj_ids["history_end"],
    ]
    assert tokenizer.decode([traj_ids["future_start"]]) == "<|traj_future_start|>"


def test_images_use_the_checkpoint_pixel_budget(processor) -> None:
    # A 1920x1080 camera frame is resized to 576x320 (163,840 to 196,608
    # pixels), i.e. 20x36 patches and 180 image tokens.
    processed = processor(
        IMAGE_PLACEHOLDER,
        mm_items=processor.info.parse_mm_data(
            {"image": [Image.new("RGB", (1920, 1080))]}
        ),
        hf_processor_mm_kwargs={},
    )
    grid_thw = processed["mm_kwargs"].get_data()["image_grid_thw"]
    assert grid_thw.tolist() == [[1, 20, 36]]
    assert processed["mm_placeholders"]["image"][0].length == 180


def test_video_input_is_rejected(processor) -> None:
    assert set(processor.info.supported_mm_limits) == {"image"}
    with pytest.raises(VLLMValidationError, match="At most 0 video"):
        processor.info.validate_num_items("video", 1)


def test_weights_mapper_splits_text_blocks_and_drops_expert() -> None:
    mapper = Alpamayo2EdgeForConditionalGeneration.hf_to_vllm_mapper
    names = [
        "vlm.model.language_model.embed_tokens.weight",
        "vlm.model.language_model.layers.3.input_layernorm.weight",
        "vlm.model.language_model.layers.3.self_attn.o_proj.weight",
        "vlm.model.language_model.layers.3.post_attention_layernorm.weight",
        "vlm.model.language_model.layers.3.mlp.fc1.weight",
        "vlm.model.language_model.layers.3.mlp.fc2.weight",
        "vlm.model.language_model.norm.weight",
        "vlm.model.visual.encoder.layers.0.mlp.fc1.weight",
        "vlm.model.projector.linear_fc1.weight",
        "vlm.lm_head.weight",
        "expert.expert.layers.0.mlp.fc1.weight",
        "expert.action_out_proj.weight",
    ]
    # Text block N becomes attention layer 2N and MLP layer 2N + 1.
    assert mapper.apply_list(names) == [
        "language_model.model.embed_tokens.weight",
        "language_model.model.layers.6.norm.weight",
        "language_model.model.layers.6.mixer.o_proj.weight",
        "language_model.model.layers.7.norm.weight",
        "language_model.model.layers.7.mixer.up_proj.weight",
        "language_model.model.layers.7.mixer.down_proj.weight",
        "language_model.model.norm_f.weight",
        "visual.encoder.encoder.layers.0.mlp.fc1.weight",
        "visual.projector.linear_fc1.weight",
        "language_model.lm_head.weight",
    ]
    # q/k/v are packed into one projection.
    mapped = mapper._map_name_with_shard(
        "vlm.model.language_model.layers.3.self_attn.k_proj.weight"
    )
    assert mapped == ("language_model.model.layers.6.mixer.qkv_proj.weight", "k")
