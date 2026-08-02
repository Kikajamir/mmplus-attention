import torch

from model.cnn_encoder import CNNEncoder
from model.detector_decoder import DetectorDecoder
from model.feature_fusion import FeatureFusion
from model.fusion_refinement import FusionRefinement
from model.leaf_attention import AttentionBlock
from model.metadata_encoder import MetadataEncoder
from model.multimodal_cnn import MultimodalCNN
from model.width_expansion import WidthExpansionBlock

BATCH = 2
WINDOW = 256
LEAVES = 64
DETECTOR = 640


def test_metadata_encoder_shape():
    encoder = MetadataEncoder()
    x = torch.rand(BATCH, WINDOW, 3)
    out = encoder(x)
    assert out.shape == (BATCH, WINDOW, 32)


def test_cnn_encoder_shape():
    encoder = CNNEncoder()
    x = torch.rand(BATCH, 1, WINDOW, LEAVES)
    out = encoder(x)
    assert out.shape == (BATCH, 32, WINDOW, LEAVES)


def test_feature_fusion_shape():
    fusion = FeatureFusion()
    image = torch.rand(BATCH, 32, WINDOW, LEAVES)
    meta = torch.rand(BATCH, WINDOW, 32)
    out = fusion(image, meta)
    assert out.shape == (BATCH, 64, WINDOW, LEAVES)


def test_fusion_refinement_shape():
    refine = FusionRefinement()
    x = torch.rand(BATCH, 64, WINDOW, LEAVES)
    out = refine(x)
    assert out.shape == (BATCH, 64, WINDOW, LEAVES)


def test_attention_block_shape():
    attn = AttentionBlock(channels=64)
    x = torch.rand(BATCH, 64, WINDOW, LEAVES)
    out = attn(x)
    assert out.shape == (BATCH, 64, WINDOW, LEAVES)


def test_width_expansion_block_shape():
    block = WidthExpansionBlock(input_width=LEAVES, output_width=DETECTOR)
    x = torch.rand(BATCH, 128, WINDOW, LEAVES)
    out = block(x)
    assert out.shape == (BATCH, 128, WINDOW, DETECTOR)


def test_detector_decoder_shape():
    decoder = DetectorDecoder()
    x = torch.rand(BATCH, 128, WINDOW, DETECTOR)
    out = decoder(x)
    assert out.shape == (BATCH, 1, WINDOW, DETECTOR)


def test_multimodal_cnn_forward_shape():
    model = MultimodalCNN()
    model.eval()

    planned = torch.rand(BATCH, 1, WINDOW, LEAVES)
    metadata = torch.rand(BATCH, WINDOW, 3)

    with torch.no_grad():
        out = model(planned, metadata)

    assert out.shape == (BATCH, 1, WINDOW, DETECTOR)


def test_multimodal_cnn_returns_single_tensor():
    # Cell 22 in the source notebook looks like it unpacks multiple
    # return values (`pred, before_expand, *extra_outputs = model(...)`),
    # but that's an artifact of iterating a tensor's batch dimension --
    # forward() returns exactly one tensor.
    model = MultimodalCNN()
    model.eval()

    planned = torch.rand(1, 1, WINDOW, LEAVES)
    metadata = torch.rand(1, WINDOW, 3)

    with torch.no_grad():
        out = model(planned, metadata)

    assert isinstance(out, torch.Tensor)
