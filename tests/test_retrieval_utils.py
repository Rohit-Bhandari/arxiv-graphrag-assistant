from arxiv_graphrag.extract import normalise
from arxiv_graphrag.index import tokenize
from arxiv_graphrag.retrieve import diversify, rrf


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [3, 1, 4]])
    assert fused[0] == 1  # ranked 1st and 2nd beats 3rd and 1st
    assert set(fused) == {1, 2, 3, 4}


def test_diversify_caps_chunks_per_paper():
    paper_of = {1: "a", 2: "a", 3: "a", 4: "a", 5: "b"}
    assert diversify([1, 2, 3, 4, 5], paper_of, k=4, per_paper=2) == [1, 2, 5]


def test_normalise_merges_case_and_plurals():
    assert normalise("Diffusion Models") == normalise("diffusion model")
    assert normalise("COCO") == "coco"
    assert normalise("class") == "class"


def test_tokenize_keeps_hyphenated_and_versioned_terms():
    assert tokenize("Text-to-image with SD-1.5 on the COCO dataset") == ["text-to-image", "sd-1.5", "coco", "dataset"]


def test_canon_singularises_every_word():
    from arxiv_graphrag.graph import _canon

    assert _canon("Which papers use Diffusion Models?") == "which paper use diffusion model"
    assert _canon("Vision-Transformers") == _canon("vision transformer")
    assert _canon("class loss") == "class loss"  # "ss" endings are not plurals
