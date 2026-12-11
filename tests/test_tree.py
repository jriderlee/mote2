import pytest

torch = pytest.importorskip("torch")

from lw_llm_lab.mote.tree import PRESETS, TreeSpec, chain, resolve  # noqa: E402


def test_validation():
    with pytest.raises(ValueError):
        TreeSpec(((0, 0),))                    # parent must precede
    with pytest.raises(ValueError):
        TreeSpec(((-1, 0), (-1, 0)))           # duplicate rank under same parent
    with pytest.raises(ValueError):
        TreeSpec(tuple((-1, r) for r in range(8)))   # > 7 nodes
    with pytest.raises(ValueError):
        resolve("nope")


def test_depths_children_and_presets():
    t = PRESETS["w2d4"]
    assert t.depths == (1, 1, 2, 2, 3, 4, 2) and t.max_depth == 4 and t.n == 7
    assert t.children[0] == [(0, 0), (1, 1)]           # t0's children
    assert t.children[1] == [(2, 0), (3, 1)]           # node 0's children
    assert PRESETS["w3d3"].max_depth == 3
    assert chain(4).nodes == ((-1, 0), (0, 0), (1, 0), (2, 0))
    for name, spec in PRESETS.items():
        assert spec.n + 1 <= 8, name


def test_ancestor_mask():
    t = TreeSpec(((-1, 0), (-1, 1), (0, 0)))           # t0 -> a, t0 -> b, a -> c
    m = t.ancestor_mask().int().tolist()
    #        t0 a  b  c
    assert m == [[1, 0, 0, 0],    # t0
                 [1, 1, 0, 0],    # a
                 [1, 0, 1, 0],    # b (not a)
                 [1, 1, 0, 1]]    # c (t0, a, itself; not b)


def test_chain_mask_is_causal():
    m = chain(4).ancestor_mask()
    assert torch.equal(m, torch.tril(torch.ones(5, 5, dtype=torch.bool)))
