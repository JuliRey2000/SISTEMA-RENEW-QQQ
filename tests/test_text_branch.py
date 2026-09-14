"""Tests de la agregación por atención: normalización, buckets vacíos, flag de hora y formas."""
import torch

from src.models.text_branch import ArticleAttentionPooling, TextBranch


def make_inputs(B=2, M=3, K=4, d=16, seed=0):
    torch.manual_seed(seed)
    emb = torch.randn(B, M, 2, K, d).half()
    mask = torch.zeros(B, M, 2, K, dtype=torch.bool)
    mask[:, :, 0, :2] = True  # segmento in: 2 artículos válidos; segmento off: vacío
    known = torch.ones(B, M, 2, K)
    return emb, mask, known


def test_alpha_is_normalized_on_valid_and_zero_on_masked():
    emb, mask, known = make_inputs()
    pool = ArticleAttentionPooling(d_emb=16, d_att=8)
    E, alpha = pool(emb, mask, known)
    assert E.shape == (2, 3, 2, 16) and alpha.shape == (2, 3, 2, 4)
    torch.testing.assert_close(alpha[:, :, 0].sum(-1), torch.ones(2, 3))
    assert torch.all(alpha[:, :, 0, 2:] == 0)
    assert torch.all(alpha[:, :, 1] == 0)


def test_empty_bucket_uses_learned_vector():
    emb, mask, known = make_inputs()
    pool = ArticleAttentionPooling(d_emb=16, d_att=8)
    with torch.no_grad():
        pool.e_empty.fill_(0.5)
    E, _ = pool(emb, mask, known)
    assert torch.all(E[:, :, 1] == 0.5)


def test_time_known_flag_changes_attention():
    emb, mask, known = make_inputs()
    pool = ArticleAttentionPooling(d_emb=16, d_att=8)
    with torch.no_grad():
        pool.beta.fill_(3.0)
    _, alpha_known = pool(emb, mask, known)
    known2 = known.clone()
    known2[:, :, 0, 0] = 0.0
    _, alpha_unknown = pool(emb, mask, known2)
    assert torch.all(alpha_unknown[:, :, 0, 0] < alpha_known[:, :, 0, 0])


def test_text_branch_token_layout():
    emb, mask, known = make_inputs()
    branch = TextBranch(d_emb=16, d_model=8, text_window=3, d_att=8)
    T, alpha = branch(emb, mask, known)
    assert T.shape == (2, 6, 8) and T.dtype == torch.float32
    assert torch.isfinite(T).all()
