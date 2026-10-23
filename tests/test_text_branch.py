"""Tests de la agregación por atención: normalización, buckets vacíos, flag de hora, peso de entidad y S=4 segmentos."""
import torch

from src.models.text_branch import ArticleAttentionPooling, TextBranch


def make_inputs(B=2, M=3, S=4, K=4, d=16, seed=0):
    torch.manual_seed(seed)
    emb = torch.randn(B, M, S, K, d).half()
    mask = torch.zeros(B, M, S, K, dtype=torch.bool)
    mask[:, :, 0, :2] = True  # segmento 0 (company_in): 2 artículos válidos; resto: vacío
    known = torch.ones(B, M, S, K)
    weight = torch.ones(B, M, S, K)
    return emb, mask, known, weight


def test_alpha_is_normalized_on_valid_and_zero_on_masked():
    emb, mask, known, weight = make_inputs()
    pool = ArticleAttentionPooling(d_emb=16, d_att=8)
    E, alpha = pool(emb, mask, known, weight)
    assert E.shape == (2, 3, 4, 16) and alpha.shape == (2, 3, 4, 4)
    torch.testing.assert_close(alpha[:, :, 0].sum(-1), torch.ones(2, 3))
    assert torch.all(alpha[:, :, 0, 2:] == 0)
    assert torch.all(alpha[:, :, 1:] == 0)


def test_empty_bucket_uses_learned_vector():
    emb, mask, known, weight = make_inputs()
    pool = ArticleAttentionPooling(d_emb=16, d_att=8)
    with torch.no_grad():
        pool.e_empty.fill_(0.5)
    E, _ = pool(emb, mask, known, weight)
    assert torch.all(E[:, :, 1:] == 0.5)


def test_time_known_and_entity_weight_change_attention():
    emb, mask, known, weight = make_inputs()
    pool = ArticleAttentionPooling(d_emb=16, d_att=8)
    with torch.no_grad():
        pool.beta.fill_(3.0)
    _, alpha_known = pool(emb, mask, known, weight)
    known2 = known.clone()
    known2[:, :, 0, 0] = 0.0
    _, alpha_unknown = pool(emb, mask, known2, weight)
    assert torch.all(alpha_unknown[:, :, 0, 0] < alpha_known[:, :, 0, 0])

    # Verificar que gamma * log(weight) desplaza la atención hacia la entidad con mayor peso
    with torch.no_grad():
        pool.beta.fill_(0.0)
        pool.gamma.fill_(2.0)
    _, alpha_eq = pool(emb, mask, known, weight)
    weight2 = weight.clone()
    weight2[:, :, 0, 0] = 0.20
    weight2[:, :, 0, 1] = 0.02
    _, alpha_weighted = pool(emb, mask, known, weight2)
    assert torch.all(alpha_weighted[:, :, 0, 0] > alpha_eq[:, :, 0, 0])


def test_text_branch_token_layout_with_4_segments():
    emb, mask, known, weight = make_inputs(S=4)
    branch = TextBranch(d_emb=16, d_model=8, text_window=3, d_att=8, n_segments=4)
    T, alpha = branch(emb, mask, known, weight)
    assert T.shape == (2, 12, 8) and T.dtype == torch.float32
    assert torch.isfinite(T).all()


def test_text_branch_token_order_is_S_times_m_plus_seg():
    """Verifica que el token en posición S*m+seg corresponda al bucket (m, seg) con S=4."""
    torch.manual_seed(42)
    B, M, S, K, d_emb = 1, 3, 4, 2, 8

    emb = torch.zeros(B, M, S, K, d_emb, dtype=torch.float16)
    mask = torch.zeros(B, M, S, K, dtype=torch.bool)
    known = torch.ones(B, M, S, K)
    weight = torch.ones(B, M, S, K)

    for m in range(M):
        for seg in range(S):
            bucket_seed = m * S + seg + 100
            torch.manual_seed(bucket_seed)
            emb[0, m, seg, 0, :] = torch.randn(d_emb, dtype=torch.float16)
            mask[0, m, seg, 0] = True

    torch.manual_seed(42)
    branch = TextBranch(d_emb=d_emb, d_model=16, text_window=M, d_att=4, n_segments=S)
    branch.eval()

    with torch.no_grad():
        T, _ = branch(emb, mask, known, weight)

        for m in range(M):
            for seg in range(S):
                emb_ref = torch.zeros_like(emb)
                mask_ref = torch.zeros_like(mask)
                bucket_seed = m * S + seg + 100
                torch.manual_seed(bucket_seed)
                emb_ref[0, m, seg, 0, :] = torch.randn(d_emb, dtype=torch.float16)
                mask_ref[0, m, seg, 0] = True

                T_ref, _ = branch(emb_ref, mask_ref, torch.ones_like(known), torch.ones_like(weight))
                token_idx = S * m + seg
                torch.testing.assert_close(T[0, token_idx], T_ref[0, token_idx], atol=1e-5, rtol=1e-4)

        for m1 in range(M):
            for seg1 in range(S):
                for m2 in range(M):
                    for seg2 in range(S):
                        if (m1, seg1) != (m2, seg2):
                            idx1 = S * m1 + seg1
                            idx2 = S * m2 + seg2
                            assert not torch.allclose(T[0, idx1], T[0, idx2], atol=1e-5, rtol=1e-4)
