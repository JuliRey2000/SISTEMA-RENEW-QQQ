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


def test_text_branch_token_order_is_2m_plus_seg():
    """Verifica que el token en posición 2m+seg corresponda al bucket (m, seg).

    La agregación por atención es per-bucket y los embeddings de segmento/posición
    se agregan por token, así que token 2m+seg depende únicamente del bucket (m, seg).
    """
    torch.manual_seed(42)
    B, M, K, d_emb = 1, 3, 2, 8

    # Crear entrada con embeddings distintivos aleatorios por bucket
    emb = torch.zeros(B, M, 2, K, d_emb, dtype=torch.float16)
    mask = torch.zeros(B, M, 2, K, dtype=torch.bool)
    known = torch.ones(B, M, 2, K)

    # Cada bucket (m, seg) tiene exactamente un artículo válido con vector aleatorio distintivo
    for m in range(M):
        for seg in range(2):
            bucket_seed = m * 2 + seg + 100
            torch.manual_seed(bucket_seed)
            emb[0, m, seg, 0, :] = torch.randn(d_emb, dtype=torch.float16)
            mask[0, m, seg, 0] = True

    torch.manual_seed(42)  # Restaurar seed para inicialización de modelo

    branch = TextBranch(d_emb=d_emb, d_model=16, text_window=M, d_att=4)
    branch.eval()

    with torch.no_grad():
        T, _ = branch(emb, mask, known)

        # Verificar token order: token 2m+seg debe venir del bucket (m, seg)
        for m in range(M):
            for seg in range(2):
                # Referencia: entrada con solo bucket (m, seg)
                emb_ref = torch.zeros_like(emb)
                mask_ref = torch.zeros_like(mask)
                bucket_seed = m * 2 + seg + 100
                torch.manual_seed(bucket_seed)
                emb_ref[0, m, seg, 0, :] = torch.randn(d_emb, dtype=torch.float16)
                mask_ref[0, m, seg, 0] = True

                T_ref, _ = branch(emb_ref, mask_ref, torch.ones_like(known))

                # Token 2m+seg debe ser igual al token de referencia
                token_idx = 2 * m + seg
                torch.testing.assert_close(T[0, token_idx], T_ref[0, token_idx], atol=1e-5, rtol=1e-4)

        # Verificar que tokens de buckets distintos difieren
        for m1 in range(M):
            for seg1 in range(2):
                for m2 in range(M):
                    for seg2 in range(2):
                        if (m1, seg1) != (m2, seg2):
                            idx1 = 2 * m1 + seg1
                            idx2 = 2 * m2 + seg2
                            # Verificar que no son allclose
                            assert not torch.allclose(T[0, idx1], T[0, idx2], atol=1e-5, rtol=1e-4), \
                                f"Token {idx1} (m={m1}, seg={seg1}) y {idx2} (m={m2}, seg={seg2}) no deberían ser allclose"
