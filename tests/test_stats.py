def test_cluster_share_never_collapses_at_all_or_nothing():
    from fiden.evals.stats import cluster_share

    allfixed = {f"g{i}": [1.0] for i in range(12)}
    mean, lo, hi = cluster_share(allfixed)
    assert mean == 1.0 and hi == 1.0
    assert 0.74 < lo < 0.78  # Wilson 95% lower bound for 12 of 12

    none = {f"g{i}": [0.0, 0.0, 0.0] for i in range(12)}  # three agreeing runs per group count once
    mean, lo, hi = cluster_share(none)
    assert mean == 0.0 and lo == 0.0 and 0.22 < hi < 0.26


def test_cluster_share_keeps_the_wider_bootstrap():
    from fiden.evals.stats import cluster_mean, cluster_share

    vals = {"a": [1.0] * 10, "b": [0.0] * 10, "c": [1.0] * 10, "d": [0.0] * 10}
    _, blo, bhi = cluster_mean(vals)
    _, lo, hi = cluster_share(vals)
    assert lo <= blo and hi >= bhi
