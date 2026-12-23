import pytest

TRUE = {"region": {"A": 1.0, "B": 1.3, "C": 0.8}, "young": 1.8}


@pytest.fixture(scope="session")
def book():
    """30,000 policies whose true factors are known."""
    np, pd = pytest.importorskip("numpy"), pytest.importorskip("pandas")
    rng = np.random.default_rng(11)
    n = 30_000
    d = pd.DataFrame({
        "policy_id": [f"P{i // 2}" for i in range(n)], "year": rng.integers(2021, 2025, n),
        "region": rng.choice(list("ABC"), n, p=[0.5, 0.3, 0.2]), "age": rng.integers(16, 90, n),
        "score": rng.uniform(300, 850, n).round(1), "deductible": rng.choice([500, 1000], n),
        "car_years": rng.uniform(0.3, 1, n).round(3)})
    d["true"] = (0.25 * d.region.map(TRUE["region"]) * np.where(d.age < 25, TRUE["young"], 1.0)
                 * np.exp(-0.0015 * (d.score - 600)) * np.where(d.deductible == 1000, 0.8, 1.0))
    d["claims"] = rng.poisson(d.true * d.car_years)
    d["loss"] = [float(np.round(rng.gamma(2 * k, 1500 * f), 2)) if k else 0.0
                 for k, f in zip(d.claims, np.where(d.region == "B", 1.2, 1.0))]
    d["current"] = 700 * d.car_years * np.where(d.age < 25, 1.4, 1.0)  # rates ignore region and score
    return d
