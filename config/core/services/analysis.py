"""Correlation, stock-selection, and Gaussian-distribution routines."""

from __future__ import annotations

import base64
from io import BytesIO
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import dcor
from scipy import stats
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform


METRIC_LABELS = {
    "pearson": "Pearson",
    "nmi": "Mutual Information",
    "distance": "Distance Correlation",
}

ALGORITHM_LABELS = {
    "greedy_average": "Aşamalı ekleme — ortalama bağı en düşük hisse",
    "max_min": "En güçlü çifti sınırla — en yüksek ikili bağı düşür",
    "hierarchical": "Kümeleme — farklı kümelerden hisse seç",
    "local_swap": "Yerel takas — hisseleri değiştirerek iyileştir",
    "consensus": "Ölçüt uzlaşısı — seçilen yöntemlerin sıralamalarını birleştir",
}

ALGORITHM_DESCRIPTIONS = {
    "greedy_average": "Her adımda mevcut gruba ortalama bağı en düşük hisseyi ekler.",
    "max_min": "Portföydeki en güçlü hisse çiftinin bağını düşük tutar.",
    "hierarchical": "Benzer hisseleri kümeler, farklı kümelerden seçim yapar.",
    "local_swap": "Hisseleri değiştirerek portföyün ortalama bağını iyileştirir.",
    "consensus": "Seçilen ölçütlerin sıralamalarını birleştirir; ham katsayıları ortalamaz.",
}



def pearson_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Pearson matrix calculated from the same synchronized return panel."""
    matrix = returns.corr(method="pearson")
    matrix = (matrix + matrix.T) / 2
    np.fill_diagonal(matrix.values, 1.0)
    return matrix


def _normalized_mutual_information(x: pd.Series, y: pd.Series) -> float:
    """Five-quantile NMI with the Miller–Madow finite-sample correction."""
    valid = x.notna() & y.notna()
    x = x.loc[valid]
    y = y.loc[valid]
    n = len(x)
    if n < 2:
        return np.nan

    joint_prob = pd.crosstab(x, y, normalize=True).to_numpy(dtype=float)
    p_x = joint_prob.sum(axis=1, keepdims=True)
    p_y = joint_prob.sum(axis=0, keepdims=True)
    p_independent = p_x @ p_y
    mask = joint_prob > 0

    mutual_info = float(np.sum(
        joint_prob[mask] * np.log(joint_prob[mask] / p_independent[mask])
    ))
    # Same correction used in Mutual_İnfo_v2.ipynb.
    mutual_info -= (
        (np.count_nonzero(p_x) - 1) * (np.count_nonzero(p_y) - 1) / (2 * n)
    )

    px = p_x[p_x > 0]
    py = p_y[p_y > 0]
    entropy_x = float(-np.sum(px * np.log(px)))
    entropy_y = float(-np.sum(py * np.log(py)))
    denominator = entropy_x + entropy_y

    if denominator <= 0:
        return 0.0

    # NMI is theoretically bounded by [0, 1]; the finite-sample correction
    # can produce tiny negative estimates, so keep the reported range valid.
    return float(np.clip((2 * mutual_info) / denominator, 0.0, 1.0))


def nmi_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Build the normalized mutual-information matrix."""
    discrete = pd.DataFrame(index=returns.index)
    for ticker in returns.columns:
        series = returns[ticker]
        try:
            discrete[ticker] = pd.qcut(
                series,
                q=5,
                labels=False,
                duplicates="drop",
            )
        except ValueError:
            # A constant/tied series has no useful information content.
            discrete[ticker] = 0

    assets = discrete.columns.tolist()
    matrix = pd.DataFrame(np.eye(len(assets)), index=assets, columns=assets, dtype=float)

    for i, j in combinations(range(len(assets)), 2):
        value = _normalized_mutual_information(
            discrete.iloc[:, i], discrete.iloc[:, j]
        )
        matrix.iat[i, j] = value
        matrix.iat[j, i] = value

    return matrix


def distance_correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """
    Build the distance-correlation matrix with dcor's AVL method.

    The uploaded notebook stores every N×N centered distance matrix at once.
    The AVL implementation computes each univariate pair without retaining
    that large 3-D collection, which is safer for Render's small free instance.
    """
    assets = returns.columns.tolist()
    values = returns.to_numpy(dtype=np.float64)
    n_assets = len(assets)
    matrix = np.eye(n_assets, dtype=float)

    for i in range(n_assets):
        x = values[:, i].reshape(-1, 1)
        for j in range(i + 1, n_assets):
            y = values[:, j].reshape(-1, 1)
            score = float(dcor.distance_correlation(x, y, method="avl"))
            matrix[i, j] = score
            matrix[j, i] = score

    return pd.DataFrame(matrix, index=assets, columns=assets)


def compute_matrices(
    returns: pd.DataFrame, selected_metrics: list[str]
) -> dict[str, pd.DataFrame]:
    matrices: dict[str, pd.DataFrame] = {}
    for metric in selected_metrics:
        if metric == "pearson":
            matrices[metric] = pearson_matrix(returns)
        elif metric == "nmi":
            matrices[metric] = nmi_matrix(returns)
        elif metric == "distance":
            matrices[metric] = distance_correlation_matrix(returns)
        else:
            raise ValueError(f"Bilinmeyen korelasyon ölçütü: {metric}")
    return matrices


def _score_matrix(
    matrix: pd.DataFrame,
    metric: str,
    algorithm: str,
) -> pd.DataFrame:
    scores = matrix.copy().astype(float)
    if metric == "pearson":
        scores = scores.abs()
    scores = scores.clip(lower=0, upper=1)
    np.fill_diagonal(scores.values, 0.0)
    return scores


def consensus_matrix(matrices: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Combine selected measures by average pairwise percentile rank.
    Raw Pearson, NMI, and distance-correlation values are not averaged directly.
    """
    if len(matrices) < 2:
        raise ValueError("Ortak sıralama için en az iki korelasyon türü seçin.")

    names = list(next(iter(matrices.values())).index)
    pair_ranks: list[pd.DataFrame] = []

    for metric, matrix in matrices.items():
        scores = matrix.abs() if metric == "pearson" else matrix.copy()
        scores = scores.clip(lower=0, upper=1)
        np.fill_diagonal(scores.values, 0.0)

        upper_pairs = [
            scores.iat[i, j]
            for i, j in combinations(range(len(names)), 2)
        ]
        ranks = pd.Series(upper_pairs, dtype=float).rank(pct=True, method="average")
        rank_matrix = pd.DataFrame(0.0, index=names, columns=names)
        for rank_value, (i, j) in zip(ranks.tolist(), combinations(range(len(names)), 2)):
            rank_matrix.iat[i, j] = rank_value
            rank_matrix.iat[j, i] = rank_value
        pair_ranks.append(rank_matrix)

    combined = sum(pair_ranks) / len(pair_ranks)
    np.fill_diagonal(combined.values, 0.0)
    return combined


def _objective(scores: pd.DataFrame, selected: list[str]) -> float:
    if len(selected) < 2:
        return 0.0
    sub = scores.loc[selected, selected].to_numpy(dtype=float)
    return float(sub[np.triu_indices(len(selected), k=1)].mean())


def _greedy_select(
    scores: pd.DataFrame,
    count: int,
    maximize: bool,
    rule: str = "average",
) -> list[str]:
    names = scores.index.tolist()
    overall = scores.mean(axis=1)
    first = overall.idxmax() if maximize else overall.idxmin()
    selected = [first]
    remaining = [name for name in names if name != first]

    while len(selected) < count:
        candidates: list[tuple[float, str]] = []
        for ticker in remaining:
            relationships = scores.loc[ticker, selected].to_numpy(dtype=float)
            if rule == "max_min":
                # Low: keep the worst pair as small as possible.
                # High: make even the weakest pair as strong as possible.
                value = float(relationships.min() if maximize else relationships.max())
            else:
                value = float(relationships.mean())
            candidates.append((value, ticker))

        chosen = (max if maximize else min)(candidates, key=lambda item: item[0])[1]
        selected.append(chosen)
        remaining.remove(chosen)

    return selected


def _local_swap(
    scores: pd.DataFrame,
    count: int,
    maximize: bool,
    start: list[str] | None = None,
    max_rounds: int = 150,
) -> list[str]:
    names = scores.index.tolist()
    chosen = list(start or _greedy_select(scores, count, maximize, "average"))
    chosen = chosen[:count]
    chosen_set = set(chosen)

    for _ in range(max_rounds):
        current = _objective(scores, chosen)
        best_value = current
        best_swap = None

        for old in list(chosen):
            for new in names:
                if new in chosen_set:
                    continue
                candidate = [new if item == old else item for item in chosen]
                value = _objective(scores, candidate)
                better = value > best_value + 1e-12 if maximize else value < best_value - 1e-12
                if better:
                    best_value = value
                    best_swap = (old, new)

        if best_swap is None:
            break

        old, new = best_swap
        chosen[chosen.index(old)] = new
        chosen_set.remove(old)
        chosen_set.add(new)

    return chosen


def _hierarchical_select(
    scores: pd.DataFrame,
    count: int,
) -> list[str]:
    names = scores.index.tolist()
    distance = (1.0 - scores).clip(lower=0.0, upper=1.0)
    np.fill_diagonal(distance.values, 0.0)

    condensed = squareform(distance.to_numpy(dtype=float), checks=False)
    tree = linkage(condensed, method="average")
    labels = cut_tree(tree, n_clusters=[count]).reshape(-1)

    clusters: dict[int, list[str]] = {}
    for ticker, label in zip(names, labels):
        clusters.setdefault(int(label), []).append(ticker)

    selected: list[str] = []
    for cluster in clusters.values():
        if len(cluster) == 1:
            selected.append(cluster[0])
            continue
        # Pick the cluster member with the smallest mean relationship
        # to the other members of the same cluster.
        within = scores.loc[cluster, cluster].copy()
        np.fill_diagonal(within.values, np.nan)
        means = within.mean(axis=1)
        selected.append(means.idxmin())

    return selected[:count]


def select_assets(
    matrix: pd.DataFrame,
    metric: str,
    count: int,
    algorithm: str,
    maximize: bool = False,
    precomputed_scores: bool = False,
) -> list[str]:
    """Select exactly `count` shares using the requested strategy."""
    if count < 2 or count > len(matrix):
        raise ValueError("Hisse sayısı, kullanılabilir hisse evrenine uygun değil.")

    if precomputed_scores:
        scores = matrix.copy().astype(float)
        np.fill_diagonal(scores.values, 0.0)
    else:
        scores = _score_matrix(matrix, metric, algorithm)

    if algorithm == "greedy_average":
        return _greedy_select(scores, count, maximize, "average")

    if algorithm == "max_min":
        return _greedy_select(scores, count, maximize, "max_min")

    if algorithm == "hierarchical":
        if maximize:
            # A high-correlation group is better found by maximizing its
            # internal pairwise score than by selecting cluster representatives.
            return _local_swap(scores, count, True)
        return _hierarchical_select(scores, count)

    if algorithm in {"local_swap", "consensus"}:
        start = _greedy_select(scores, count, maximize, "average")
        return _local_swap(scores, count, maximize, start=start)

    raise ValueError("Geçersiz seçim algoritması.")


def matrix_to_html(matrix: pd.DataFrame, metric: str) -> str:
    """Render all dependence measures on one blue-low / red-high strength scale.

    Pearson's displayed coefficient keeps its sign. Its heatmap colour uses
    abs(Pearson), because selection is based on relationship strength, not sign.
    NMI and distance correlation already express non-negative dependence strength.
    """
    headers = "".join(f"<th>{str(name)}</th>" for name in matrix.columns)
    rows = []
    for row_name in matrix.index:
        cells = []
        for col_name in matrix.columns:
            value = float(matrix.loc[row_name, col_name])
            strength = abs(value) if metric == "pearson" else value
            strength = float(np.clip(strength, 0.0, 1.0))
            # Fixed endpoints for every matrix; no data-dependent colour limits.
            low = np.array([35, 75, 112], dtype=float)
            mid = np.array([226, 235, 245], dtype=float)
            high = np.array([220, 91, 82], dtype=float)
            if strength <= 0.5:
                t = strength / 0.5
                rgb = low * (1 - t) + mid * t
            else:
                t = (strength - 0.5) / 0.5
                rgb = mid * (1 - t) + high * t
            color = "#%02x%02x%02x" % tuple(np.clip(rgb, 0, 255).astype(int))
            text_color = "#101b2b" if 0.22 <= strength <= 0.82 else "#ffffff"
            shown = f"{value:.3f}" if metric == "nmi" else f"{value:.2f}"
            cells.append(
                f'<td style="background:{color};color:{text_color}">{shown}</td>'
            )
        rows.append(f"<tr><th>{str(row_name)}</th>{''.join(cells)}</tr>")
    return (
        '<table class="matrix-table"><thead><tr><th></th>' + headers +
        '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table>'
    )


def _series_stats(series: pd.Series) -> dict:
    values = series.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    if len(values) < 8:
        raise ValueError("Gauss analizi için en az 8 gözlem gerekli.")

    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1))
    skewness = float(stats.skew(values, bias=False))
    excess_kurtosis = float(stats.kurtosis(values, fisher=True, bias=False))

    # 0–100 descriptive similarity index. A normal distribution has skew=0
    # and excess kurtosis=0, hence score=100. This is not a probability.
    moment_distance = float(np.sqrt(skewness**2 + (excess_kurtosis / 2.0)**2))
    gaussian_similarity = float(100.0 / (1.0 + moment_distance))
    return {
        "n": int(len(values)),
        "mean": mean,
        "std": std,
        "skewness": skewness,
        "excess_kurtosis": excess_kurtosis,
        "gaussian_similarity": gaussian_similarity,
        "moment_distance": moment_distance,
    }


def _figure_base64(fig) -> str:
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("ascii")


def distribution_plot(series: pd.Series, title: str) -> tuple[str, dict]:
    """Single clean histogram with a fitted Gaussian curve; all observations shown."""
    clean = series.replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    values = clean.to_numpy(dtype=float)
    result = _series_stats(clean)
    mu, sigma = result["mean"], result["std"]
    if sigma <= 0 or not np.isfinite(sigma):
        raise ValueError("Standart sapma sıfır veya geçersiz; Gauss eğrisi çizilemedi.")

    fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#fbfcfe")
    lo, hi = float(np.min(values)), float(np.max(values))
    if not np.isfinite(lo + hi) or hi <= lo:
        lo, hi = mu - 4 * sigma, mu + 4 * sigma
    pad = max((hi - lo) * 0.06, sigma * 0.15)
    xs = np.linspace(lo - pad, hi + pad, 500)
    bins = min(60, max(20, int(np.sqrt(len(values)) * 1.5)))
    ax.hist(values, bins=bins, density=True, color="#6b9bd0", alpha=0.74,
            edgecolor="white", linewidth=0.55, label="Günlük getiriler")
    ax.plot(xs, stats.norm.pdf(xs, loc=mu, scale=sigma), color="#d75e55",
            linewidth=2.5, label="Gauss eğrisi")
    ax.set_title(title, fontsize=11, fontweight="semibold", pad=12)
    ax.set_xlabel("Günlük log-getiri ×1000")
    ax.set_ylabel("Yoğunluk")
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    return _figure_base64(fig), result


def portfolio_log_returns(returns: pd.DataFrame, tickers: list[str]) -> pd.Series:
    """Equal-weight portfolio daily log returns in the conventional positive direction."""
    simple_returns = np.expm1(returns.loc[:, tickers])
    portfolio_daily = simple_returns.mean(axis=1, skipna=True).dropna()
    portfolio_index = (1.0 + portfolio_daily).cumprod() * 100.0
    log_values = np.log(portfolio_index / portfolio_index.shift(1)) * 1000.0
    return log_values.replace([np.inf, -np.inf], np.nan).dropna()


def gaussian_package(
    returns: pd.DataFrame,
    tickers: list[str],
    title: str,
    individual_plots: bool = False,
) -> dict:
    """Create the equal-weight portfolio's distribution and optional individual charts."""
    portfolio_series = portfolio_log_returns(returns, tickers)
    portfolio_image, portfolio_stats = distribution_plot(
        portfolio_series, title
    )
    individual = []
    if individual_plots:
        for ticker in tickers:
            image_data, stock_stats = distribution_plot(
                returns[ticker] * 1000.0, ticker
            )
            individual.append({"ticker": ticker, "image": image_data, "stats": stock_stats})
    return {
        "title": title,
        "tickers": tickers,
        "portfolio_image": portfolio_image,
        "portfolio_stats": portfolio_stats,
        "individual": individual,
        "portfolio_series": portfolio_series,
    }


def compare_portfolio_plot(
    low_series: pd.Series,
    high_series: pd.Series,
    title: str,
) -> str:
    low = low_series.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    high = high_series.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    lo, hi = -120.0, 120.0
    bins = np.linspace(lo, hi, 61)
    xs = np.linspace(lo, hi, 500)

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for values, label in [(low, "En düşük ilişki"), (high, "En yüksek ilişki")]:
        mu = float(np.mean(values))
        sigma = float(np.std(values, ddof=1))
        visible = values[(values >= lo) & (values <= hi)]
        ax.hist(visible, bins=bins, density=True, alpha=0.35, label=f"{label} — gözlem")
        ax.plot(
            xs,
            stats.norm.pdf(xs, loc=mu, scale=sigma),
            linewidth=1.8,
            label=f"{label} — normal eğri",
        )
    ax.set_title(title)
    ax.set_xlabel("ln(Pₜ/Pₜ₊₁) × 1000")
    ax.set_ylabel("Olasılık yoğunluğu")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _figure_base64(fig)
