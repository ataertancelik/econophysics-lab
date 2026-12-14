"""Django views for the Econophysics Lab correlation tool."""
from __future__ import annotations

from uuid import uuid4
import base64
import logging

from django.core.cache import cache
from django.shortcuts import render

from .services.analysis import (
    ALGORITHM_LABELS,
    ALGORITHM_DESCRIPTIONS,
    METRIC_LABELS,
    compute_matrices,
    consensus_matrix,
    distribution_plot,
    gaussian_package,
    matrix_to_html,
    mean_universe_scores,
    pair_strength_summary,
    select_assets,
)
from .services.market_data import COUNTRY_LABELS, MarketDataError, get_market_returns
from .services.universes import UNIVERSES

logger = logging.getLogger(__name__)

METRIC_OPTIONS = [{"key": key, "label": label} for key, label in METRIC_LABELS.items()]
ALGORITHM_OPTIONS = [
    {"key": key, "label": label, "description": ALGORITHM_DESCRIPTIONS[key]}
    for key, label in ALGORITHM_LABELS.items()
]
ANALYSIS_OPTIONS = [
    {"key": "low", "label": "En düşük ilişki grubunun dağılımı"},
    {"key": "high", "label": "En yüksek ilişki grubunun dağılımı"},
    {"key": "individual", "label": "Seçilen hisselerin tekil dağılımları"},
]


def home(request):
    return render(request, "core/home.html")


def _form_context(
    country="Turkey", stock_count=6, selected_metrics=None, decimals=7,
    algorithm="greedy_average", selected_analysis_types=None,
):
    return {
        "country_options": [
            {"key": key, "label": COUNTRY_LABELS[key], "count": len(UNIVERSES[key])}
            for key in ["USA", "Turkey", "Japan", "Germany", "UK", "China"]
        ],
        "metric_options": METRIC_OPTIONS,
        "algorithm_options": ALGORITHM_OPTIONS,
        "analysis_options": ANALYSIS_OPTIONS,
        "decimal_options": list(range(1, 11)) + [12],
        "country": country,
        "stock_count": stock_count,
        "selected_metrics": selected_metrics if selected_metrics is not None else ["pearson", "nmi", "distance"],
        "decimals": decimals,
        "algorithm": algorithm,
        "selected_analysis_types": selected_analysis_types if selected_analysis_types is not None else ["low", "high", "individual"],
    }


def _matrix_results(state):
    results = []
    for metric in state["metrics"]:
        low_tickers = state["low_selection"][metric]
        high_tickers = state["high_selection"][metric]
        matrix = state["matrices"][metric]
        low_summary = pair_strength_summary(matrix, metric, low_tickers)
        high_summary = pair_strength_summary(matrix, metric, high_tickers)
        global_scores = mean_universe_scores(matrix, metric).sort_values()
        global_high_scores = mean_universe_scores(matrix, metric).sort_values(ascending=False)
        results.append({
            "metric": metric,
            "metric_label": METRIC_LABELS[metric],
            "low_tickers": low_tickers,
            "high_tickers": high_tickers,
            "low_matrix_html": matrix_to_html(matrix.loc[low_tickers, low_tickers], metric),
            "high_matrix_html": matrix_to_html(matrix.loc[high_tickers, high_tickers], metric),
            "full_matrix_html": matrix_to_html(matrix, metric),
            "low_summary": low_summary,
            "high_summary": high_summary,
            "global_rankings": [
                {"ticker": ticker, "score": float(score)}
                for ticker, score in global_scores.head(min(10, len(global_scores))).items()
            ],
            "global_high_rankings": [
                {"ticker": ticker, "score": float(score)}
                for ticker, score in global_high_scores.head(min(10, len(global_high_scores))).items()
            ],
        })
    return results


def _make_individual_results(state, metric):
    low_tickers = state["low_selection"][metric]
    high_tickers = state["high_selection"][metric]
    tickers = list(dict.fromkeys(low_tickers + high_tickers))
    individual = []
    for ticker in tickers:
        image_data, stock_stats = distribution_plot(
            state["returns"][ticker] * 1000.0, ticker
        )
        individual.append({"ticker": ticker, "image": image_data, "stats": stock_stats})
    scores = [item["stats"]["gaussian_similarity"] for item in individual]
    average = float(sum(scores) / len(scores)) if scores else None
    return individual, average


def _analysis_results(state, selected_types):
    results = []
    for metric in state["metrics"]:
        item = {"metric": metric, "metric_label": METRIC_LABELS[metric]}
        if "low" in selected_types:
            item["low"] = gaussian_package(
                state["returns"], state["low_selection"][metric],
                f"En düşük ilişki grubu · {METRIC_LABELS[metric]}",
            )
        if "high" in selected_types:
            item["high"] = gaussian_package(
                state["returns"], state["high_selection"][metric],
                f"En yüksek ilişki grubu · {METRIC_LABELS[metric]}",
            )
        if "individual" in selected_types:
            individual, average = _make_individual_results(state, metric)
            item["individual"] = individual
            item["individual_average"] = average
        results.append(item)
    return results


def _restore_state_context(state, token, selected_analysis_types=None):
    context = _form_context(
        country=state["country"],
        stock_count=state["stock_count"],
        selected_metrics=state["metrics"],
        decimals=state["decimals"],
        algorithm=state["algorithm"],
        selected_analysis_types=selected_analysis_types,
    )
    context.update({
        "metadata": state["metadata"],
        "matrix_results": _matrix_results(state),
        "token": token,
        "algorithm_label": ALGORITHM_LABELS[state["algorithm"]],
        "algorithm_key": state["algorithm"],
        "algorithm_description": ALGORITHM_DESCRIPTIONS[state["algorithm"]],
    })
    return context


def correlation(request):
    if request.method != "POST":
        return render(request, "core/correlation.html", _form_context())

    action = request.POST.get("action", "matrix")
    if action == "analyze":
        token = request.POST.get("token", "")
        state = cache.get(f"correlation_result_{token}")
        if state is None:
            context = _form_context()
            context["error"] = "Analiz oturumu sona ermiş. Matrisleri yeniden oluşturun."
            return render(request, "core/correlation.html", context)
        selected_types = [x for x in request.POST.getlist("analysis_types") if x in {"low", "high", "individual"}]
        context = _restore_state_context(state, token, selected_types)
        if not selected_types:
            context["error"] = "En az bir dağılım türü seçin."
            return render(request, "core/correlation.html", context)
        try:
            context["analysis_results"] = _analysis_results(state, selected_types)
            context["selected_analysis_types"] = selected_types
            context["analysis_done"] = True
            return render(request, "core/correlation.html", context)
        except Exception as exc:
            logger.exception("Gaussian analysis failed")
            context["error"] = f"Dağılım analizi yapılamadı: {exc}"
            return render(request, "core/correlation.html", context)

    country = request.POST.get("country", "Turkey")
    try:
        stock_count = int(request.POST.get("stock_count", "6"))
        decimals = int(request.POST.get("decimals", "7"))
    except (TypeError, ValueError):
        context = _form_context()
        context["error"] = "Hisse sayısı ve ondalık basamak sayısı tam sayı olmalı."
        return render(request, "core/correlation.html", context)

    metrics = [m for m in request.POST.getlist("metrics") if m in METRIC_LABELS]
    algorithm = request.POST.get("algorithm", "greedy_average")
    context = _form_context(country, stock_count, metrics, decimals, algorithm)

    if country not in UNIVERSES:
        context["error"] = "Geçersiz ülke seçimi."
        return render(request, "core/correlation.html", context)
    if not metrics:
        context["error"] = "En az bir korelasyon ölçütü seçin."
        return render(request, "core/correlation.html", context)
    if algorithm not in ALGORITHM_LABELS:
        context["error"] = "Geçersiz seçim yöntemi."
        return render(request, "core/correlation.html", context)
    if not 1 <= decimals <= 12:
        context["error"] = "Ondalık basamak sayısı 1 ile 12 arasında olmalı."
        return render(request, "core/correlation.html", context)
    if not 2 <= stock_count <= len(UNIVERSES[country]):
        context["error"] = f"Hisse sayısı 2 ile {len(UNIVERSES[country])} arasında olmalı."
        return render(request, "core/correlation.html", context)
    if algorithm == "consensus" and len(metrics) < 2:
        context["error"] = "Ortak sıralama için en az iki korelasyon ölçütü seçin."
        return render(request, "core/correlation.html", context)

    try:
        returns, metadata = get_market_returns(country)
        if stock_count > returns.shape[1]:
            raise MarketDataError(f"Temizlikten sonra yalnızca {returns.shape[1]} kullanılabilir hisse kaldı.")
        returns = returns.round(decimals)
        matrices = compute_matrices(returns, metrics)

        if algorithm == "consensus":
            combined = consensus_matrix(matrices)
            low = select_assets(combined, "consensus", stock_count, "consensus", maximize=False, precomputed_scores=True)
            high = select_assets(combined, "consensus", stock_count, "consensus", maximize=True, precomputed_scores=True)
            low_selection = {metric: low for metric in metrics}
            high_selection = {metric: high for metric in metrics}
        else:
            low_selection = {
                metric: select_assets(matrices[metric], metric, stock_count, algorithm, maximize=False)
                for metric in metrics
            }
            high_selection = {
                metric: select_assets(matrices[metric], metric, stock_count, algorithm, maximize=True)
                for metric in metrics
            }

        token = uuid4().hex
        state = {
            "country": country,
            "stock_count": stock_count,
            "decimals": decimals,
            "algorithm": algorithm,
            "metrics": metrics,
            "metadata": metadata,
            "returns": returns,
            "matrices": matrices,
            "low_selection": low_selection,
            "high_selection": high_selection,
        }
        cache.set(f"correlation_result_{token}", state, timeout=30 * 60)
        context = _restore_state_context(state, token)
        return render(request, "core/correlation.html", context)

    except (MarketDataError, ValueError) as exc:
        context["error"] = str(exc)
        return render(request, "core/correlation.html", context)
    except Exception:
        logger.exception("Correlation matrix calculation failed")
        context["error"] = "Hesaplama başarısız oldu. Sunucu kayıtlarını kontrol edin."
        return render(request, "core/correlation.html", context)
