import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "artifacts" / "evaluation"
SELECTION_FILE = RESULTS_DIR / "selected_candidate.json"

EXPECTED_CASES = 20
EXPECTED_RUNS = 60

AGENT_VERSIONS = (
    "baseline",
    "candidate",
    "candidate_2"
)

def select():
    candidates = []

    for agent in AGENT_VERSIONS:
        results_path = RESULTS_DIR / f"{agent}_results.json"

        if not results_path.exists():
            raise FileNotFoundError(
                f"Результаты оценки не найдены: {results_path}"
            )

        with results_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        metrics = data["metrics"]

        if metrics["cases_count"] != EXPECTED_CASES:
            raise RuntimeError(
                f"{agent}: неполная оценка "
                f"({metrics['cases_count']}/{EXPECTED_CASES})"
            )

        if metrics["total_runs"] != EXPECTED_RUNS:
            raise RuntimeError(
                f"{agent}: неверное количество запусков "
                f"({metrics['total_runs']}/{EXPECTED_RUNS})"
            )

        if not data.get("run_id"):
            raise RuntimeError(
                f"{agent}: отсутствует MLflow run_id"
            )

        candidates.append({
            "agent_version": agent,
            "run_id": data["run_id"],
            "metrics": metrics
        })

    selected = max(
        candidates,
        key=lambda item: (
            item["metrics"]["pass_rate"],
            item["metrics"]["stability_rate"],
            -item["metrics"]["avg_duration_seconds"]
        )
    )

    SELECTION_FILE.parent.mkdir(parents=True, exist_ok=True)

    with SELECTION_FILE.open("w", encoding="utf-8") as file:
        json.dump(
            selected,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\n--- Результат Selection ---")
    print(f"Выбрана версия: {selected['agent_version']}")
    print(f"MLflow Run ID: {selected['run_id']}")
    print(f"Pass rate: {selected['metrics']['pass_rate']:.2%}")
    print(
        f"Stability rate: "
        f"{selected['metrics']['stability_rate']:.2%}"
    )
    print(
        f"Среднее время: "
        f"{selected['metrics']['avg_duration_seconds']:.2f} сек."
    )

    return selected

if __name__ == "__main__":
    select()