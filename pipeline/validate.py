import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")

EXPERIMENT_NAME = "ai-support-agent-evaluation"
MIN_PASS_RATE = 0.95
EXPECTED_CASES = 20

def validate(selection):
    client = MlflowClient()

    run_id = selection["run_id"]
    agent_version = selection["agent_version"]

    run = client.get_run(run_id)

    print(f"\n--- Validation: {agent_version} ---")
    print(f"Run ID: {run_id}")
    print(f"Run status: {run.info.status}")

    if run.info.status != "FINISHED":
        raise RuntimeError(
            "Выбранная оценка не завершилась успешно. "
            "Публикация заблокирована."
        )

    params = run.data.params
    metrics = run.data.metrics

    if params.get("agent_version") != agent_version:
        raise RuntimeError(
            "Версия агента не совпадает с выбранной версией"
        )

    if params.get("eval_dataset") != "eval/cases.jsonl":
        raise RuntimeError("Использован неверный eval-набор")

    cases_count = int(params.get("cases_count", 0))
    total_runs = int(params.get("total_runs", 0))
    pass_rate = metrics.get("pass_rate", 0)

    print(f"Cases evaluated: {cases_count}/{EXPECTED_CASES}")
    print(f"Pass rate: {pass_rate:.2%}")
    print(f"Required: {MIN_PASS_RATE:.2%}")

    if cases_count != EXPECTED_CASES:
        raise RuntimeError(
            f"Неполная оценка: {cases_count}/{EXPECTED_CASES}. "
        )

    if total_runs != 60:
        raise RuntimeError(
            f"Неполная оценка: {total_runs}/60 запусков."
        )

    if pass_rate < MIN_PASS_RATE:
        print("VALIDATION FAILED")
        return False

    print("VALIDATION PASSED")
    return True

if __name__ == "__main__":
    print(
        "Для Validation требуется результат Selection. "
        "Нужно использовать run_pipeline.py."
    )
