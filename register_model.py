import mlflow
from mlflow.tracking import MlflowClient

EXPERIMENT_NAME = "ai-support-agent-evaluation"
MODEL_NAME = "ai-support-agent-candidate"

mlflow.set_tracking_uri("sqlite:///mlflow.db")


def register_model(selection):
    agent_version = selection["agent_version"]
    run_id = selection["run_id"]

    if agent_version == "baseline":
        from app.agent import SYSTEM_PROMPT
        from app.mlflow_model_baseline import SupportAgentBaselineModel

        model_class = SupportAgentBaselineModel
        prompt_version = "baseline-v1"

    elif agent_version == "candidate":
        from app.agent_candidate import SYSTEM_PROMPT
        from app.mlflow_model import SupportAgentModel

        model_class = SupportAgentModel
        prompt_version = "candidate_v1"

    elif agent_version == "candidate_2":
        from app.agent_candidate_2 import SYSTEM_PROMPT
        from app.mlflow_model_2 import SupportAgentModel2

        model_class = SupportAgentModel2
        prompt_version = "candidate_2"

    else:
        raise RuntimeError(
            f"Регистрация версии {agent_version} пока не поддерживается"
        )

    client = MlflowClient()

    eval_run = client.get_run(run_id)

    if eval_run.info.status != "FINISHED":
        raise RuntimeError("Evaluation run не завершился успешно")

    if eval_run.data.params.get("agent_version") != agent_version:
        raise RuntimeError("Версия агента не совпадает с Evaluation run")

    if eval_run.data.params.get("eval_dataset") != "eval/cases.jsonl":
        raise RuntimeError("Использован неверный eval-набор")

    pass_rate = eval_run.data.metrics.get("pass_rate", 0)
    cases_count = int(eval_run.data.params.get("cases_count", 0))

    if cases_count != 20 or pass_rate < 0.95:
        raise RuntimeError(
            "Регистрация заблокирована: Evaluation не прошел quality gate"
        )
    
    versions = client.search_model_versions(
        f"name='{MODEL_NAME}'"
    )

    for version in versions:
        registered_run = client.get_run(version.run_id)

        if (
            registered_run.data.params.get("source_eval_run_id") == run_id
        ):
            print(
                f"Эта оценка уже зарегистрирована "
                f"в версии {version.version}"
            )
            return
    
    with mlflow.start_run(run_name=f"registry-{agent_version}"):
        mlflow.log_params({
            "agent_version": agent_version,
            "prompt_version": prompt_version,
            "source_eval_run_id": run_id,
            "eval_cases": cases_count,
            "eval_pass_rate": pass_rate
        })

        mlflow.log_text(
            SYSTEM_PROMPT,
            "prompt/system_prompt.txt"
        )

        mlflow.pyfunc.log_model(
            name=f"support-agent-{agent_version}",
            python_model=model_class(),
            code_paths=["app", "data"],
            registered_model_name=MODEL_NAME,
            pip_requirements=[
                "mlflow==3.18.2",
                "pydantic==2.14.4",
                "python-dotenv",
                "pandas"
            ]
        )

    print(f"Модель зарегистрирована: {MODEL_NAME}")
    print(f"Версия агента: {agent_version}")
    print(f"Evaluation pass rate: {pass_rate:.2%}")
    print(f"Evaluation run ID: {run_id}")

if __name__ == "__main__":
    raise RuntimeError(
        "Передай результат Selection через run_pipeline.py"
    )