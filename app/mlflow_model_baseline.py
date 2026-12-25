import mlflow.pyfunc
import pandas as pd

from app.agent import run_agent

class SupportAgentBaselineModel(mlflow.pyfunc.PythonModel):

    def predict(
        self, 
        context, 
        model_input: pd.DataFrame, 
        params=None
    ) -> list[dict]:
        results = []

        for message in model_input["message"]:
            response = run_agent(message)
            results.append(response)

        return results