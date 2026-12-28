"""Use KodeAgent to build and compare regression models on a dataset."""

from kodeagent import CodeActAgent, print_response
from kodeagent import tools as dtools


MODEL = 'gemini/gemini-2.5-flash-lite'  # Swap via LiteLLM (e.g., 'openai/gpt-5.4-mini')

ml_agent = CodeActAgent(
    name='ML Agent',
    model_name=MODEL,
    tools=[
        dtools.load_csv,
        dtools.train_regression_model,
        dtools.evaluate_model,
    ],
    litellm_params={'temperature': 0, 'timeout': 60},
)