from dotenv import load_dotenv

load_dotenv()

from gaia_agent.agents.main_agent import run_agent
from gaia_agent.models import Inputs


def main() -> None:
    inputs = Inputs(
        system_prompt="You are a helpful assistant",
        user_prompt="find me some recource on best practices to work with Claude Code CLI",
    )
    result = run_agent(inputs)
    print(result)


if __name__ == "__main__":
    main()
