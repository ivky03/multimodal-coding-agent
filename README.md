# Multimodal Coding Agent

Give it a coding problem as text or as an image. A team of AI agents reads it, writes a Python solution, runs that solution in a sandbox and explains the result.

**Status:** in development. Work is tracked in this repo's issues.

## Planned design

| Step | Tool |
|---|---|
| Read the problem from an image | Gemini |
| Write the solution | Groq |
| Run the code safely | E2B sandbox |
| Explain the result | Groq |
| User interface | Streamlit |

## Credits

Based on the [multimodal coding agent team](https://github.com/Shubhamsaboo/awesome-llm-apps/tree/main/advanced_ai_agents/multi_agent_apps/agent_teams/multimodal_coding_agent_team) from awesome-llm-apps.
