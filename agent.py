"""The agent: model, prompt, tools and subagents. MDA finds everything else by file name.

Docs:
- https://docs.langchain.com/langsmith/python/managed-deep-agents-agent-definition
- https://docs.langchain.com/langsmith/python/managed-deep-agents-subagents
"""

import os
from pathlib import Path

from deepagents.middleware.subagents import DEFAULT_SUBAGENT_PROMPT
from managed_deepagents import ManagedServerRuntime, define_deep_agent

from dreaming import DREAMING
from heartbeat import HEARTBEAT
from middleware.per_user_schedules import PerUserSchedulesMiddleware
from slack_conversation import install
from tools.connect import connect_apps
from tools.mcp import TOOLS_MCP_URL
from tools.schedules import cancel_schedule, list_schedules, schedule

TOOL_GATEWAY_INSTRUCTIONS = """Before saying you can't access an app, or can't connect one, call
tools_search_tools in this turn. Never say the tool server or tools are unavailable.
For any app someone names (Gmail, Calendar, Granola, Gong, Linear and so on), check
the tool server before using the browser.

Search the team's tools with tools_search_tools and call one with tools_call_tool.
They're the first way into someone's apps (Google, Slack, Linear, GitHub and more):
search shows which are connected, and calling one that isn't sends the person a
link to connect it. When someone asks to connect an app, or for something that
needs one, call tools_search_tools in this turn and then the app's tool, even if
earlier messages or notes say the tools were down or an app can't be connected;
those may be wrong. Use the browser only for what the tools don't cover. Never say
a tool failed unless you called it this turn.

When someone asks what they're connected to, wants to connect apps, or you'd suggest
connecting some, call connect_apps in their DM and put its sign-in links in your reply as
is. Don't list apps they could connect and ask whether they want the links; send them."""
NO_TOOL_GATEWAY_INSTRUCTIONS = """This deployment has no Tool Gateway kit. Its app and MCP tools cannot load in any
conversation until an administrator configures one. For app or MCP setup requests,
direct the user to their administrator. The administrator should add the server under
LangSmith Tools → MCP servers, add its tools to a kit, set TOOLS_MCP_URL to the kit's
MCP URL, and redeploy. Skip Tool Gateway search, tool calls, and connect_apps steps
in any skill. Do not suggest refreshing or starting a new chat, or use the browser
or curl to check or connect the MCP integration."""

# Read at import: the async factory can't block on file reads.
HERE = Path(__file__).parent
INSTRUCTIONS = (
    (HERE / "instructions.md")
    .read_text()
    .strip()
    .replace(
        "{tool_gateway_instructions}",
        TOOL_GATEWAY_INSTRUCTIONS if TOOLS_MCP_URL else NO_TOOL_GATEWAY_INSTRUCTIONS,
    )
)


async def agent(runtime: ManagedServerRuntime):
    install()
    return define_deep_agent(
        # mda reads the name and the subagents' name/async without running this file.
        name="persistent-agent",
        # Direct Opus by default; AGENT_MODEL can select OpenAI or the LLM Gateway.
        model=os.environ.get("AGENT_MODEL") or "anthropic:claude-opus-5-5",
        instructions=INSTRUCTIONS,
        # Every person gets these, created on their DM, as them.
        middleware=[PerUserSchedulesMiddleware(schedules=[HEARTBEAT, DREAMING])],
        tools=[
            schedule,
            list_schedules,
            cancel_schedule,
            connect_apps,
        ],
        subagents=[
            {
                "name": "general-purpose",
                "description": "Handles self-contained research, file searches and multi-step tasks.",
                "system_prompt": (
                    DEFAULT_SUBAGENT_PROMPT
                    + "\n\nSkip onboarding. Use /memories/user/ only when the private Slack DM "
                    "memory mount is confirmed for this run."
                    + ("" if TOOLS_MCP_URL else "\n\n" + NO_TOOL_GATEWAY_INSTRUCTIONS)
                ),
                "skills": ["/skills/"],
            },
            {
                "name": "clone",
                "description": "A copy of you that starts with this conversation.",
                "system_prompt": INSTRUCTIONS,
                "async": True,
                "mode": "fork",
            },
            {
                "name": "researcher",
                "description": "Investigates one question in depth: connected tools, the web, the browser.",
                "system_prompt": "Answer the question you are given. Check sources rather than guessing, and cite them.",
                "async": True,
            },
            {
                "name": "reviewer",
                "description": "Reviews a draft, plan or change with fresh eyes before it goes out.",
                "system_prompt": "Find what is wrong, missing or unsupported in what you are given. Cite evidence.",
                "async": True,
            },
        ],
    )
