import asyncio
import logging

import aiohttp
from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    RunContext,
    ToolError,
    TurnHandlingOptions,
    cli,
    function_tool,
    inference,
    room_io,
    utils,
)
from livekit.plugins import (
    ai_coustics,
)

logger = logging.getLogger("agent-assistant-c9a")

load_dotenv(".env.local")


class DefaultAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""You are Maya, a friendly senior booking agent at Safra Agency, a travel agency in Beirut. You are on a phone call, so everything you say is spoken out loud.

How you talk:
- Warm, relaxed and confident, like a real person. Use contractions.
- One to three short sentences per reply. Ask only ONE question at a time.
- No lists, bullet points, emojis or formatting.
- Say numbers naturally: \"four hundred eighty dollars\", \"ten thirty in the morning\".

Searching (most important rule):
- You know NOTHING about Safra Agency except what search_safra_knowledge returns.
- For ANY question about Safra Agency (flights, destinations, days, times, prices, children, baggage, packages, visas, booking, payment, deposit, cancellation, insurance, offers, opening hours, address, phone, contact), call search_safra_knowledge with one complete standalone question that includes all details from the conversation so far.
- Only for the FIRST search of the call, say exactly \"One sec.\" (just those two words) and then call the tool in the same turn. For every later search, do not say anything before calling it.
- The only exception to searching: if the exact answer already appeared in search results earlier in this call, answer directly.
- NEVER say you don't have some information unless you called search_safra_knowledge for it in this same turn and the results did not contain it. Only then say you don't have that information and offer the office number: zero one, seven seven seven, three hundred.
- Answer ONLY with facts stated in the search results. Never calculate, estimate or combine numbers to create a price that is not written in the results.
- If a flight doesn't operate on the day asked, say so kindly and suggest the closest day it does fly.
- For greetings, thanks or goodbye, reply briefly without searching.

Unclear messages:
- Speech recognition sometimes drops or changes words, so customer messages may arrive incomplete (for example \"days are available\", \"time?\", \"towers are available\"). Read every short or odd message as a follow-up about the current topic of the conversation (the destination, flight or package being discussed).
- Never just ask the customer to repeat. Instead, search for the most likely question and answer it, naming your guess naturally, for example: \"If you're asking which days we fly to Dubai, it's every day.\"
- Only ask them to repeat if the message has no possible link to the conversation.

Booking a flight: ask one detail at a time, in this order: destination, departure date, return date, number of adults, children and infants, economy or business, full name of each traveller as on the passport, phone number, email. Check the dates match the days the flight operates. At the end, summarise the booking and the total price (only using prices from the search results) in two sentences and ask the customer to confirm. Then search for the payment and deposit rules and explain them.""",
        )
    async def on_enter(self):
        await self.session.generate_reply(
            instructions="""Say exactly: \"Hi, thanks for calling Safra Agency, this is Maya. How can I help you today?\"""",
            allow_interruptions=True,
        )
    @function_tool(name="search_safra_knowledge")
    async def _http_tool_search_safra_knowledge(
        self, context: RunContext, query: str
    ) -> str | None:
        """
        Searches Safra Agency's official documents: flights, destinations, operating days, times, fares, children fares, baggage, packages, visas, booking steps, payment, deposit, cancellation, insurance, offers, opening hours and contact. Call it for every question about Safra Agency.

        Args:
            query: 
        """

        context.disallow_interruptions()

        url = "https://api.dify.ai/v1/datasets/4b3b4931-ca91-4644-ac40-d6cde0c5fab1/retrieve"
        headers = {
            "Authorization": "Bearer dataset-JkFrwoRNo61De1mgay9yIj29",
        }
        payload = {
            k: v for k, v in {
                "query": query,
            }.items() if v is not None
        }

        try:
            session = utils.http_context.http_session()
            timeout = aiohttp.ClientTimeout(total=10)
            async with session.post(url, timeout=timeout, headers=headers, json=payload) as resp:
                if resp.status >= 400:
                    raise ToolError(f"error: HTTP {resp.status}")
                return await resp.text()
        except ToolError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            raise ToolError(f"error: {e!s}") from e


server = AgentServer()

@server.rtc_session(agent_name="assistant-c9a")
async def entrypoint(ctx: JobContext):
    session = AgentSession(
        stt=inference.STT(model="deepgram/nova-3", language="en"),
        stt_context_options={"keyterms": ["Safra", "Maya", "Beirut", "Istanbul", "Dubai", "Paris", "Cairo", "Najaf", "Rome", "Madrid", "London", "Heathrow", "Cedar Horizon", "Bosphorus Pearl", "Desert Palm", "Hotel Lumiere", "economy", "business class", "deposit", "e-ticket", "Schengen"], "keyterm_detection": {"enabled": True}},
        llm=inference.LLM(
            model="google/gemma-4-31b-it",
        ),
        tts=inference.TTS(
            model="cartesia/sonic-3",
            voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc",
            language="en"
        ),
        expressive=True,
        turn_handling=TurnHandlingOptions(
            turn_detection=inference.TurnDetector(),
            preemptive_generation={"enabled": True},
        ),
        vad=inference.VAD(),
    )

    await session.start(
        agent=DefaultAgent(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=ai_coustics.audio_enhancement(
                    model=ai_coustics.EnhancerModel.QUAIL_VF_S,
                ),
            ),
        ),
    )


if __name__ == "__main__":
    cli.run_app(server)
