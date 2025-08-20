from __future__ import annotations as _annotations

import json
import os
import sys

# Add the current directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
from httpx import AsyncClient

# Import from local weather_agent.py - our custom agent implementation
from weather_agent import Deps, weather_agent

try:
    import gradio as gr
except ImportError as e:
    raise ImportError(
        'Please install gradio with `pip install gradio`. You must use python>=3.10.'
    ) from e

TOOL_TO_DISPLAY_NAME = {'get_lat_lng': 'Geocoding API', 'get_weather': 'Weather API'}

client = AsyncClient()
deps = Deps(client=client)


async def run_weather_agent(prompt: str, chatbot: list[dict]):
    """
    Learning Point: Adapting Custom Agents for Gradio
    
    Since our weather_agent is a custom implementation (not a full Pydantic AI agent),
    we need to create a simpler interface that works with our custom run() method.
    """
    # Add user message to chat
    chatbot.append({'role': 'user', 'content': prompt})
    yield chatbot
    
    # Set dependencies on the agent
    weather_agent.deps = deps
    
    try:
        # Add a "thinking" message
        chatbot.append({'role': 'assistant', 'content': '🤖 Thinking...'})
        yield chatbot
        
        # Run the agent and get response
        result = await weather_agent.run(prompt)
        
        # Update the last message with the actual response
        chatbot[-1]['content'] = result
        yield chatbot
        
    except Exception as e:
        # Handle errors gracefully
        chatbot[-1]['content'] = f"❌ Error: {str(e)}"
        yield chatbot


def select_data(message: gr.SelectData) -> str:
    """Handle example selection"""
    return message.value


with gr.Blocks() as demo:
    gr.HTML(
        """
<div style="display: flex; justify-content: center; align-items: center; gap: 2rem; padding: 1rem; width: 100%">
    <img src="https://ai.pydantic.dev/img/logo-white.svg" style="max-width: 200px; height: auto">
    <div>
        <h1 style="margin: 0 0 1rem 0">Weather Assistant (Powered by Gemini)</h1>
        <h3 style="margin: 0 0 0.5rem 0">
            This assistant answers your weather questions using Google Gemini.
        </h3>
    </div>
</div>
"""
    )
    
    # Learning Point: Simplified Gradio Interface for Custom Agents
    # Since we're using a custom agent, we simplify the interface
    chatbot = gr.Chatbot(
        label='Weather Assistant',
        type='messages',
        avatar_images=(None, 'https://ai.pydantic.dev/img/logo-white.svg'),
        value=[],  # Start with empty chat
    )
    
    with gr.Row():
        prompt = gr.Textbox(
            lines=1,
            show_label=False,
            placeholder='What is the weather like in New York City?',
        )
        submit_btn = gr.Button("Send", variant="primary")
    
    # Learning Point: Event Handling in Gradio
    # We connect the user input to our custom agent function
    submit_btn.click(
        run_weather_agent,
        inputs=[prompt, chatbot],
        outputs=[chatbot],
    )
    
    # Also allow submission with Enter key
    prompt.submit(
        run_weather_agent,
        inputs=[prompt, chatbot],
        outputs=[chatbot],
    )
    
    # Add some example buttons for easy testing
    with gr.Row():
        gr.Examples(
            examples=[
                "What is the weather like in Miami?",
                "What is the weather like in London?",
                "Tell me about the weather in Paris and Tokyo",
            ],
            inputs=prompt,
        )


if __name__ == '__main__':
    demo.launch()